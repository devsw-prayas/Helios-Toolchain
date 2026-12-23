using System.Collections.Immutable;
using Helios.Compiler.Fir;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;
using Shape = System.Collections.Immutable.ImmutableArray<long>;

namespace Helios.Compiler.Hir.Autodiff
{
    /// <summary>
    /// Appends backward nodes to a graph. Each node is typed by the same shape and dtype inference the type checker
    /// uses, so a gradient rule that does not fit an op's schema fails at once with an internal error instead of
    /// producing a bad graph. Every node gets <see cref="Info"/>, which the pass points at the forward node being
    /// differentiated.
    /// </summary>
    public sealed class GradBuilder(HirGraph g)
    {
        private readonly List<Shape> _shapes = [];
        private readonly List<Dtype> _dtypes = [];

        public HirGraph Graph { get; } = g;

        /// <summary>Scope, optimize level and span given to the nodes appended next; always marked backward.</summary>
        public HirNodeInfo Info { get; set; } = new("", -1, Text.SourceLocation.None, Backward: true);

        public ReadOnlySpan<long> Dims(ValueId v) => Graph.Shapes.Dims(Graph.TypeOf(v).Shape);

        public int Rank(ValueId v) => Dims(v).Length;

        public Dtype DtypeOf(ValueId v) => Graph.TypeOf(v).Dtype;

        /// <summary>Appends <paramref name="name"/> on <paramref name="inputs"/> with the given attributes and returns its single result.</summary>
        public ValueId Op(string name, ReadOnlySpan<ValueId> inputs, params (string Name, AttrValue Value)[] attrs)
        {
            var op = OpSchemaRegistry.Schemas[name];
            var values = new AttrValue?[op.Attrs.Length];
            foreach (var (attr, value) in attrs)
            {
                int i = Array.FindIndex(op.Attrs, a => a.Name == attr);
                if (i < 0) throw new InvalidOperationException($"gradient: {name} has no attribute '{attr}'");
                values[i] = value;
            }
            var opAttrs = new OpAttrs(op, values);

            var shapes = new Shape[inputs.Length];
            var dtypes = new Dtype[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
            {
                shapes[i] = [.. Dims(inputs[i])];
                dtypes[i] = DtypeOf(inputs[i]);
            }
            var se = ShapeInference.Infer(op, shapes, opAttrs, _shapes);
            if (se is not null || _shapes.Count != 1)
                throw new InvalidOperationException($"gradient: {name} does not accept {Describe(inputs)}: {se?.Message ?? "not one output"}");
            if (DtypeInference.Infer(op, dtypes, opAttrs, [], 1, _dtypes, out _) is { } de)
                throw new InvalidOperationException($"gradient: {name} does not accept {Describe(inputs)}: {de.Message}");
            if (!Graph.Attrs.TryAdd(opAttrs, out uint block, out _))
                throw new InvalidOperationException($"gradient: {name} has an attribute list that is too long");

            var node = Graph.AddNode(op, inputs, [Graph.Type(_dtypes[0], _shapes[0].AsSpan())], block, Info);
            return Graph.Result(node);
        }

        public ValueId Op(string name, ValueId a, params (string Name, AttrValue Value)[] attrs) => Op(name, [a], attrs);

        public ValueId Op(string name, ValueId a, ValueId b, params (string Name, AttrValue Value)[] attrs) => Op(name, [a, b], attrs);

        /// <summary>A rank-0 constant of dtype <paramref name="dtype"/>.</summary>
        public ValueId Scalar(double value, Dtype dtype) =>
            Graph.AddConst(ScalarValue.OfFloat(value), Graph.Type(dtype, []), Info);

        /// <summary>A rank-0 constant with the dtype of <paramref name="like"/>.</summary>
        public ValueId Scalar(double value, ValueId like) => Scalar(value, DtypeOf(like));

        public ValueId Add(ValueId a, ValueId b) => Op("add", a, b);
        public ValueId Sub(ValueId a, ValueId b) => Op("sub", a, b);
        public ValueId Mul(ValueId a, ValueId b) => Op("mul", a, b);
        public ValueId Div(ValueId a, ValueId b) => Op("div", a, b);
        public ValueId Neg(ValueId a) => Op("neg", a);
        public ValueId Mul(ValueId a, double k) => Mul(a, Scalar(k, a));

        /// <summary>A tensor of zeros with the type of <paramref name="like"/>.</summary>
        public ValueId ZerosLike(ValueId like) =>
            Rank(like) == 0 ? Scalar(0, like) : Op("expand_as", Scalar(0, like), like);

        public ValueId Reshape(ValueId v, ReadOnlySpan<long> dims) =>
            Dims(v).SequenceEqual(dims) ? v : Op("reshape", v, ("shape", AttrValue.OfInts(dims.ToArray())));

        public ValueId Cast(ValueId v, Dtype dtype) =>
            DtypeOf(v) == dtype ? v : Op("cast", v, ("dtype", AttrValue.Dtype((byte)dtype)));

        /// <summary>
        /// Sums <paramref name="v"/> down to <paramref name="dims"/>, the shape of an operand that was broadcast to
        /// <paramref name="v"/>'s shape: leading dims are summed away and dims of size 1 are summed with keepdims.
        /// </summary>
        public ValueId SumTo(ValueId v, ReadOnlySpan<long> dims)
        {
            var from = Dims(v);
            if (from.SequenceEqual(dims)) return v;
            int lead = from.Length - dims.Length;
            if (lead < 0) throw new InvalidOperationException("gradient: cannot sum to a shape of higher rank");
            var axes = new List<long>();
            for (int i = 0; i < from.Length; i++)
                if (i < lead || (dims[i - lead] == 1 && from[i] != 1)) axes.Add(i);
            var summed = axes.Count == 0 ? v : Op("reduce_sum", v, ("axes", AttrValue.OfInts([.. axes])), ("keepdims", AttrValue.Bool(true)));
            return Reshape(summed, dims);
        }

        /// <summary>
        /// Broadcasts <paramref name="v"/>, the result of a reduction over <paramref name="axes"/> of a tensor shaped
        /// <paramref name="dims"/>, back to that shape. <paramref name="keepdims"/> says whether the reduced dims are
        /// still there as 1s.
        /// </summary>
        public ValueId Unreduce(ValueId v, ReadOnlySpan<long> dims, ReadOnlySpan<int> axes, bool keepdims)
        {
            if (!keepdims)
            {
                var kept = dims.ToArray();
                foreach (int a in axes) kept[a] = 1;
                v = Reshape(v, kept);
            }
            return Dims(v).SequenceEqual(dims) ? v : Op("expand", v, ("shape", AttrValue.OfInts(dims.ToArray())));
        }

        private string Describe(ReadOnlySpan<ValueId> inputs)
        {
            var parts = new string[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
                parts[i] = $"{DtypeInference.Name(DtypeOf(inputs[i]))}{ShapeText.Format(Dims(inputs[i]))}";
            return string.Join(", ", parts);
        }
    }
}
