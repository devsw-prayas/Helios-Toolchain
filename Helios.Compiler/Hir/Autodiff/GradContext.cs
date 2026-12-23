using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Hir.Autodiff
{
    /// <summary>A gradient rule: given the gradients of a node's results, gives the gradients of its operands.</summary>
    public delegate void GradRule(GradContext c);

    /// <summary>
    /// What a <see cref="GradRule"/> sees of one forward node: its operands, results, attributes and the incoming
    /// result gradients. The rule appends nodes through <see cref="B"/> and hands each operand gradient to
    /// <see cref="Give"/>, already summed down to the operand's shape.
    /// </summary>
    public sealed class GradContext
    {
        private readonly Func<ValueId, bool> _needs;
        private readonly Action<ValueId, ValueId> _give;
        private readonly ValueId[] _resultGrads;

        internal GradContext(GradBuilder b, NodeId node, ValueId[] resultGrads, Func<ValueId, bool> needs, Action<ValueId, ValueId> give)
        {
            B = b;
            Node = node;
            _resultGrads = resultGrads;
            _needs = needs;
            _give = give;
            Attrs = ReadAttrs(b.Graph, node);
        }

        public GradBuilder B { get; }
        public NodeId Node { get; }
        public HirGraph Graph => B.Graph;
        public OpAttrs Attrs { get; }

        public int InputCount => Graph.Operands(Node).Length;

        public ValueId Input(int i) => Graph.Operands(Node)[i];

        public ValueId Output(int i = 0) => Graph.Result(Node, i);

        /// <summary>The gradient of result 0, which the pass guarantees is present for single-result ops.</summary>
        public ValueId Grad => GradOf(0);

        /// <summary>The gradient of result <paramref name="i"/>; zeros when nothing downstream used that result.</summary>
        public ValueId GradOf(int i) => _resultGrads[i].IsNone ? B.ZerosLike(Output(i)) : _resultGrads[i];

        /// <summary>True when operand <paramref name="i"/> exists and lies on a path from a param to the loss.</summary>
        public bool Needs(int i) => i < InputCount && _needs(Input(i));

        /// <summary>Adds <paramref name="grad"/> to the gradient of operand <paramref name="i"/>; ignored when it is not needed.</summary>
        public void Give(int i, ValueId grad)
        {
            if (Needs(i)) _give(Input(i), grad);
        }

        /// <summary>Like <see cref="Give"/>, after summing <paramref name="grad"/> down to the operand's shape.</summary>
        public void GiveSummed(int i, ValueId grad)
        {
            if (Needs(i)) _give(Input(i), B.SumTo(grad, B.Dims(Input(i))));
        }

        /// <summary>Set by a rule that cannot handle this use of its op; the pass reports it.</summary>
        public string? Unsupported { get; set; }

        /// <summary>Normalizes an axis attribute against <paramref name="rank"/>.</summary>
        public static int Axis(long axis, int rank) => (int)(axis < 0 ? axis + rank : axis);

        private static OpAttrs ReadAttrs(HirGraph g, NodeId n)
        {
            var op = g.Op(n);
            var values = new AttrValue?[op.Attrs.Length];
            foreach (var a in g.NodeAttrs(n))
            {
                ushort key = a.Key;
                int i = Array.FindIndex(op.Attrs, s => s.Key == key);
                if (i < 0) continue;
                values[i] = a.Type switch
                {
                    AttrType.Float => AttrValue.Float(a.Float()),
                    AttrType.Floats => AttrValue.OfFloats(Floats(a)),
                    AttrType.String => AttrValue.String(a.String()),
                    AttrType.Ints => AttrValue.OfInts(Ints(a)),
                    _ => new AttrValue(a.Type, [a.Int()], [], null),
                };
            }
            return new OpAttrs(op, values);
        }

        private static long[] Ints(HirAttr a)
        {
            var r = new long[a.Count];
            for (int i = 0; i < r.Length; i++) r[i] = a.Int(i);
            return r;
        }

        private static double[] Floats(HirAttr a)
        {
            var r = new double[a.Count];
            for (int i = 0; i < r.Length; i++) r[i] = a.Float(i);
            return r;
        }
    }
}
