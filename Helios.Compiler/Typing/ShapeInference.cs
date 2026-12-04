using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Shape = System.Collections.Immutable.ImmutableArray<long>;

namespace Helios.Compiler.Typing
{
    /// <summary>
    /// Derives an op's output shapes from its input shapes and folded attributes, following the op's
    /// <see cref="ShapeRule"/>. Shapes are static and every dim is a positive integer.
    /// </summary>
    /// <remarks>
    /// Only what the rule itself implies is checked. Side inputs a rule does not read (norm weights, scales, masks
    /// of fused ops) are left to the dtype and op-specific checks. Arity is checked by the resolver beforehand.
    /// </remarks>
    public static partial class ShapeInference
    {
        /// <summary>
        /// Infers the output shapes of one use of <paramref name="op"/> into <paramref name="outputs"/> (cleared first).
        /// Returns null on success. For variadic outputs the output count is decided here.
        /// </summary>
        /// <exception cref="InvalidOperationException">The rule is <see cref="ShapeRule.Declared"/> or
        /// <see cref="ShapeRule.Unspecified"/>, which have no inference.</exception>
        public static TypeCheckError? Infer(OpSchema op, ReadOnlySpan<Shape> inputs, OpAttrs attrs, List<Shape> outputs)
        {
            outputs.Clear();
            TypeCheckError? error;
            try
            {
                error = Dispatch(op, inputs, attrs, outputs);
            }
            catch (OverflowException)
            {
                error = TypeCheckError.Invalid(-1, "the output size does not fit in 64 bits");
            }
            if (error is not null)
            {
                outputs.Clear();
                return error;
            }

            foreach (var s in outputs)
                foreach (var d in s)
                    if (d < 1)
                    {
                        outputs.Clear();
                        return TypeCheckError.Invalid(-1, $"the output shape {ShapeText.Format(s)} has a dim that is not positive");
                    }
            return null;
        }

        private static TypeCheckError? Dispatch(OpSchema op, ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            switch (op.Shape)
            {
                case ShapeRule.None: return null;
                case ShapeRule.SameAsInput: o.Add(x[0]); return null;
                case ShapeRule.SameAsInput1: o.Add(x[1]); return null;
                case ShapeRule.MatchInputs:
                    for (int i = 0; i < op.Outputs.Length; i++) o.Add(x[i]);
                    return null;
                case ShapeRule.Broadcast: return Broadcast(x, o);
                case ShapeRule.MatMul: return MatMul(x, a, o);
                case ShapeRule.Transpose: return Transpose(x[0], a, o);
                case ShapeRule.Reshape: return Reshape(x, a, o);
                case ShapeRule.Expand: return Expand(x[0], a, o);
                case ShapeRule.Reduce: return Reduce(x[0], a, o);
                case ShapeRule.Conv: return Conv(op, x, a, o);
                case ShapeRule.Pool: return Pool(x[0], a, o);
                case ShapeRule.Linear: return Linear(op, x, o);
                case ShapeRule.Attention: return Attention(x, o);

                case ShapeRule.Flatten: return Flatten(x[0], a, o);
                case ShapeRule.Squeeze: return Squeeze(x[0], a, o);
                case ShapeRule.Unsqueeze: return Unsqueeze(x[0], a, o);
                case ShapeRule.Permute: return Permute(x[0], a, o);
                case ShapeRule.Concat: return Concat(x, a, o);
                case ShapeRule.Stack: return Stack(x, a, o);
                case ShapeRule.Split: return Split(x[0], a, o);
                case ShapeRule.Chunk: return Chunk(x[0], a, o);
                case ShapeRule.Unstack: return Unstack(x[0], a, o);
                case ShapeRule.Pad: return Pad(x[0], a, o);
                case ShapeRule.Slice: return Slice(x[0], a, o);
                case ShapeRule.Narrow: return Narrow(x[0], a, o);
                case ShapeRule.Tile: return Tile(x[0], a, o);

                case ShapeRule.ShapeVector: return ShapeVector(x[0], o);
                case ShapeRule.Scalar: return Scalar(x[0], a, o);
                case ShapeRule.ReduceAxis: return ReduceAxis(x[0], a, o);
                case ShapeRule.Dot: return Dot(x, o);
                case ShapeRule.Outer: return Outer(x, o);
                case ShapeRule.Diag: return Diag(x[0], a, o);
                case ShapeRule.Trace: return Trace(x[0], o);
                case ShapeRule.GlobalPool: return GlobalPool(x[0], o);
                case ShapeRule.Gather: return Gather(x, a, o);
                case ShapeRule.IndexSelect: return IndexSelect(x, a, o);
                case ShapeRule.Select: return Select(x, a, o);
                case ShapeRule.TopK: return TopK(x[0], a, o);
                case ShapeRule.DataDependent:
                    return new TypeCheckError(TypeCheckError.DataDependent, -1, null,
                        $"the length of {op.Name}'s output depends on the input data");

                case ShapeRule.Bilinear: return Bilinear(x, o);
                case ShapeRule.ConvPool: return ConvPool(op, x, a, o);
                case ShapeRule.GatedLinear: return GatedLinear(x, o);
                case ShapeRule.LossElementwise: return LossElementwise(x, a, o);
                case ShapeRule.LossClass: return LossClass(x, a, o);
                case ShapeRule.AppendDim: return AppendDim(x[0], a, o);
                case ShapeRule.Embedding: return Embedding(x, o);
                case ShapeRule.TokPosEmbed: return TokPosEmbed(x, o);
                case ShapeRule.Jacobian: o.Add(Join(x[0].AsSpan(), x[1].AsSpan())); return null;
                case ShapeRule.InputSquared: o.Add(Join(x[1].AsSpan(), x[1].AsSpan())); return null;
                case ShapeRule.Hessian:
                    if (x[0].Length != 0) return TypeCheckError.Rank(0, $"hessian needs a rank-0 output, got {ShapeText.Format(x[0])}");
                    o.Add(Join(x[1].AsSpan(), x[1].AsSpan()));
                    return null;

                default:
                    throw new InvalidOperationException($"{op.Name}: shape rule {op.Shape} has no inference");
            }
        }

        // ── Shared helpers ────────────────────────────────────────────

        /// <summary>Normalizes an axis in [-rank, rank).</summary>
        private static bool Axis(long axis, int rank, out int result)
        {
            result = (int)(axis < 0 ? axis + rank : axis);
            return axis >= -rank && axis < rank;
        }

        /// <summary>Normalizes an insertion axis in [-rank-1, rank], as for unsqueeze and stack.</summary>
        private static bool InsertAxis(long axis, int rank, out int result)
        {
            result = (int)(axis < 0 ? axis + rank + 1 : axis);
            return axis >= -rank - 1 && axis <= rank;
        }

        private static Shape Join(ReadOnlySpan<long> a, ReadOnlySpan<long> b)
        {
            var r = new long[a.Length + b.Length];
            a.CopyTo(r);
            b.CopyTo(r.AsSpan(a.Length));
            return ImmutableArray.Create(r);
        }

        private static Shape With(Shape s, int axis, long value)
        {
            var r = s.ToArray();
            r[axis] = value;
            return ImmutableArray.Create(r);
        }

        private static Shape Without(Shape s, int axis)
        {
            var r = new long[s.Length - 1];
            for (int i = 0, j = 0; i < s.Length; i++)
                if (i != axis) r[j++] = s[i];
            return ImmutableArray.Create(r);
        }

        private static Shape Inserted(Shape s, int axis, long value)
        {
            var r = new long[s.Length + 1];
            for (int i = 0, j = 0; i < r.Length; i++)
                r[i] = i == axis ? value : s[j++];
            return ImmutableArray.Create(r);
        }

        private static string F(Shape s) => ShapeText.Format(s);

        /// <summary>Numpy broadcasting: align on the right; each pair of dims is equal or one of them is 1.</summary>
        private static bool TryBroadcast(ReadOnlySpan<long> a, ReadOnlySpan<long> b, out Shape result)
        {
            int n = Math.Max(a.Length, b.Length);
            var r = new long[n];
            for (int i = 1; i <= n; i++)
            {
                long da = i <= a.Length ? a[^i] : 1, db = i <= b.Length ? b[^i] : 1;
                if (da != db && da != 1 && db != 1)
                {
                    result = default;
                    return false;
                }
                r[^i] = da == 1 ? db : da;
            }
            result = ImmutableArray.Create(r);
            return true;
        }

        // ── General rules ─────────────────────────────────────────────

        private static TypeCheckError? Broadcast(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            var acc = x[0];
            for (int i = 1; i < x.Length; i++)
            {
                if (!TryBroadcast(acc.AsSpan(), x[i].AsSpan(), out var next))
                    return TypeCheckError.Mismatch(i, $"{F(x[i])} does not broadcast with {F(acc)}");
                acc = next;
            }
            o.Add(acc);
            return null;
        }

        private static TypeCheckError? MatMul(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            Shape l = x[0], r = x[1];
            if (l.Length < 2) return TypeCheckError.Rank(0, $"matmul needs rank 2 or more, got {F(l)}");
            if (r.Length < 2) return TypeCheckError.Rank(1, $"matmul needs rank 2 or more, got {F(r)}");
            bool ta = a.Has("transpose_a") && a.Bool("transpose_a");
            bool tb = a.Has("transpose_b") && a.Bool("transpose_b");
            long m = ta ? l[^1] : l[^2], k1 = ta ? l[^2] : l[^1];
            long k2 = tb ? r[^1] : r[^2], n = tb ? r[^2] : r[^1];
            if (k1 != k2) return TypeCheckError.Mismatch(1, $"inner dims differ: {F(l)} has {k1}, {F(r)} has {k2}");
            if (!TryBroadcast(l.AsSpan()[..^2], r.AsSpan()[..^2], out var batch))
                return TypeCheckError.Mismatch(1, $"batch dims of {F(l)} and {F(r)} do not broadcast");
            o.Add(Join(batch.AsSpan(), [m, n]));
            return null;
        }

        private static TypeCheckError? Transpose(Shape s, OpAttrs a, List<Shape> o)
        {
            long d0 = a.Int("dim0"), d1 = a.Int("dim1");
            if (!Axis(d0, s.Length, out int i)) return TypeCheckError.Axis("dim0", d0, s.Length);
            if (!Axis(d1, s.Length, out int j)) return TypeCheckError.Axis("dim1", d1, s.Length);
            var r = s.ToArray();
            (r[i], r[j]) = (r[j], r[i]);
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        /// <summary>Reshape keeps numel and allows one -1. With no input (random_*), <c>shape</c> is the shape.</summary>
        private static TypeCheckError? Reshape(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            var target = a.Ints("shape");
            if (x.Length == 0)
            {
                foreach (var d in target)
                    if (d < 1) return TypeCheckError.Attribute("shape", $"shape {ShapeText.Format(target)} must have positive dims");
                o.Add(ImmutableArray.Create(target.ToArray()));
                return null;
            }

            var s = x[0];
            long numel = 1;
            foreach (var d in s) numel = checked(numel * d);
            int infer = -1;
            long known = 1;
            for (int i = 0; i < target.Length; i++)
            {
                if (target[i] == -1)
                {
                    if (infer >= 0) return TypeCheckError.Attribute("shape", "shape has more than one -1");
                    infer = i;
                }
                else if (target[i] < 1) return TypeCheckError.Attribute("shape", $"shape {ShapeText.Format(target)} has a dim that is not positive");
                else known = checked(known * target[i]);
            }
            var r = target.ToArray();
            if (infer >= 0)
            {
                if (numel % known != 0)
                    return TypeCheckError.Invalid(0, $"{F(s)} has {numel} elements, which do not fit shape {ShapeText.Format(target)}");
                r[infer] = numel / known;
            }
            else if (known != numel)
                return TypeCheckError.Invalid(0, $"{F(s)} has {numel} elements but shape {ShapeText.Format(target)} has {known}");
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        private static TypeCheckError? Expand(Shape s, OpAttrs a, List<Shape> o)
        {
            var target = a.Ints("shape");
            if (target.Length < s.Length)
                return TypeCheckError.Attribute("shape", $"shape {ShapeText.Format(target)} has fewer dims than {F(s)}");
            int lead = target.Length - s.Length;
            var r = new long[target.Length];
            for (int i = 0; i < target.Length; i++)
            {
                long t = target[i];
                if (i < lead)
                {
                    if (t < 1) return TypeCheckError.Attribute("shape", $"new leading dim {t} must be positive");
                    r[i] = t;
                    continue;
                }
                long d = s[i - lead];
                if (t == -1 || t == d) r[i] = d;
                else if (d == 1 && t >= 1) r[i] = t;
                else return TypeCheckError.Invalid(0, $"{F(s)} cannot expand to {ShapeText.Format(target)}: dim {d} is neither 1 nor {t}");
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        /// <summary>Empty <c>axes</c> reduces every dim.</summary>
        private static TypeCheckError? Reduce(Shape s, OpAttrs a, List<Shape> o)
        {
            var axes = a.Ints("axes");
            bool keep = a.Bool("keepdims");
            var reduced = new bool[s.Length];
            if (axes.IsEmpty) Array.Fill(reduced, true);
            foreach (var ax in axes)
            {
                if (!Axis(ax, s.Length, out int i)) return TypeCheckError.Axis("axes", ax, s.Length);
                if (reduced[i]) return TypeCheckError.Attribute("axes", $"axis {ax} is listed twice");
                reduced[i] = true;
            }
            var r = new List<long>(s.Length);
            for (int i = 0; i < s.Length; i++)
                if (!reduced[i]) r.Add(s[i]);
                else if (keep) r.Add(1);
            o.Add([.. r]);
            return null;
        }
    }
}
