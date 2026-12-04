using System.Collections.Immutable;
using Shape = System.Collections.Immutable.ImmutableArray<long>;

namespace Helios.Compiler.Typing
{
    public static partial class ShapeInference
    {
        private static TypeCheckError? ShapeVector(Shape s, List<Shape> o)
        {
            if (s.Length == 0) return TypeCheckError.Rank(0, "a rank-0 tensor has an empty shape, which is not a valid tensor");
            o.Add([s.Length]);
            return null;
        }

        /// <summary>Rank 0; <c>size</c> also checks its <c>axis</c>.</summary>
        private static TypeCheckError? Scalar(Shape s, OpAttrs a, List<Shape> o)
        {
            if (a.Has("axis"))
            {
                long ax = a.Int("axis");
                if (!Axis(ax, s.Length, out _)) return TypeCheckError.Axis("axis", ax, s.Length);
            }
            o.Add([]);
            return null;
        }

        private static TypeCheckError? ReduceAxis(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int i)) return TypeCheckError.Axis("axis", ax, s.Length);
            o.Add(a.Bool("keepdims") ? With(s, i, 1) : Without(s, i));
            return null;
        }

        private static TypeCheckError? Dot(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            if (x[0].Length != 1) return TypeCheckError.Rank(0, $"dot needs rank 1, got {F(x[0])}");
            if (x[1].Length != 1) return TypeCheckError.Rank(1, $"dot needs rank 1, got {F(x[1])}");
            if (x[0][0] != x[1][0]) return TypeCheckError.Mismatch(1, $"dot needs equal lengths: {F(x[0])} vs {F(x[1])}");
            o.Add([]);
            return null;
        }

        private static TypeCheckError? Outer(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            if (x[0].Length != 1) return TypeCheckError.Rank(0, $"outer needs rank 1, got {F(x[0])}");
            if (x[1].Length != 1) return TypeCheckError.Rank(1, $"outer needs rank 1, got {F(x[1])}");
            o.Add([x[0][0], x[1][0]]);
            return null;
        }

        /// <summary>[n] builds an [n+|k|, n+|k|] matrix; [m, n] extracts diagonal k.</summary>
        private static TypeCheckError? Diag(Shape s, OpAttrs a, List<Shape> o)
        {
            long k = a.Int("offset");
            if (s.Length == 1)
            {
                long n = checked(s[0] + Math.Abs(k));
                o.Add([n, n]);
                return null;
            }
            if (s.Length != 2) return TypeCheckError.Rank(0, $"diag needs rank 1 or 2, got {F(s)}");
            long rows = s[0], cols = s[1];
            long len = k >= 0 ? Math.Min(rows, cols - k) : Math.Min(rows + k, cols);
            if (len < 1) return TypeCheckError.Invalid(0, $"diagonal {k} of {F(s)} is empty");
            o.Add([len]);
            return null;
        }

        private static TypeCheckError? Trace(Shape s, List<Shape> o)
        {
            if (s.Length != 2) return TypeCheckError.Rank(0, $"trace needs rank 2, got {F(s)}");
            o.Add([]);
            return null;
        }

        private static TypeCheckError? GlobalPool(Shape s, List<Shape> o)
        {
            if (s.Length < 3) return TypeCheckError.Rank(0, $"global pooling needs [N, C, spatial...], got {F(s)}");
            var r = new long[s.Length];
            r[0] = s[0];
            r[1] = s[1];
            for (int i = 2; i < r.Length; i++) r[i] = 1;
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        /// <summary>Elementwise gather: the output has the index's shape.</summary>
        private static TypeCheckError? Gather(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            Shape s = x[0], idx = x[1];
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            if (idx.Length != s.Length) return TypeCheckError.Rank(1, $"the index {F(idx)} must have the input's rank {s.Length}");
            for (int i = 0; i < s.Length; i++)
                if (i != axis && idx[i] > s[i])
                    return TypeCheckError.Mismatch(1, $"the index {F(idx)} is larger than the input {F(s)} at dim {i}");
            o.Add(idx);
            return null;
        }

        private static TypeCheckError? IndexSelect(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            Shape s = x[0], idx = x[1];
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            if (idx.Length != 1) return TypeCheckError.Rank(1, $"index_select needs a rank-1 index, got {F(idx)}");
            o.Add(With(s, axis, idx[0]));
            return null;
        }

        private static TypeCheckError? Select(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            Shape s = x[0], idx = x[1];
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            if (idx.Length != 0) return TypeCheckError.Rank(1, $"select needs a rank-0 index, got {F(idx)}");
            o.Add(Without(s, axis));
            return null;
        }

        private static TypeCheckError? TopK(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            long k = a.Int("k");
            if (k < 1 || k > s[axis]) return TypeCheckError.Attribute("k", $"k {k} must be in 1..{s[axis]} for axis {ax} of {F(s)}");
            var r = With(s, axis, k);
            o.Add(r);
            o.Add(r);
            return null;
        }
    }
}
