using System.Collections.Immutable;
using Shape = System.Collections.Immutable.ImmutableArray<long>;

namespace Helios.Compiler.Typing
{
    public static partial class ShapeInference
    {
        /// <summary>A rank-0 input flattens to [1].</summary>
        private static TypeCheckError? Flatten(Shape s, OpAttrs a, List<Shape> o)
        {
            if (s.Length == 0)
            {
                o.Add([1]);
                return null;
            }
            long sd = a.Int("start_dim"), ed = a.Int("end_dim");
            if (!Axis(sd, s.Length, out int start)) return TypeCheckError.Axis("start_dim", sd, s.Length);
            if (!Axis(ed, s.Length, out int end)) return TypeCheckError.Axis("end_dim", ed, s.Length);
            if (start > end) return TypeCheckError.Attribute("start_dim", $"start_dim {sd} comes after end_dim {ed}");
            long merged = 1;
            for (int i = start; i <= end; i++) merged = checked(merged * s[i]);
            var r = new List<long>(s.Length);
            for (int i = 0; i < start; i++) r.Add(s[i]);
            r.Add(merged);
            for (int i = end + 1; i < s.Length; i++) r.Add(s[i]);
            o.Add([.. r]);
            return null;
        }

        private static TypeCheckError? Squeeze(Shape s, OpAttrs a, List<Shape> o)
        {
            var axes = a.Ints("axes");
            var drop = new bool[s.Length];
            if (axes.IsEmpty)
                for (int i = 0; i < s.Length; i++) drop[i] = s[i] == 1;
            foreach (var ax in axes)
            {
                if (!Axis(ax, s.Length, out int i)) return TypeCheckError.Axis("axes", ax, s.Length);
                if (drop[i]) return TypeCheckError.Attribute("axes", $"axis {ax} is listed twice");
                if (s[i] != 1) return TypeCheckError.Invalid(0, $"cannot squeeze axis {ax} of {F(s)}: its size is {s[i]}, not 1");
                drop[i] = true;
            }
            var r = new List<long>(s.Length);
            for (int i = 0; i < s.Length; i++)
                if (!drop[i]) r.Add(s[i]);
            o.Add([.. r]);
            return null;
        }

        private static TypeCheckError? Unsqueeze(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!InsertAxis(ax, s.Length, out int i)) return TypeCheckError.Axis("axis", ax, s.Length + 1);
            o.Add(Inserted(s, i, 1));
            return null;
        }

        private static TypeCheckError? Permute(Shape s, OpAttrs a, List<Shape> o)
        {
            var perm = a.Ints("perm");
            if (perm.Length != s.Length)
                return TypeCheckError.Attribute("perm", $"perm {ShapeText.Format(perm)} has {perm.Length} entries for rank {s.Length}");
            var seen = new bool[s.Length];
            var r = new long[s.Length];
            for (int k = 0; k < perm.Length; k++)
            {
                if (!Axis(perm[k], s.Length, out int i)) return TypeCheckError.Axis("perm", perm[k], s.Length);
                if (seen[i]) return TypeCheckError.Attribute("perm", $"perm {ShapeText.Format(perm)} is not a permutation");
                seen[i] = true;
                r[k] = s[i];
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        private static TypeCheckError? Concat(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            var first = x[0];
            long ax = a.Int("axis");
            if (!Axis(ax, first.Length, out int axis)) return TypeCheckError.Axis("axis", ax, first.Length);
            long total = 0;
            for (int k = 0; k < x.Length; k++)
            {
                var s = x[k];
                if (s.Length != first.Length) return TypeCheckError.Rank(k, $"{F(s)} has rank {s.Length}, expected {first.Length} like {F(first)}");
                for (int i = 0; i < s.Length; i++)
                    if (i != axis && s[i] != first[i])
                        return TypeCheckError.Mismatch(k, $"{F(s)} differs from {F(first)} at dim {i}, which is not the concat axis");
                total = checked(total + s[axis]);
            }
            o.Add(With(first, axis, total));
            return null;
        }

        private static TypeCheckError? Stack(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            var first = x[0];
            for (int k = 1; k < x.Length; k++)
                if (!x[k].SequenceEqual(first)) return TypeCheckError.Mismatch(k, $"stack needs equal shapes: {F(x[k])} vs {F(first)}");
            long ax = a.Int("axis");
            if (!InsertAxis(ax, first.Length, out int i)) return TypeCheckError.Axis("axis", ax, first.Length + 1);
            o.Add(Inserted(first, i, x.Length));
            return null;
        }

        private static TypeCheckError? Split(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            var sizes = a.Ints("sizes");
            if (sizes.IsEmpty) return TypeCheckError.Attribute("sizes", "sizes is empty");
            long sum = 0;
            foreach (var n in sizes)
            {
                if (n < 1) return TypeCheckError.Attribute("sizes", $"sizes {ShapeText.Format(sizes)} has a size that is not positive");
                sum = checked(sum + n);
            }
            if (sum != s[axis])
                return TypeCheckError.Invalid(0, $"sizes {ShapeText.Format(sizes)} add up to {sum}, but axis {ax} of {F(s)} is {s[axis]}");
            foreach (var n in sizes) o.Add(With(s, axis, n));
            return null;
        }

        private static TypeCheckError? Chunk(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            long chunks = a.Int("chunks");
            if (chunks < 1) return TypeCheckError.Attribute("chunks", $"chunks {chunks} must be positive");
            if (s[axis] % chunks != 0)
                return TypeCheckError.Invalid(0, $"axis {ax} of {F(s)} has size {s[axis]}, which does not divide evenly into {chunks} chunks");
            var part = With(s, axis, s[axis] / chunks);
            for (long i = 0; i < chunks; i++) o.Add(part);
            return null;
        }

        private static TypeCheckError? Unstack(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            var part = Without(s, axis);
            for (long i = 0; i < s[axis]; i++) o.Add(part);
            return null;
        }

        /// <summary>Constant mode may crop with negative pads; reflect and replicate need non-negative pads, and reflect
        /// pads must be smaller than the dim.</summary>
        private static TypeCheckError? Pad(Shape s, OpAttrs a, List<Shape> o)
        {
            var pads = a.Ints("pads");
            if (pads.Length != 2 * s.Length)
                return TypeCheckError.Attribute("pads", $"pads has {pads.Length} entries; rank {s.Length} needs {2 * s.Length}");
            long mode = a.Int("mode");
            if (mode is < 0 or > 2) return TypeCheckError.Attribute("mode", $"mode {mode} is not 0 (constant), 1 (reflect) or 2 (replicate)");
            var r = new long[s.Length];
            for (int i = 0; i < s.Length; i++)
            {
                long before = pads[2 * i], after = pads[2 * i + 1];
                if (mode != 0 && (before < 0 || after < 0))
                    return TypeCheckError.Attribute("pads", "reflect and replicate padding cannot be negative");
                if (mode == 1 && (before >= s[i] || after >= s[i]))
                    return TypeCheckError.Invalid(0, $"reflect pads on dim {i} of {F(s)} must be smaller than {s[i]}");
                r[i] = checked(s[i] + before + after);
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        /// <summary>
        /// Strided slice. Empty <c>axes</c> means 0..n-1 and empty <c>steps</c> means 1. Negative starts and ends count
        /// from the end, then clamp: to [0, dim] for a positive step, [-1, dim-1] for a negative one.
        /// </summary>
        private static TypeCheckError? Slice(Shape s, OpAttrs a, List<Shape> o)
        {
            var starts = a.Ints("starts");
            var ends = a.Ints("ends");
            var axes = a.Ints("axes");
            var steps = a.Ints("steps");
            int n = starts.Length;
            if (ends.Length != n) return TypeCheckError.Attribute("ends", $"ends has {ends.Length} entries but starts has {n}");
            if (!axes.IsEmpty && axes.Length != n) return TypeCheckError.Attribute("axes", $"axes has {axes.Length} entries but starts has {n}");
            if (!steps.IsEmpty && steps.Length != n) return TypeCheckError.Attribute("steps", $"steps has {steps.Length} entries but starts has {n}");

            var r = s.ToArray();
            var seen = new bool[s.Length];
            for (int k = 0; k < n; k++)
            {
                long ax = axes.IsEmpty ? k : axes[k];
                if (!Axis(ax, s.Length, out int i)) return TypeCheckError.Axis("axes", ax, s.Length);
                if (seen[i]) return TypeCheckError.Attribute("axes", $"axis {ax} is sliced twice");
                seen[i] = true;
                long step = steps.IsEmpty ? 1 : steps[k];
                if (step == 0) return TypeCheckError.Attribute("steps", "a step cannot be 0");

                long dim = s[i], start = starts[k], end = ends[k];
                if (start < 0) start = start >= long.MinValue + dim ? start + dim : long.MinValue;
                if (end < 0) end = end >= long.MinValue + dim ? end + dim : long.MinValue;
                long len;
                if (step > 0)
                {
                    start = Math.Clamp(start, 0, dim);
                    end = Math.Clamp(end, 0, dim);
                    len = end > start ? (end - start - 1) / step + 1 : 0;
                }
                else
                {
                    start = Math.Clamp(start, -1, dim - 1);
                    end = Math.Clamp(end, -1, dim - 1);
                    len = start > end ? 1 - (start - end - 1) / step : 0;
                }
                if (len == 0) return TypeCheckError.Invalid(0, $"the slice of axis {ax} of {F(s)} is empty");
                r[i] = len;
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        private static TypeCheckError? Narrow(Shape s, OpAttrs a, List<Shape> o)
        {
            long ax = a.Int("axis");
            if (!Axis(ax, s.Length, out int axis)) return TypeCheckError.Axis("axis", ax, s.Length);
            long dim = s[axis], start = a.Int("start"), length = a.Int("length");
            if (start < -dim || start >= dim) return TypeCheckError.Attribute("start", $"start {start} is outside axis {ax} of size {dim}");
            if (start < 0) start += dim;
            if (length < 1) return TypeCheckError.Attribute("length", $"length {length} must be positive");
            if (length > dim - start)
                return TypeCheckError.Invalid(0, $"start {start} + length {length} runs past axis {ax} of {F(s)}");
            o.Add(With(s, axis, length));
            return null;
        }

        /// <summary>numpy tile: shape and reps are left-padded with 1s to equal rank, then multiplied.</summary>
        private static TypeCheckError? Tile(Shape s, OpAttrs a, List<Shape> o)
        {
            string name = a.Has("reps") ? "reps" : "repeats";
            var reps = a.Ints(name);
            foreach (var n in reps)
                if (n < 1) return TypeCheckError.Attribute(name, $"{name} {ShapeText.Format(reps)} has a count that is not positive");
            int rank = Math.Max(s.Length, reps.Length);
            var r = new long[rank];
            for (int i = 1; i <= rank; i++)
            {
                long d = i <= s.Length ? s[^i] : 1, n = i <= reps.Length ? reps[^i] : 1;
                r[^i] = checked(d * n);
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }
    }
}
