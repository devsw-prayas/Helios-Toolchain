using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir.Autodiff
{
    public static partial class GradRules
    {
        private const double SeluAlpha = 1.6732632423543772848170429916717;
        private const double SeluScale = 1.0507009873554804934193349852946;

        /// <summary><paramref name="grad"/> where lo &lt; x &lt; hi, else 0.</summary>
        private static ValueId Inside(GradContext c, double lo, double hi, ValueId grad)
        {
            var b = c.B;
            var x = c.Input(0);
            var zero = b.Scalar(0, x);
            var inner = b.Op("where", [b.Op("lt", x, b.Scalar(hi, x)), grad, zero]);
            return b.Op("where", [b.Op("gt", x, b.Scalar(lo, x)), inner, zero]);
        }

        /// <summary>1 / sqrt(1 - x^2), the derivative of asin.</summary>
        private static ValueId OneMinusSquareRsqrt(GradContext c)
        {
            var x = c.Input(0);
            return c.B.Op("rsqrt", c.B.Sub(c.B.Scalar(1, x), c.B.Mul(x, x)));
        }

        /// <summary>The gradient of every result, zeros for results nothing used.</summary>
        private static ValueId[] Grads(GradContext c)
        {
            var r = new ValueId[c.Graph.ResultCount(c.Node)];
            for (int i = 0; i < r.Length; i++) r[i] = c.GradOf(i);
            return r;
        }

        /// <summary>
        /// reduce_max / reduce_min: the gradient goes to the elements equal to the result, shared evenly between ties.
        /// </summary>
        private static void Extremum(GradContext c)
        {
            var b = c.B;
            var x = c.Input(0);
            var hit = b.Cast(b.Op("eq", x, Unreduce(c, c.Output())), b.DtypeOf(x));
            var count = b.Op("reduce_sum", hit, ("axes", AttrValue.OfInts([.. ReducedAxes(c).Select(a => (long)a)])), ("keepdims", AttrValue.Bool(true)));
            c.Give(0, b.Div(b.Mul(hit, Unreduce(c, c.Grad)), count));
        }

        private static void Concat(GradContext c)
        {
            var b = c.B;
            int axis = GradContext.Axis(c.Attrs.Int("axis"), b.Rank(c.Input(0)));
            long start = 0;
            for (int i = 0; i < c.InputCount; i++)
            {
                long length = b.Dims(c.Input(i))[axis];
                if (c.Needs(i)) c.Give(i, NarrowOf(b, c.Grad, axis, start, length));
                start += length;
            }
        }

        private static void Stack(GradContext c)
        {
            var b = c.B;
            int axis = GradContext.Axis(c.Attrs.Int("axis"), b.Rank(c.Output()));
            for (int i = 0; i < c.InputCount; i++)
                if (c.Needs(i)) c.Give(i, b.Reshape(NarrowOf(b, c.Grad, axis, i, 1), b.Dims(c.Input(i))));
        }

        private static ValueId NarrowOf(GradBuilder b, ValueId v, int axis, long start, long length) =>
            start == 0 && length == b.Dims(v)[axis] ? v
                : b.Op("narrow", v, ("axis", AttrValue.Int(axis)), ("start", AttrValue.Int(start)), ("length", AttrValue.Int(length)));

        /// <summary>Pads <paramref name="v"/> with zeros: <paramref name="before"/> and <paramref name="after"/> per dim.</summary>
        private static ValueId ZeroPad(GradBuilder b, ValueId v, long[] before, long[] after)
        {
            var pads = new long[2 * before.Length];
            bool any = false;
            for (int i = 0; i < before.Length; i++)
            {
                pads[2 * i] = before[i];
                pads[2 * i + 1] = after[i];
                any |= before[i] != 0 || after[i] != 0;
            }
            return any ? b.Op("pad", v, ("pads", AttrValue.OfInts(pads))) : v;
        }

        private static void Narrow(GradContext c)
        {
            var b = c.B;
            var dims = b.Dims(c.Input(0));
            int axis = GradContext.Axis(c.Attrs.Int("axis"), dims.Length);
            long start = c.Attrs.Int("start");
            if (start < 0) start += dims[axis];
            var before = new long[dims.Length];
            var after = new long[dims.Length];
            before[axis] = start;
            after[axis] = dims[axis] - start - c.Attrs.Int("length");
            c.Give(0, ZeroPad(b, c.Grad, before, after));
        }

        private static void Slice(GradContext c)
        {
            var b = c.B;
            var dims = b.Dims(c.Input(0));
            var starts = c.Attrs.Ints("starts");
            var ends = c.Attrs.Ints("ends");
            var axes = c.Attrs.Ints("axes");
            var steps = c.Attrs.Ints("steps");
            var before = new long[dims.Length];
            var after = new long[dims.Length];
            for (int i = 0; i < starts.Length; i++)
            {
                if (steps.Length > 0 && steps[i] != 1)
                {
                    c.Unsupported = "only slices with step 1 are supported";
                    return;
                }
                int axis = axes.Length > 0 ? GradContext.Axis(axes[i], dims.Length) : i;
                long d = dims[axis];
                long s = Math.Clamp(starts[i] < 0 ? starts[i] + d : starts[i], 0, d);
                long e = Math.Clamp(ends[i] < 0 ? ends[i] + d : ends[i], 0, d);
                before[axis] = s;
                after[axis] = d - e;
            }
            c.Give(0, ZeroPad(b, c.Grad, before, after));
        }

        private static void Pad(GradContext c)
        {
            var b = c.B;
            if (c.Attrs.Int("mode") != 0)
            {
                c.Unsupported = "only constant padding is supported";
                return;
            }
            var dims = b.Dims(c.Input(0));
            var pads = c.Attrs.Ints("pads");
            var starts = new long[dims.Length];
            var ends = new long[dims.Length];
            for (int i = 0; i < dims.Length; i++)
            {
                if (pads[2 * i] < 0 || pads[2 * i + 1] < 0)
                {
                    c.Unsupported = "negative pads are not supported";
                    return;
                }
                starts[i] = pads[2 * i];
                ends[i] = pads[2 * i] + dims[i];
            }
            c.Give(0, b.Op("slice", c.Grad, ("starts", AttrValue.OfInts(starts)), ("ends", AttrValue.OfInts(ends))));
        }

        /// <summary>
        /// tile / repeat with numpy semantics: the gradient is reshaped to [r0, d0, r1, d1, ...] and summed over the
        /// repeat dims.
        /// </summary>
        private static void Tile(GradContext c, string attr)
        {
            var b = c.B;
            var dims = b.Dims(c.Input(0));
            var reps = c.Attrs.Ints(attr);
            int rank = Math.Max(dims.Length, reps.Length);
            var split = new long[2 * rank];
            var axes = new long[rank];
            for (int i = 0; i < rank; i++)
            {
                int di = i - (rank - dims.Length), ri = i - (rank - reps.Length);
                split[2 * i] = ri >= 0 ? reps[ri] : 1;
                split[2 * i + 1] = di >= 0 ? dims[di] : 1;
                axes[i] = 2 * i;
            }
            var summed = b.Op("reduce_sum", b.Reshape(c.Grad, split), ("axes", AttrValue.OfInts(axes)));
            c.Give(0, b.Reshape(summed, dims));
        }
    }
}
