using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Shape = System.Collections.Immutable.ImmutableArray<long>;

namespace Helios.Compiler.Typing
{
    public static partial class ShapeInference
    {
        private static int InputIndex(OpSchema op, string name) => Array.IndexOf(op.Inputs, name);

        // ── Convolution and pooling ───────────────────────────────────

        private static TypeCheckError? Conv(OpSchema op, ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            var e = ConvShape(op, x, a, out var r);
            if (e is null) o.Add(r);
            return e;
        }

        /// <summary>
        /// Input [N, C_in, *spatial]. A plain conv has weight [C_out, C_in/groups, *kernel]; a transposed conv (one
        /// with <c>output_padding</c>) has weight [C_in, C_out/groups, *kernel]. With no <c>groups</c> attribute the
        /// conv is depthwise (groups = C_in), and a <c>pw_weight</c> input adds a pointwise conv after it.
        /// </summary>
        private static TypeCheckError? ConvShape(OpSchema op, ReadOnlySpan<Shape> x, OpAttrs a, out Shape result)
        {
            result = default;
            Shape input = x[0], w = x[1];
            int sp = w.Length - 2;
            if (sp < 1) return TypeCheckError.Rank(1, $"a conv weight is [out, in, kernel...], got {F(w)}");
            if (input.Length != sp + 2)
                return TypeCheckError.Rank(0, $"a {sp}-d conv needs input [N, C, {sp} spatial dims], got {F(input)}");

            var stride = a.Ints("stride");
            var padding = a.Ints("padding");
            var dilation = a.Ints("dilation");
            if (stride.Length != sp) return TypeCheckError.Attribute("stride", $"stride has {stride.Length} entries for {sp} spatial dims");
            if (padding.Length != sp) return TypeCheckError.Attribute("padding", $"padding has {padding.Length} entries for {sp} spatial dims");
            if (dilation.Length != sp) return TypeCheckError.Attribute("dilation", $"dilation has {dilation.Length} entries for {sp} spatial dims");
            for (int i = 0; i < sp; i++)
            {
                if (stride[i] < 1) return TypeCheckError.Attribute("stride", $"stride {ShapeText.Format(stride)} must be positive");
                if (dilation[i] < 1) return TypeCheckError.Attribute("dilation", $"dilation {ShapeText.Format(dilation)} must be positive");
                if (padding[i] < 0) return TypeCheckError.Attribute("padding", $"padding {ShapeText.Format(padding)} cannot be negative");
            }

            long cin = input[1];
            long groups = a.Has("groups") ? a.Int("groups") : cin;
            if (groups < 1) return TypeCheckError.Attribute("groups", $"groups {groups} must be positive");
            if (cin % groups != 0) return TypeCheckError.Invalid(0, $"{cin} input channels do not divide into {groups} groups");

            bool transposed = a.Has("output_padding");
            ReadOnlySpan<long> outPad = transposed ? a.Ints("output_padding") : default;
            long cout;
            if (transposed)
            {
                if (outPad.Length != sp) return TypeCheckError.Attribute("output_padding", $"output_padding has {outPad.Length} entries for {sp} spatial dims");
                if (w[0] != cin) return TypeCheckError.Mismatch(1, $"the weight {F(w)} expects {w[0]} input channels, the input {F(input)} has {cin}");
                cout = checked(w[1] * groups);
            }
            else
            {
                if (checked(w[1] * groups) != cin)
                    return TypeCheckError.Mismatch(1, $"the weight {F(w)} expects {w[1]} channels per group x {groups} groups, the input {F(input)} has {cin}");
                if (w[0] % groups != 0) return TypeCheckError.Mismatch(1, $"the weight's {w[0]} output channels do not divide into {groups} groups");
                cout = w[0];
            }

            var r = new long[sp + 2];
            r[0] = input[0];
            r[1] = cout;
            for (int i = 0; i < sp; i++)
            {
                long size = input[i + 2], k = w[i + 2];
                long span = checked(dilation[i] * (k - 1) + 1);
                if (transposed)
                {
                    if (outPad[i] < 0 || outPad[i] >= Math.Max(stride[i], dilation[i]))
                        return TypeCheckError.Attribute("output_padding", $"output_padding {outPad[i]} must be in 0..max(stride, dilation)-1");
                    r[i + 2] = checked((size - 1) * stride[i] - 2 * padding[i] + span + outPad[i]);
                }
                else
                {
                    long room = checked(size + 2 * padding[i] - span);
                    if (room < 0)
                        return TypeCheckError.Invalid(0, $"spatial dim {i} of {F(input)} is smaller than the kernel span {span} with padding {padding[i]}");
                    r[i + 2] = room / stride[i] + 1;
                }
            }

            int pw = InputIndex(op, "pw_weight");
            if (pw >= 0)
            {
                var p = x[pw];
                if (p.Length != sp + 2) return TypeCheckError.Rank(pw, $"the pointwise weight needs rank {sp + 2}, got {F(p)}");
                if (p[1] != w[0]) return TypeCheckError.Mismatch(pw, $"the pointwise weight {F(p)} expects {p[1]} channels, the depthwise conv makes {w[0]}");
                for (int i = 2; i < p.Length; i++)
                    if (p[i] != 1) return TypeCheckError.Mismatch(pw, $"the pointwise weight {F(p)} must have a 1x1 kernel");
                r[1] = p[0];
            }
            result = ImmutableArray.Create(r);
            return null;
        }

        private static TypeCheckError? Pool(Shape s, OpAttrs a, List<Shape> o)
        {
            var kernel = a.Ints("kernel_size");
            int sp = kernel.Length;
            if (sp == 0) return TypeCheckError.Attribute("kernel_size", "kernel_size is empty");
            if (s.Length != sp + 2) return TypeCheckError.Rank(0, $"{sp}-d pooling needs input [N, C, {sp} spatial dims], got {F(s)}");
            var stride = a.Ints("stride");
            if (stride.IsEmpty) stride = kernel;
            if (stride.Length != sp) return TypeCheckError.Attribute("stride", $"stride has {stride.Length} entries for {sp} spatial dims");
            var padding = a.Ints("padding");
            if (padding.Length != sp) return TypeCheckError.Attribute("padding", $"padding has {padding.Length} entries for {sp} spatial dims");
            bool ceil = a.Bool("ceil_mode");

            var r = s.ToArray();
            for (int i = 0; i < sp; i++)
            {
                if (kernel[i] < 1) return TypeCheckError.Attribute("kernel_size", $"kernel_size {ShapeText.Format(kernel)} must be positive");
                if (stride[i] < 1) return TypeCheckError.Attribute("stride", $"stride {ShapeText.Format(stride)} must be positive");
                if (padding[i] < 0 || padding[i] > kernel[i] / 2)
                    return TypeCheckError.Attribute("padding", $"padding {padding[i]} must be in 0..{kernel[i] / 2} (half the kernel)");
                var e = PoolDim(s, i, kernel[i], stride[i], padding[i], ceil, out r[i + 2]);
                if (e is not null) return e;
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        /// <summary>One pooled spatial dim. In ceil mode the last window must start inside the input or its left padding.</summary>
        private static TypeCheckError? PoolDim(Shape s, int i, long k, long stride, long pad, bool ceil, out long result)
        {
            long size = s[i + 2];
            long room = checked(size + 2 * pad - k);
            result = 0;
            if (room < 0) return TypeCheckError.Invalid(0, $"spatial dim {i} of {F(s)} is smaller than the pooling window {k}");
            result = (ceil ? (room + stride - 1) / stride : room / stride) + 1;
            if (ceil && (result - 1) * stride >= size + pad) result--;
            return null;
        }

        private static TypeCheckError? ConvPool(OpSchema op, ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            var e = ConvShape(op, x, a, out var conv);
            if (e is not null) return e;
            int sp = conv.Length - 2;
            var kernel = a.Ints("pool_kernel");
            var stride = a.Ints("pool_stride");
            if (stride.IsEmpty) stride = kernel;
            if (kernel.Length != sp) return TypeCheckError.Attribute("pool_kernel", $"pool_kernel has {kernel.Length} entries for {sp} spatial dims");
            if (stride.Length != sp) return TypeCheckError.Attribute("pool_stride", $"pool_stride has {stride.Length} entries for {sp} spatial dims");
            var r = conv.ToArray();
            for (int i = 0; i < sp; i++)
            {
                if (kernel[i] < 1) return TypeCheckError.Attribute("pool_kernel", $"pool_kernel {ShapeText.Format(kernel)} must be positive");
                if (stride[i] < 1) return TypeCheckError.Attribute("pool_stride", $"pool_stride {ShapeText.Format(stride)} must be positive");
                if (conv[i + 2] < kernel[i])
                    return TypeCheckError.Invalid(0, $"the conv output {F(conv)} is smaller than the pooling window at spatial dim {i}");
                r[i + 2] = (conv[i + 2] - kernel[i]) / stride[i] + 1;
            }
            o.Add(ImmutableArray.Create(r));
            return null;
        }

        // ── Dense layers and attention ────────────────────────────────

        /// <summary>[..., in] with weight [out, in] gives [..., out]. The weight is the <c>weight</c> or
        /// <c>linear_w</c> input; a <c>bias</c> input must be [out].</summary>
        private static TypeCheckError? Linear(OpSchema op, ReadOnlySpan<Shape> x, List<Shape> o)
        {
            int wi = InputIndex(op, "weight");
            if (wi < 0) wi = InputIndex(op, "linear_w");
            if (wi < 0) throw new InvalidOperationException($"{op.Name}: Linear rule needs a weight or linear_w input");
            Shape input = x[0], w = x[wi];
            if (input.Length < 1) return TypeCheckError.Rank(0, "a linear layer needs an input of rank 1 or more");
            if (w.Length != 2) return TypeCheckError.Rank(wi, $"a linear weight is [out, in], got {F(w)}");
            if (w[1] != input[^1]) return TypeCheckError.Mismatch(wi, $"the weight {F(w)} expects {w[1]} input features, the input {F(input)} has {input[^1]}");
            int bi = InputIndex(op, "bias");
            if (bi >= 0 && bi < x.Length && !(x[bi].Length == 1 && x[bi][0] == w[0]))
                return TypeCheckError.Mismatch(bi, $"the bias must be [{w[0]}], got {F(x[bi])}");
            o.Add(Join(input.AsSpan()[..^1], [w[0]]));
            return null;
        }

        private static TypeCheckError? GatedLinear(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            Shape input = x[0], w = x[1];
            if (input.Length < 1) return TypeCheckError.Rank(0, "a gated linear layer needs an input of rank 1 or more");
            if (w.Length != 2) return TypeCheckError.Rank(1, $"a gated weight is [2*hidden, in], got {F(w)}");
            if (w[0] % 2 != 0) return TypeCheckError.Invalid(1, $"the gated weight {F(w)} must have an even first dim (2*hidden)");
            if (w[1] != input[^1]) return TypeCheckError.Mismatch(1, $"the weight {F(w)} expects {w[1]} input features, the input {F(input)} has {input[^1]}");
            if (x.Length > 2 && !(x[2].Length == 1 && x[2][0] == w[0]))
                return TypeCheckError.Mismatch(2, $"the bias must be [{w[0]}], got {F(x[2])}");
            o.Add(Join(input.AsSpan()[..^1], [w[0] / 2]));
            return null;
        }

        private static TypeCheckError? Bilinear(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            Shape x1 = x[0], x2 = x[1], w = x[2];
            if (x1.Length < 1) return TypeCheckError.Rank(0, "bilinear needs inputs of rank 1 or more");
            if (x2.Length != x1.Length || !x1.AsSpan()[..^1].SequenceEqual(x2.AsSpan()[..^1]))
                return TypeCheckError.Mismatch(1, $"the inputs' leading dims must match: {F(x1)} vs {F(x2)}");
            if (w.Length != 3) return TypeCheckError.Rank(2, $"a bilinear weight is [out, in1, in2], got {F(w)}");
            if (w[1] != x1[^1] || w[2] != x2[^1])
                return TypeCheckError.Mismatch(2, $"the weight {F(w)} expects inputs [..., {w[1]}] and [..., {w[2]}]");
            o.Add(Join(x1.AsSpan()[..^1], [w[0]]));
            return null;
        }

        /// <summary>
        /// q [..., s_q, d], k [..., s_kv, d], v [..., s_kv, d_v] give [..., s_q, d_v]. In the [b, h, s, d] layout q may
        /// have a multiple of k's heads (grouped and multi-query attention). A two-input form (q, kv) keeps q's shape.
        /// </summary>
        private static TypeCheckError? Attention(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            Shape q = x[0], k = x[1];
            if (q.Length < 2) return TypeCheckError.Rank(0, $"attention needs q of rank 2 or more, got {F(q)}");
            if (k.Length != q.Length) return TypeCheckError.Rank(1, $"{F(k)} must have q's rank {q.Length}");
            if (k[^1] != q[^1]) return TypeCheckError.Mismatch(1, $"q {F(q)} and {F(k)} must share the last dim");
            Shape v = x.Length > 2 ? x[2] : k;
            if (x.Length > 2)
            {
                if (v.Length != q.Length) return TypeCheckError.Rank(2, $"v {F(v)} must have q's rank {q.Length}");
                if (v[^2] != k[^2]) return TypeCheckError.Mismatch(2, $"k {F(k)} and v {F(v)} must have the same sequence length");
            }
            for (int i = 0; i < q.Length - 2; i++)
            {
                bool heads = q.Length == 4 && i == 1;
                if (heads)
                {
                    if (k[i] != v[i]) return TypeCheckError.Mismatch(2, $"k {F(k)} and v {F(v)} must have the same heads");
                    if (q[i] % k[i] != 0) return TypeCheckError.Mismatch(1, $"q's {q[i]} heads are not a multiple of k's {k[i]}");
                }
                else if (k[i] != q[i] || v[i] != q[i])
                    return TypeCheckError.Mismatch(k[i] != q[i] ? 1 : 2, $"q {F(q)}, k {F(k)} and v {F(v)} differ at dim {i}");
            }
            o.Add(With(q, q.Length - 1, v[^1]));
            return null;
        }

        // ── Losses ────────────────────────────────────────────────────

        private static TypeCheckError? Reduced(Shape perElement, OpAttrs a, List<Shape> o)
        {
            long r = a.Int("reduction");
            if (r == 0) o.Add(perElement);
            else if (r is 1 or 2) o.Add([]);
            else return TypeCheckError.Attribute("reduction", $"reduction {r} is not 0 (none), 1 (mean) or 2 (sum)");
            return null;
        }

        private static TypeCheckError? LossElementwise(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            if (!x[0].SequenceEqual(x[1])) return TypeCheckError.Mismatch(1, $"targets {F(x[1])} must match predictions {F(x[0])}");
            return Reduced(x[0], a, o);
        }

        /// <summary>Logits [N, C, ...] with class-index targets [N, ...].</summary>
        private static TypeCheckError? LossClass(ReadOnlySpan<Shape> x, OpAttrs a, List<Shape> o)
        {
            Shape logits = x[0], targets = x[1];
            if (logits.Length < 2) return TypeCheckError.Rank(0, $"logits are [N, C, ...], got {F(logits)}");
            var expected = Without(logits, 1);
            if (!targets.SequenceEqual(expected))
                return TypeCheckError.Mismatch(1, $"class-index targets for logits {F(logits)} must be {F(expected)}, got {F(targets)}");
            return Reduced(targets, a, o);
        }

        // ── Embeddings ────────────────────────────────────────────────

        private static TypeCheckError? AppendDim(Shape s, OpAttrs a, List<Shape> o)
        {
            long d = a.Int("dim");
            if (d < 1) return TypeCheckError.Attribute("dim", $"dim {d} must be positive");
            o.Add(Join(s.AsSpan(), [d]));
            return null;
        }

        private static TypeCheckError? Embedding(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            if (x[1].Length != 2) return TypeCheckError.Rank(1, $"an embedding table is [vocab, d], got {F(x[1])}");
            o.Add(Join(x[0].AsSpan(), [x[1][1]]));
            return null;
        }

        /// <summary>Positions broadcast to the tokens' shape; both tables share d.</summary>
        private static TypeCheckError? TokPosEmbed(ReadOnlySpan<Shape> x, List<Shape> o)
        {
            Shape tokens = x[0], positions = x[1], wTok = x[2], wPos = x[3];
            if (!TryBroadcast(tokens.AsSpan(), positions.AsSpan(), out var b) || !b.SequenceEqual(tokens))
                return TypeCheckError.Mismatch(1, $"positions {F(positions)} must broadcast to the tokens' shape {F(tokens)}");
            if (wTok.Length != 2) return TypeCheckError.Rank(2, $"the token table is [vocab, d], got {F(wTok)}");
            if (wPos.Length != 2) return TypeCheckError.Rank(3, $"the position table is [positions, d], got {F(wPos)}");
            if (wPos[1] != wTok[1]) return TypeCheckError.Mismatch(3, $"the position table {F(wPos)} must have the token table's d {wTok[1]}");
            o.Add(Join(tokens.AsSpan(), [wTok[1]]));
            return null;
        }
    }
}
