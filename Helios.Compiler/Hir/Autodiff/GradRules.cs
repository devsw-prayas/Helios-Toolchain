using System.Collections.Frozen;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir.Autodiff
{
    /// <summary>
    /// The gradient rule of each differentiable op, by op name. An op that is missing here cannot sit on a path from a
    /// param to the loss.
    /// </summary>
    /// <remarks>
    /// Rules build plain H-ISA ops. Every rule is checked against finite differences by the test suite, so add a test
    /// with each new rule.
    /// </remarks>
    public static partial class GradRules
    {
        public static readonly FrozenDictionary<string, GradRule> Rules = new Dictionary<string, GradRule>(StringComparer.Ordinal)
        {
            // arithmetic
            ["identity"] = c => c.Give(0, c.Grad),
            ["neg"] = c => c.Give(0, c.B.Neg(c.Grad)),
            ["add"] = c =>
            {
                c.GiveSummed(0, c.Grad);
                c.GiveSummed(1, c.Grad);
            },
            ["sub"] = c =>
            {
                c.GiveSummed(0, c.Grad);
                if (c.Needs(1)) c.GiveSummed(1, c.B.Neg(c.Grad));
            },
            ["mul"] = c =>
            {
                if (c.Needs(0)) c.GiveSummed(0, c.B.Mul(c.Grad, c.Input(1)));
                if (c.Needs(1)) c.GiveSummed(1, c.B.Mul(c.Grad, c.Input(0)));
            },
            ["div"] = c =>
            {
                // y = a / b: da = dy / b, db = -dy * y / b
                if (c.Needs(0)) c.GiveSummed(0, c.B.Div(c.Grad, c.Input(1)));
                if (c.Needs(1)) c.GiveSummed(1, c.B.Neg(c.B.Div(c.B.Mul(c.Grad, c.Output()), c.Input(1))));
            },
            ["pow"] = c =>
            {
                // y = a ^ b: da = dy * b * a ^ (b - 1), db = dy * y * log(a)
                var b = c.B;
                if (c.Needs(0))
                {
                    var bm1 = b.Sub(c.Input(1), b.Scalar(1, c.Input(1)));
                    c.GiveSummed(0, b.Mul(c.Grad, b.Mul(c.Input(1), b.Op("pow", c.Input(0), bm1))));
                }
                if (c.Needs(1)) c.GiveSummed(1, b.Mul(c.Grad, b.Mul(c.Output(), b.Op("log", c.Input(0)))));
            },
            ["abs"] = c => c.Give(0, c.B.Mul(c.Grad, c.B.Op("sign", c.Input(0)))),
            ["cast"] = c => c.Give(0, c.B.Cast(c.Grad, c.B.DtypeOf(c.Input(0)))),

            // math
            ["exp"] = c => c.Give(0, c.B.Mul(c.Grad, c.Output())),
            ["log"] = c => c.Give(0, c.B.Div(c.Grad, c.Input(0))),
            ["sqrt"] = c => c.Give(0, c.B.Div(c.B.Mul(c.Grad, 0.5), c.Output())),
            ["rsqrt"] = c =>
            {
                // d/dx x^-1/2 = -1/2 y^3
                var y = c.Output();
                c.Give(0, c.B.Mul(c.B.Mul(c.Grad, -0.5), c.B.Mul(y, c.B.Mul(y, y))));
            },
            ["sin"] = c => c.Give(0, c.B.Mul(c.Grad, c.B.Op("cos", c.Input(0)))),
            ["cos"] = c => c.Give(0, c.B.Neg(c.B.Mul(c.Grad, c.B.Op("sin", c.Input(0))))),
            ["tanh"] = c =>
            {
                var y = c.Output();
                c.Give(0, c.B.Mul(c.Grad, c.B.Sub(c.B.Scalar(1, y), c.B.Mul(y, y))));
            },
            ["erf"] = c =>
            {
                // 2/sqrt(pi) * exp(-x^2)
                var x = c.Input(0);
                var e = c.B.Op("exp", c.B.Neg(c.B.Mul(x, x)));
                c.Give(0, c.B.Mul(c.B.Mul(c.Grad, 2 / Math.Sqrt(Math.PI)), e));
            },

            // activations
            ["relu"] = c =>
            {
                var x = c.Input(0);
                var positive = c.B.Op("gt", x, c.B.Scalar(0, x));
                c.Give(0, c.B.Op("where", [positive, c.Grad, c.B.Scalar(0, x)]));
            },
            ["sigmoid"] = c =>
            {
                var y = c.Output();
                c.Give(0, c.B.Mul(c.Grad, c.B.Mul(y, c.B.Sub(c.B.Scalar(1, y), y))));
            },
            ["swish"] = c =>
            {
                // y = x * s, s = sigmoid(x): dy/dx = s + x * s * (1 - s) = y + s * (1 - y)
                var y = c.Output();
                var s = c.B.Op("sigmoid", c.Input(0));
                c.Give(0, c.B.Mul(c.Grad, c.B.Add(y, c.B.Mul(s, c.B.Sub(c.B.Scalar(1, y), y)))));
            },
            ["gelu"] = Gelu,
            ["leaky_relu"] = c =>
            {
                var x = c.Input(0);
                var slope = c.Attrs.Get("negative_slope").Floats[0];
                c.Give(0, c.B.Op("where", [c.B.Op("gt", x, c.B.Scalar(0, x)), c.Grad, c.B.Mul(c.Grad, slope)]));
            },
            ["elu"] = c =>
            {
                // x <= 0: y = alpha (e^x - 1), so dy/dx = y + alpha
                var x = c.Input(0);
                var alpha = c.B.Scalar(c.Attrs.Get("alpha").Floats[0], x);
                c.Give(0, c.B.Op("where", [c.B.Op("gt", x, c.B.Scalar(0, x)), c.Grad, c.B.Mul(c.Grad, c.B.Add(c.Output(), alpha))]));
            },
            ["selu"] = c =>
            {
                // x <= 0: y = scale alpha (e^x - 1), so dy/dx = y + scale alpha
                var x = c.Input(0);
                var neg = c.B.Add(c.Output(), c.B.Scalar(SeluScale * SeluAlpha, x));
                c.Give(0, c.B.Op("where", [c.B.Op("gt", x, c.B.Scalar(0, x)), c.B.Mul(c.Grad, SeluScale), c.B.Mul(c.Grad, neg)]));
            },
            ["softplus"] = c =>
            {
                // y = log(1 + e^(beta x)) / beta, linear where beta x > threshold
                var x = c.Input(0);
                var bx = c.B.Mul(x, c.Attrs.Get("beta").Floats[0]);
                var linear = c.B.Op("gt", bx, c.B.Scalar(c.Attrs.Get("threshold").Floats[0], x));
                c.Give(0, c.B.Op("where", [linear, c.Grad, c.B.Mul(c.Grad, c.B.Op("sigmoid", bx))]));
            },
            ["softsign"] = c =>
            {
                var d = c.B.Add(c.B.Scalar(1, c.Input(0)), c.B.Op("abs", c.Input(0)));
                c.Give(0, c.B.Div(c.Grad, c.B.Mul(d, d)));
            },
            ["relu6"] = c => c.Give(0, Inside(c, 0, 6, c.Grad)),
            ["hardsigmoid"] = c => c.Give(0, Inside(c, -3, 3, c.B.Mul(c.Grad, 1.0 / 6))),
            ["hardswish"] = c =>
            {
                // y = x relu6(x + 3) / 6: 0 below -3, x above 3, (2x + 3) / 6 between
                var x = c.Input(0);
                var mid = c.B.Mul(c.Grad, c.B.Mul(c.B.Add(c.B.Mul(x, 2), c.B.Scalar(3, x)), 1.0 / 6));
                var upper = c.B.Op("where", [c.B.Op("gt", x, c.B.Scalar(3, x)), c.Grad, mid]);
                c.Give(0, c.B.Op("where", [c.B.Op("lt", x, c.B.Scalar(-3, x)), c.B.Scalar(0, x), upper]));
            },
            ["clamp"] = c =>
            {
                var b = c.B;
                var x = c.Input(0);
                var below = b.Op("lt", x, c.Input(1));
                var above = b.Op("gt", x, c.Input(2));
                var zero = b.Scalar(0, x);
                if (c.Needs(0)) c.Give(0, b.Op("where", [below, zero, b.Op("where", [above, zero, c.Grad])]));
                if (c.Needs(1)) c.GiveSummed(1, b.Op("where", [below, c.Grad, zero]));
                if (c.Needs(2)) c.GiveSummed(2, b.Op("where", [above, c.Grad, zero]));
            },

            // piecewise constant: no gradient reaches the operand
            ["floor"] = c => { },
            ["ceil"] = c => { },
            ["round"] = c => { },
            ["sign"] = c => { },

            // more math
            ["log2"] = c => c.Give(0, c.B.Div(c.B.Mul(c.Grad, 1 / Math.Log(2)), c.Input(0))),
            ["log10"] = c => c.Give(0, c.B.Div(c.B.Mul(c.Grad, 1 / Math.Log(10)), c.Input(0))),
            ["tan"] = c =>
            {
                var y = c.Output();
                c.Give(0, c.B.Mul(c.Grad, c.B.Add(c.B.Scalar(1, y), c.B.Mul(y, y))));
            },
            ["asin"] = c => c.Give(0, c.B.Mul(c.Grad, OneMinusSquareRsqrt(c))),
            ["acos"] = c => c.Give(0, c.B.Neg(c.B.Mul(c.Grad, OneMinusSquareRsqrt(c)))),
            ["atan"] = c =>
            {
                var x = c.Input(0);
                c.Give(0, c.B.Div(c.Grad, c.B.Add(c.B.Scalar(1, x), c.B.Mul(x, x))));
            },
            ["sinh"] = c => c.Give(0, c.B.Mul(c.Grad, c.B.Op("cosh", c.Input(0)))),
            ["cosh"] = c => c.Give(0, c.B.Mul(c.Grad, c.B.Op("sinh", c.Input(0)))),

            // linear algebra
            ["matmul"] = MatMul,
            ["batch_matmul"] = MatMul,
            ["dot"] = c =>
            {
                if (c.Needs(0)) c.Give(0, c.B.Mul(c.Grad, c.Input(1)));
                if (c.Needs(1)) c.Give(1, c.B.Mul(c.Grad, c.Input(0)));
            },
            ["outer"] = c =>
            {
                // y[i, j] = a[i] b[j]
                var b = c.B;
                long m = b.Dims(c.Input(0))[0];
                if (c.Needs(0))
                    c.Give(0, b.Op("reduce_sum", b.Mul(c.Grad, c.Input(1)), ("axes", AttrValue.OfInts(1))));
                if (c.Needs(1))
                    c.Give(1, b.Op("reduce_sum", b.Mul(c.Grad, b.Reshape(c.Input(0), [m, 1])), ("axes", AttrValue.OfInts(0))));
            },

            // layout
            ["reshape"] = Unshape,
            ["flatten"] = Unshape,
            ["squeeze"] = Unshape,
            ["unsqueeze"] = Unshape,
            ["expand"] = c => c.GiveSummed(0, c.Grad),
            ["expand_as"] = c => c.GiveSummed(0, c.Grad),
            ["transpose"] = c => c.Give(0, c.B.Op("transpose", c.Grad,
                ("dim0", AttrValue.Int(c.Attrs.Int("dim0"))), ("dim1", AttrValue.Int(c.Attrs.Int("dim1"))))),
            ["concat"] = Concat,
            ["stack"] = Stack,
            ["split"] = c => c.Give(0, c.B.Op("concat", Grads(c), ("axis", AttrValue.Int(c.Attrs.Int("axis"))))),
            ["chunk"] = c => c.Give(0, c.B.Op("concat", Grads(c), ("axis", AttrValue.Int(c.Attrs.Int("axis"))))),
            ["unstack"] = c => c.Give(0, c.B.Op("stack", Grads(c), ("axis", AttrValue.Int(c.Attrs.Int("axis"))))),
            ["narrow"] = Narrow,
            ["slice"] = Slice,
            ["pad"] = Pad,
            ["tile"] = c => Tile(c, "reps"),
            ["repeat"] = c => Tile(c, "repeats"),
            ["roll"] = c =>
            {
                var shifts = c.Attrs.Ints("shifts").ToArray();
                for (int i = 0; i < shifts.Length; i++) shifts[i] = -shifts[i];
                c.Give(0, c.B.Op("roll", c.Grad, ("shifts", AttrValue.OfInts(shifts)), ("axes", AttrValue.OfInts(c.Attrs.Ints("axes").ToArray()))));
            },
            ["permute"] = c =>
            {
                var perm = c.Attrs.Ints("perm");
                var inverse = new long[perm.Length];
                for (int i = 0; i < perm.Length; i++) inverse[GradContext.Axis(perm[i], perm.Length)] = i;
                c.Give(0, c.B.Op("permute", c.Grad, ("perm", AttrValue.OfInts(inverse))));
            },

            // reductions
            ["reduce_sum"] = c => c.Give(0, Unreduce(c, c.Grad)),
            ["reduce_mean"] = c =>
            {
                long count = 1;
                var dims = c.B.Dims(c.Input(0));
                foreach (int a in ReducedAxes(c)) count *= dims[a];
                c.Give(0, Unreduce(c, c.B.Mul(c.Grad, 1.0 / count)));
            },
            ["reduce_max"] = Extremum,
            ["reduce_min"] = Extremum,
            ["reduce_l1"] = c => c.Give(0, c.B.Mul(Unreduce(c, c.Grad), c.B.Op("sign", c.Input(0)))),
            ["reduce_l2"] = c =>
            {
                // d|x|/dx = x / |x|
                var b = c.B;
                c.Give(0, b.Mul(Unreduce(c, c.Grad), b.Div(c.Input(0), Unreduce(c, c.Output()))));
            },

            // selection
            ["where"] = c =>
            {
                var b = c.B;
                var zero = b.Scalar(0, c.Grad);
                if (c.Needs(1)) c.GiveSummed(1, b.Op("where", [c.Input(0), c.Grad, zero]));
                if (c.Needs(2)) c.GiveSummed(2, b.Op("where", [c.Input(0), zero, c.Grad]));
            },
            ["masked_fill"] = c =>
            {
                var b = c.B;
                var zero = b.Scalar(0, c.Grad);
                if (c.Needs(0)) c.Give(0, b.Op("where", [c.Input(1), zero, c.Grad]));
                if (c.Needs(2)) c.GiveSummed(2, b.Op("where", [c.Input(1), c.Grad, zero]));
            },

            // normalization
            ["softmax"] = c =>
            {
                // dx = y * (dy - sum(dy * y, axis))
                var b = c.B;
                var y = c.Output();
                var dot = b.Op("reduce_sum", b.Mul(c.Grad, y), AxisAttr(c), ("keepdims", AttrValue.Bool(true)));
                c.Give(0, b.Mul(y, b.Sub(c.Grad, dot)));
            },
            ["log_softmax"] = c =>
            {
                // dx = dy - exp(y) * sum(dy, axis)
                var b = c.B;
                var sum = b.Op("reduce_sum", c.Grad, AxisAttr(c), ("keepdims", AttrValue.Bool(true)));
                c.Give(0, b.Sub(c.Grad, b.Mul(b.Op("exp", c.Output()), sum)));
            },
            ["layernorm"] = LayerNorm,
            ["rmsnorm"] = RmsNorm,
        }.ToFrozenDictionary(StringComparer.Ordinal);

        /// <summary>A shape-only op: the gradient is reshaped back.</summary>
        private static void Unshape(GradContext c) => c.Give(0, c.B.Reshape(c.Grad, c.B.Dims(c.Input(0))));

        private static (string, AttrValue) AxisAttr(GradContext c) =>
            ("axes", AttrValue.OfInts(GradContext.Axis(c.Attrs.Int("axis"), c.B.Rank(c.Input(0)))));

        private static int[] ReducedAxes(GradContext c)
        {
            int rank = c.B.Rank(c.Input(0));
            var axes = c.Attrs.Ints("axes");
            if (axes.Length == 0) return [.. Enumerable.Range(0, rank)];
            var r = new int[axes.Length];
            for (int i = 0; i < r.Length; i++) r[i] = GradContext.Axis(axes[i], rank);
            return r;
        }

        private static ValueId Unreduce(GradContext c, ValueId grad) =>
            c.B.Unreduce(grad, c.B.Dims(c.Input(0)), ReducedAxes(c), c.Attrs.Bool("keepdims"));

        private static void Gelu(GradContext c)
        {
            var b = c.B;
            var x = c.Input(0);
            ValueId d;
            if (c.Attrs.Int("approximate") == 0)
            {
                // Phi(x) + x * phi(x)
                var cdf = b.Mul(b.Add(b.Scalar(1, x), b.Op("erf", b.Mul(x, 1 / Math.Sqrt(2)))), 0.5);
                var pdf = b.Mul(b.Op("exp", b.Mul(b.Mul(x, x), -0.5)), 1 / Math.Sqrt(2 * Math.PI));
                d = b.Add(cdf, b.Mul(x, pdf));
            }
            else
            {
                // y = x/2 (1 + t), t = tanh(k (x + 0.044715 x^3)):
                // dy/dx = (1 + t)/2 + x/2 (1 - t^2) k (1 + 3 * 0.044715 x^2)
                double k = Math.Sqrt(2 / Math.PI);
                var x2 = b.Mul(x, x);
                var inner = b.Mul(b.Add(x, b.Mul(b.Mul(x2, x), 0.044715)), k);
                var t = b.Op("tanh", inner);
                var one = b.Scalar(1, x);
                var dinner = b.Mul(b.Add(one, b.Mul(x2, 3 * 0.044715)), k);
                d = b.Add(b.Mul(b.Add(one, t), 0.5), b.Mul(b.Mul(b.Mul(x, 0.5), b.Sub(one, b.Mul(t, t))), dinner));
            }
            c.Give(0, b.Mul(c.Grad, d));
        }

        /// <summary>
        /// C = op(A) @ op(B), op transposing the last two dims when its flag is set. Batch dims broadcast, so each
        /// gradient is summed back to its operand's shape.
        /// </summary>
        private static void MatMul(GradContext c)
        {
            var b = c.B;
            string name = c.Graph.Op(c.Node).Name;
            bool ta = c.Attrs.Bool("transpose_a"), tb = c.Attrs.Bool("transpose_b");
            var dc = c.Grad;
            var a = c.Input(0);
            var bm = c.Input(1);
            if (c.Needs(0))
            {
                // dop(A) = dC @ op(B)^T; with ta, dA = op(B) @ dC^T
                var da = ta
                    ? b.Op(name, bm, dc, ("transpose_a", AttrValue.Bool(tb)), ("transpose_b", AttrValue.Bool(true)))
                    : b.Op(name, dc, bm, ("transpose_b", AttrValue.Bool(!tb)));
                c.GiveSummed(0, da);
            }
            if (c.Needs(1))
            {
                // dop(B) = op(A)^T @ dC; with tb, dB = dC^T @ op(A)
                var db = tb
                    ? b.Op(name, dc, a, ("transpose_a", AttrValue.Bool(true)), ("transpose_b", AttrValue.Bool(ta)))
                    : b.Op(name, a, dc, ("transpose_a", AttrValue.Bool(!ta)));
                c.GiveSummed(1, db);
            }
        }

        /// <summary>The axes a layernorm or rmsnorm normalizes: [axis, rank).</summary>
        private static long[] NormAxes(GradContext c, out long count)
        {
            var dims = c.B.Dims(c.Input(0));
            int first = GradContext.Axis(c.Attrs.Int("axis"), dims.Length);
            var axes = new long[dims.Length - first];
            count = 1;
            for (int i = 0; i < axes.Length; i++)
            {
                axes[i] = first + i;
                count *= dims[first + i];
            }
            return axes;
        }

        private static void LayerNorm(GradContext c)
        {
            // xh = (x - mean) * r, r = rsqrt(var + eps); y = xh * gamma + beta
            // dxh = dy * gamma; dx = r * (dxh - mean(dxh) - xh * mean(dxh * xh))
            var b = c.B;
            var x = c.Input(0);
            var axes = NormAxes(c, out _);
            (string, AttrValue)[] over = [("axes", AttrValue.OfInts(axes)), ("keepdims", AttrValue.Bool(true))];
            var mean = b.Op("reduce_mean", x, over);
            var centered = b.Sub(x, mean);
            var variance = b.Op("reduce_mean", b.Mul(centered, centered), over);
            var r = b.Op("rsqrt", b.Add(variance, b.Scalar(c.Attrs.Get("eps").Floats[0], x)));
            var xh = b.Mul(centered, r);

            bool hasGamma = c.InputCount > 1, hasBeta = c.InputCount > 2;
            if (hasGamma && c.Needs(1)) c.GiveSummed(1, b.Mul(c.Grad, xh));
            if (hasBeta && c.Needs(2)) c.GiveSummed(2, c.Grad);
            if (!c.Needs(0)) return;
            var dxh = hasGamma ? b.Mul(c.Grad, c.Input(1)) : c.Grad;
            var m1 = b.Op("reduce_mean", dxh, over);
            var m2 = b.Op("reduce_mean", b.Mul(dxh, xh), over);
            c.Give(0, b.Mul(r, b.Sub(b.Sub(dxh, m1), b.Mul(xh, m2))));
        }

        private static void RmsNorm(GradContext c)
        {
            // y = x * r * gamma, r = rsqrt(mean(x^2) + eps)
            // dxh = dy * gamma; dx = r * (dxh - xh * mean(dxh * xh)), xh = x * r
            var b = c.B;
            var x = c.Input(0);
            var axes = NormAxes(c, out _);
            (string, AttrValue)[] over = [("axes", AttrValue.OfInts(axes)), ("keepdims", AttrValue.Bool(true))];
            var r = b.Op("rsqrt", b.Add(b.Op("reduce_mean", b.Mul(x, x), over), b.Scalar(c.Attrs.Get("eps").Floats[0], x)));
            var xh = b.Mul(x, r);

            bool hasGamma = c.InputCount > 1;
            if (hasGamma && c.Needs(1)) c.GiveSummed(1, b.Mul(c.Grad, xh));
            if (!c.Needs(0)) return;
            var dxh = hasGamma ? b.Mul(c.Grad, c.Input(1)) : c.Grad;
            var m = b.Op("reduce_mean", b.Mul(dxh, xh), over);
            c.Give(0, b.Mul(r, b.Sub(dxh, b.Mul(xh, m))));
        }
    }
}
