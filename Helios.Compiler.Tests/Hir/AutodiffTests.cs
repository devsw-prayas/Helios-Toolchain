using Helios.Compiler.Diagnostics;
using Helios.Compiler.Hir;
using Helios.Compiler.Hir.Autodiff;
using Helios.Compiler.Hlx;
using Helios.Compiler.Lir;
using Helios.Compiler.Tests.Fir;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Hir
{
    public class AutodiffTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private static string Dims(long[] d) => d.Length == 1 ? $"({d[0]})" : $"({string.Join(", ", d)})";

        /// <summary>
        /// Builds a model with the given params and inputs (all float32) whose forward() runs <paramref name="body"/>,
        /// lowers it, and differentiates it.
        /// </summary>
        private (HirGraph? Graph, FirHelper.Result Resolved, DiagnosticBag Diags) Differentiate(
            (string Name, long[] Dims)[] parms, (string Name, long[] Dims)[] inputs, string body)
        {
            var init = string.Concat(parms.Select(p => $"        self.{p.Name}: tensor[float32, {Dims(p.Dims)}] = param()\n"));
            if (parms.Length == 0) init = "        self.k = 1\n";
            var sig = string.Join(", ", inputs.Select(i => $"{i.Name}: tensor[float32, {Dims(i.Dims)}]"));
            var labels = string.Join(", ", inputs.Select(i => i.Name));
            var r = _h.Resolve($"#compiler optimize(0)\nmodel M:\n    init():\n{init}    forward({sig}):\n{body}" +
                               $"    backward() = default\nrun M():\n    forward({labels})\n    backward() = default\n");
            var diags = r.Project.Diagnostics;
            var g = HirLowering.Lower(r.Program, diags);
            Assert.True(g is not null, r.Messages);
            return (Autodiff.Differentiate(g, diags, SourceLocation.None) ? g : null, r, diags);
        }

        /// <summary>
        /// Differentiates <paramref name="body"/> and checks every gradient element against a central finite
        /// difference of the loss, on the raw backward graph and again after the graph optimizations.
        /// </summary>
        private void Check(string body, (string Name, long[] Dims)[] parms, (string Name, long[] Dims)[] inputs, bool positive = false)
        {
            var (g, r, _) = Differentiate(parms, inputs, body);
            Assert.True(g is not null, r.Messages);
            Assert.Empty(HirVerifier.Verify(g));

            var rng = new Random(1234);
            Tensor Random(long[] dims)
            {
                var data = new double[Tensor.Numel(dims)];
                for (int i = 0; i < data.Length; i++) data[i] = positive ? 0.5 + rng.NextDouble() : rng.NextDouble() * 2 - 1;
                return new Tensor(dims, data);
            }
            var bind = new Dictionary<string, Tensor>();
            foreach (var (name, dims) in inputs.Concat(parms)) bind[name] = Random(dims);

            CheckAgainstFiniteDifferences(g, parms, bind);
            CheckAgainstFiniteDifferences(HirPasses.Optimize(g, 2), parms, bind);
        }

        private static void CheckAgainstFiniteDifferences(HirGraph graph, (string Name, long[] Dims)[] parms, Dictionary<string, Tensor> bind)
        {
            {
                Assert.Equal(1 + parms.Length, graph.Outputs.Length);
                var outs = HirInterpreter.Run(graph, bind);
                for (int p = 0; p < parms.Length; p++)
                {
                    var (name, _) = parms[p];
                    Assert.Equal(name + ".grad", graph.OutputName(1 + p));
                    var grad = outs[1 + p];
                    Assert.Equal(parms[p].Dims, grad.Dims);
                    var value = bind[name];
                    for (int i = 0; i < value.Data.Length; i++)
                    {
                        const double h = 1e-6;
                        double saved = value.Data[i];
                        value.Data[i] = saved + h;
                        double up = HirInterpreter.Run(graph, bind)[0].Scalar;
                        value.Data[i] = saved - h;
                        double down = HirInterpreter.Run(graph, bind)[0].Scalar;
                        value.Data[i] = saved;
                        double numeric = (up - down) / (2 * h);
                        double tolerance = 1e-5 * Math.Max(1, Math.Abs(numeric));
                        Assert.True(Math.Abs(numeric - grad.Data[i]) <= tolerance,
                            $"{name}[{i}]: rule gives {grad.Data[i]}, finite difference {numeric}\n{HirPrinter.Print(graph)}");
                    }
                }
            }
        }

        private static readonly (string, long[])[] W = [("w", [3, 4])];
        private static readonly (string, long[])[] X = [("x", [2, 3])];

        private void Unary(string op, bool positive = false) =>
            Check($"        return reduce_sum({op}(x @ self.w) * x2)\n", W, [("x", [2, 3]), ("x2", [2, 4])], positive);

        [Theory]
        [InlineData("neg")] [InlineData("abs")] [InlineData("exp")] [InlineData("sin")] [InlineData("cos")]
        [InlineData("tanh")] [InlineData("erf")] [InlineData("relu")] [InlineData("sigmoid")] [InlineData("swish")]
        [InlineData("gelu")] [InlineData("identity")] [InlineData("leaky_relu")] [InlineData("elu")] [InlineData("selu")]
        [InlineData("softplus")] [InlineData("softsign")] [InlineData("sinh")] [InlineData("cosh")] [InlineData("atan")]
        public void UnaryRules(string op) => Unary(op);

        [Theory]
        [InlineData("relu6(x @ self.w * 3.0)")]
        [InlineData("hardsigmoid(x @ self.w * 2.0)")]
        [InlineData("hardswish(x @ self.w * 2.0)")]
        [InlineData("tan(x @ self.w * 0.3)")]
        [InlineData("asin(x @ self.w * 0.2)")]
        [InlineData("acos(x @ self.w * 0.2)")]
        [InlineData("softplus(x @ self.w * 10.0, threshold=5.0)")]
        [InlineData("floor(x @ self.w * 3.0) + ceil(x @ self.w) + round(x @ self.w * 2.0) + sign(x @ self.w) + x @ self.w")]
        public void PiecewiseAndRangedRules(string expr) =>
            Check($"        return reduce_sum(({expr}) * x2)\n", [("w", [3, 4])], [("x", [2, 3]), ("x2", [2, 4])]);

        [Fact]
        public void ClampRule() =>
            Check("        return reduce_sum(clamp(x @ self.w * 2.0, self.lo - 1.0, self.hi + 1.0) * x2)\n",
                  [("w", [3, 4]), ("lo", [4]), ("hi", [4])], [("x", [2, 3]), ("x2", [2, 4])]);

        [Theory]
        [InlineData("log")] [InlineData("sqrt")] [InlineData("rsqrt")] [InlineData("log2")] [InlineData("log10")]
        public void UnaryRulesOnPositiveValues(string op) => Unary(op, positive: true);

        [Fact]
        public void TanhApproximateGelu() => Check("        return reduce_sum(gelu(x @ self.w, approximate=1) * x)\n", [("w", [3, 3])], X);

        [Theory]
        [InlineData("+")] [InlineData("-")] [InlineData("*")]
        public void BinaryRulesBroadcast(string op) =>
            Check($"        return reduce_sum((x {op} self.b) {op} (self.c {op} x) * x)\n", [("b", [3]), ("c", [2, 1])], X);

        [Fact]
        public void DivAndPow() =>
            Check("        return reduce_sum(self.a / self.b + self.a ** self.b + x ** 2.0)\n", [("a", [2, 3]), ("b", [3])], X, positive: true);

        [Fact]
        public void SameValueUsedTwice() => Check("        return reduce_sum(self.a * self.a * x)\n", [("a", [2, 3])], X);

        [Theory]
        [InlineData("x @ self.w")]
        [InlineData("matmul(x, self.w, transpose_a=1)")]
        [InlineData("matmul(x, self.w, transpose_b=1)")]
        [InlineData("matmul(x, self.w, transpose_a=1, transpose_b=1)")]
        public void MatMulFlags(string expr)
        {
            // x is [2, 3] or [3, 2]; w is [3, 3] so every flag combination types
            Check($"        return reduce_sum(sin({expr}))\n", [("w", [3, 3])], [("x", [3, 3])]);
        }

        [Fact]
        public void BatchedMatMulSumsTheBatch() =>
            Check("        return reduce_sum(sin(x @ self.w) @ self.v)\n", [("w", [3, 4]), ("v", [2, 4, 2])], [("x", [2, 5, 3])]);

        [Fact]
        public void LayoutRules() =>
            Check("        a = transpose(self.w, dim0=0, dim1=1)\n" +
                  "        b = reshape(permute(x @ a, perm=tuple(1, 0)), shape=8)\n" +
                  "        c = expand(self.v, shape=tuple(2, 4))\n" +
                  "        return reduce_sum(sin(b) * reshape(c, shape=8))\n",
                  [("w", [4, 3]), ("v", [4])], X);

        [Fact]
        public void ReductionRules() =>
            Check("        a = reduce_mean(sin(x @ self.w), axes=1, keepdims=1)\n" +
                  "        b = reduce_sum(cos(x @ self.w), axes=0)\n" +
                  "        return reduce_sum(a * x) + reduce_mean(b * b)\n",
                  [("w", [3, 3])], X);

        [Fact]
        public void ExtremumAndNormReductions() =>
            Check("        h = x @ self.w\n" +
                  "        a = reduce_max(h, axes=1, keepdims=1) * x + reduce_min(h, axes=0) * x\n" +
                  "        return reduce_sum(a) + reduce_l1(h) + reduce_l2(h * x)\n",
                  [("w", [3, 3])], X);

        [Fact]
        public void TiesShareTheGradient() =>
            // every max appears twice in the concat, so each copy takes half of the gradient
            Check("        h = abs(x @ self.w)\n        return reduce_sum(reduce_max(concat(h, h, axis=1), axes=1))\n",
                  [("w", [3, 3])], X);

        [Fact]
        public void DotAndOuter() =>
            Check("        return dot(self.a, self.b) * reduce_sum(outer(self.a, self.c) * outer(self.b, self.c))\n",
                  [("a", [3]), ("b", [3]), ("c", [2])], X);

        [Fact]
        public void ConcatStackAndSplits() =>
            Check("        h = x @ self.w\n" +
                  "        a, b = chunk(concat(h, self.v, axis=0), chunks=2, axis=1)\n" +
                  "        c, d = split(stack(h, sin(h), axis=0), sizes=tuple(1, 1), axis=0)\n" +
                  "        e, f = unstack(h, axis=0)\n" +
                  "        return reduce_sum(sin(a) * cos(b)) + reduce_sum(c * cos(d)) + reduce_sum(e * sin(f))\n",
                  [("w", [3, 4]), ("v", [1, 4])], X);

        [Fact]
        public void UnusedSplitResultGetsZeros() =>
            Check("        a, b = chunk(x @ self.w, chunks=2, axis=1)\n        return reduce_sum(sin(a))\n", [("w", [3, 4])], X);

        [Fact]
        public void NarrowSlicePad() =>
            Check("        h = x @ self.w\n" +
                  "        a = narrow(h, axis=1, start=-3, length=2)\n" +
                  "        b = slice(h, starts=tuple(1, -4), ends=tuple(9, 3))\n" +
                  "        c = pad(sin(h), pads=tuple(1, 0, 2, 1), value=0.5)\n" +
                  "        return reduce_sum(sin(a)) + reduce_sum(cos(b)) + reduce_sum(c * c)\n",
                  [("w", [3, 4])], X);

        [Fact]
        public void TileRepeatRoll() =>
            Check("        h = x @ self.w\n" +
                  "        a = tile(h, reps=tuple(2, 1, 3))\n" +
                  "        b = repeat(self.v, repeats=tuple(2, 2))\n" +
                  "        c = roll(h, shifts=tuple(1, -1), axes=tuple(0, 1)) + roll(h, shifts=5)\n" +
                  "        return reduce_sum(sin(a)) + reduce_sum(cos(b)) + reduce_sum(c * x2)\n",
                  [("w", [3, 4]), ("v", [4])], [("x", [2, 3]), ("x2", [2, 4])]);

        [Fact]
        public void SoftmaxRules() =>
            Check("        a = softmax(x @ self.w, axis=0)\n        b = log_softmax(x @ self.w)\n" +
                  "        return reduce_sum(a * x) + reduce_sum(b * x)\n",
                  [("w", [3, 3])], X);

        [Fact]
        public void LayerNormRule() =>
            Check("        return reduce_sum(sin(layernorm(x @ self.w, self.g, self.b)))\n",
                  [("w", [3, 4]), ("g", [4]), ("b", [4])], X);

        [Fact]
        public void LayerNormOverSeveralAxes() =>
            Check("        return reduce_sum(sin(layernorm(x @ self.w, axis=-2)) * x2)\n",
                  [("w", [3, 4])], [("x", [2, 3]), ("x2", [2, 4])]);

        [Fact]
        public void RmsNormRule() =>
            Check("        return reduce_sum(sin(rmsnorm(x @ self.w, self.g)))\n", [("w", [3, 4]), ("g", [4])], X);

        [Fact]
        public void SelectionRules() =>
            Check("        a = where(gt(x, 0.0), x @ self.w, self.v)\n" +
                  "        b = masked_fill(x @ self.w, lt(x, 0.0), 2.0)\n" +
                  "        return reduce_sum(sin(a) + cos(b))\n",
                  [("w", [3, 3]), ("v", [3])], X);

        [Fact]
        public void SmallTransformerBlock() =>
            Check("        q = x @ self.wq\n        k = x @ self.wk\n        v = x @ self.wv\n" +
                  "        a = softmax((q @ transpose(k)) * 0.5) @ v\n" +
                  "        h = layernorm(a @ self.wo + x, self.g, self.b)\n" +
                  "        f = gelu(h @ self.w1 + self.b1) @ self.w2\n" +
                  "        return reduce_mean(f * f)\n",
                  [("wq", [4, 4]), ("wk", [4, 4]), ("wv", [4, 4]), ("wo", [4, 4]), ("g", [4]), ("b", [4]),
                   ("w1", [4, 6]), ("b1", [6]), ("w2", [6, 4])],
                  [("x", [2, 3, 4])]);

        [Fact]
        public void OptimizeDefaultSetsTheLevelOfItsBackwardNodes()
        {
            var r = _h.Resolve("#compiler optimize(1)\n" +
                "model Inner:\n    init():\n        self.w: tensor[float32, (3, 3)] = param()\n" +
                "    forward(x: tensor[float32, (2, 3)]):\n        return sin(x @ self.w)\n    backward() = optimize_default(3)\n" +
                "model Outer:\n    init():\n        self.inner = Inner()\n" +
                "    forward(x: tensor[float32, (2, 3)]):\n        return reduce_sum(cos(self.inner.forward(x)))\n    backward() = default\n" +
                "run Outer():\n    forward(x)\n    backward() = default\n");
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics);
            Assert.True(g is not null, r.Messages);
            Assert.True(Autodiff.Differentiate(g, r.Project.Diagnostics, SourceLocation.None), r.Messages);
            var levels = new HashSet<(string, bool, int)>();
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                if (g.Op(n).Name is not ("param" or "const")) levels.Add((g.Scope(n), g.IsBackward(n), g.OptLevel(n)));
            }
            // inner's backward nodes get 3; its forward nodes and everything of outer keep "no region" (-1)
            Assert.Equal(new HashSet<(string, bool, int)> { ("inner", false, -1), ("inner", true, 3), ("", false, -1), ("", true, -1) }, levels);
        }

        // ── Programs that cannot be differentiated ─────────────────

        [Fact]
        public void LossMustBeARankZeroFloat()
        {
            var (g, r, _) = Differentiate(W, X, "        return x @ self.w\n");
            Assert.Null(g);
            Assert.Equal("H-0600-0027", r.Codes);
            Assert.Contains("float32[2, 4]", r.Messages);
        }

        [Fact]
        public void OpWithoutARuleIsNamed()
        {
            var (g, r, _) = Differentiate(W, X, "        return reduce_prod(x @ self.w) + reduce_prod(x @ self.w * 2.0)\n");
            Assert.Null(g);
            Assert.Equal("H-0600-0028", r.Codes); // reported once per op
            Assert.Contains("'reduce_prod' has no gradient rule", r.Messages);
        }

        [Fact]
        public void OpsOffThePathNeedNoRule()
        {
            // reduce_prod only touches the input, so nothing needs its gradient
            var (g, r, _) = Differentiate(W, X, "        return reduce_sum(x * reduce_prod(x) @ self.w)\n");
            Assert.True(g is not null, r.Messages);
        }

        [Fact]
        public void UnusedParamGetsZeros()
        {
            // u only feeds a comparison, so no gradient reaches it
            var (g, r, _) = Differentiate([("w", [3, 4]), ("u", [3])], X, "        return reduce_sum(where(gt(self.u, 0.0), x, 1.0) @ self.w)\n");
            Assert.True(g is not null, r.Messages);
            var text = HirPrinter.Print(g);
            Assert.Contains("\"w.grad\"", text);
            Assert.Contains("\"u.grad\"", text);
            Assert.Contains(" bwd", text);
        }

        [Fact]
        public void BackwardGraphEmitsAVerifiedImage()
        {
            var (g, r, _) = Differentiate(W, X, "        return reduce_mean(gelu(x @ self.w))\n");
            Assert.True(g is not null, r.Messages);
            var opt = HirPasses.Optimize(g, 3);
            var image = HlxEmitter.Emit(opt, FusionMatcher.Run(opt, 3)).ToArray();
            Assert.Empty(HlxVerifier.Verify(image));
            Assert.Contains("output float32[3,4] \"w.grad\"", HlxDisassembler.Disassemble(image));
        }
    }
}
