using Helios.Compiler.Fir;
using Helios.Compiler.Hir;
using Helios.Compiler.Registry;
using Helios.Compiler.Tests.Fir;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Tests.Hir
{
    /// <summary>Constant folding, dead code elimination and common subexpression elimination.</summary>
    public class HirPassesTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private static readonly HirNodeInfo Info = new("", -1, default);
        private static OpSchema S(string name) => OpSchemaRegistry.Schemas[name];

        private static ValueId Node(HirGraph g, string op, HirType t, params ValueId[] operands) =>
            g.Result(g.AddNode(S(op), operands, [t], HirAttrPool.None, Info));

        private static HirGraph Optimize(HirGraph g, int level = 1)
        {
            g = HirPasses.Optimize(g, level);
            Assert.Empty(HirVerifier.Verify(g, compacted: true));
            return g;
        }

        private static string[] Ops(HirGraph g) => [.. Enumerable.Range(0, g.NodeCount).Select(i => g.Op(new NodeId(i)).Name)];

        private HirGraph Forward(string body, int level = 1)
        {
            var r = _h.Resolve($"#compiler optimize({level})\nmodel M:\n    init():\n        self.z = 0\n" +
                               "    forward(x: tensor[float32, (4, 8)]):\n" + body + "    backward() = optimize_default(4)\nrun M():\n    forward(x)\n");
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics);
            Assert.Equal("", string.Join(' ', r.Codes.Split(' ').Where(c => c.StartsWith("H-"))));
            return Optimize(g!, r.Program.Options.OptimizeLevel);
        }

        // ── Constant folding ───────────────────────────────────────

        private static ScalarValue? Fold(string op, Dtype dtype, ScalarValue a, ScalarValue? b = null)
        {
            var g = new HirGraph();
            var t = g.Type(dtype, []);
            var x = g.AddConst(a, t, Info);
            g.AddOutput(b is { } v ? Node(g, op, t, x, g.AddConst(v, t, Info)) : Node(g, op, t, x));
            g = Optimize(g);
            var d = g.Def(g.Outputs[0]);
            return g.Op(d).Name == "const" ? g.ConstValue(d) : null;
        }

        [Fact]
        public void FoldsInTheResultDtype()
        {
            var (a, b) = (ScalarValue.OfFloat(0.1), ScalarValue.OfFloat(0.2));
            Assert.Equal(0.1 + 0.2, Fold("add", Dtype.Float64, a, b)!.Value.Float);
            Assert.Equal((double)(0.1f + 0.2f), Fold("add", Dtype.Float32, a, b)!.Value.Float);
            Assert.Equal((double)((Half)0.1 * (Half)0.2), Fold("mul", Dtype.Float16, a, b)!.Value.Float);
            Assert.Equal(-7, Fold("neg", Dtype.Int32, ScalarValue.OfInt(7))!.Value.Int);
        }

        [Fact]
        public void LeavesResultsItCannotRepresent()
        {
            var one = ScalarValue.OfFloat(1);
            Assert.Null(Fold("div", Dtype.Float32, one, ScalarValue.OfFloat(0)));
            Assert.Null(Fold("add", Dtype.Float16, ScalarValue.OfFloat(65504), ScalarValue.OfFloat(65504)));
            Assert.Null(Fold("add", Dtype.BFloat16, one, one));
            Assert.Null(Fold("add", Dtype.Int8, ScalarValue.OfInt(127), ScalarValue.OfInt(1)));
            Assert.Null(Fold("mul", Dtype.Int64, ScalarValue.OfInt(long.MaxValue), ScalarValue.OfInt(2)));
            Assert.Null(Fold("div", Dtype.Int32, ScalarValue.OfInt(6), ScalarValue.OfInt(3)));
        }

        [Fact]
        public void FoldsChainsAndDropsTheirOperands()
        {
            var g = new HirGraph();
            var t = g.Type(Dtype.Float32, []);
            var two = g.AddConst(ScalarValue.OfFloat(2), t, Info);
            var three = g.AddConst(ScalarValue.OfFloat(3), t, Info);
            var m = g.Type(Dtype.Float32, [4]);
            var x = Node(g, "input", m);
            var six = Node(g, "mul", t, two, three);
            g.AddOutput(Node(g, "mul", m, x, Node(g, "neg", t, six)));
            g = Optimize(g);
            Assert.Equal(["input", "const", "mul"], Ops(g).Order(StringComparer.Ordinal).OrderBy(o => o == "input" ? 0 : o == "const" ? 1 : 2));
            Assert.Contains("const -6.0 : float32[]", HirPrinter.Print(g));
        }

        // ── Dead code ──────────────────────────────────────────────

        [Fact]
        public void RemovesUnusedChains() =>
            Assert.Equal(["input", "neg"], Ops(Forward("        a = relu(x)\n        b = exp(a) * 2\n        return -x\n")));

        [Fact]
        public void KeepsAMultiOutputNodeWithOneUsedResult() =>
            Assert.Equal(["input", "chunk"], Ops(Forward("        a, b = chunk(x, chunks=2, axis=1)\n        return b\n")));

        [Fact]
        public void KeepsUnusedInputsAndEffects()
        {
            var g = new HirGraph();
            var t = g.Type(Dtype.Float32, [4]);
            var x = Node(g, "input", t);
            Node(g, "input", t);
            g.AddNode(S("debug_op"), [Node(g, "exp", t, x)], [], HirAttrPool.None, Info);
            g.AddOutput(x);
            Assert.Equal(["input", "input", "exp", "debug_op"], Ops(Optimize(g)));
        }

        // ── Common subexpressions ──────────────────────────────────

        [Fact]
        public void MergesRepeatedWorkTransitively()
        {
            var g = Forward("        a = relu(exp(x) * 2)\n        b = relu(exp(x) * 2)\n        return tuple(a, b)\n");
            Assert.Equal(["input", "exp", "const", "mul", "relu"], Ops(g));
            Assert.Equal(g.Outputs[0], g.Outputs[1]);
        }

        [Fact]
        public void MergesEveryResultOfAMultiOutputNode() =>
            Assert.Equal(["input", "chunk", "add"],
                         Ops(Forward("        return chunk(x, chunks=2, axis=1)[0] + chunk(x, chunks=2, axis=1)[1]\n")));

        [Fact]
        public void OperandOrderMattersOnlyWhenNotCommutative()
        {
            const string e = "        y = exp(x)\n";
            var sum = Forward(e + "        return tuple(x + y, y + x)\n");
            Assert.Equal(sum.Outputs[0], sum.Outputs[1]);
            var diff = Forward(e + "        return tuple(x - y, y - x)\n");
            Assert.NotEqual(diff.Outputs[0], diff.Outputs[1]);
        }

        [Fact]
        public void DifferentAttributesDoNotMerge() =>
            Assert.Equal(2, Ops(Forward("        return tuple(softmax(x, axis=0), softmax(x, axis=1))\n")).Count(o => o == "softmax"));

        [Fact]
        public void RandomOpsDoNotMerge() =>
            Assert.Equal(2, Ops(Forward("        return dropout(x) + dropout(x)\n")).Count(o => o == "dropout"));

        [Fact]
        public void ZeroAndNegativeZeroAreDifferentConstants()
        {
            var g = new HirGraph();
            var t = g.Type(Dtype.Float32, []);
            foreach (var v in new[] { 0.0, -0.0, 0.0 }) g.AddOutput(g.AddConst(ScalarValue.OfFloat(v), t, Info));
            g = Optimize(g);
            Assert.Equal(2, g.NodeCount);
            Assert.Equal(g.Outputs[0], g.Outputs[2]);
        }

        // ── Levels ─────────────────────────────────────────────────

        [Fact]
        public void LevelZeroChangesNothing() =>
            Assert.Equal(["input", "relu", "exp", "exp", "add"], Ops(Forward("        a = relu(x)\n        return exp(x) + exp(x)\n", level: 0)));

        [Fact]
        public void APragmaRegionRaisesTheLevelForItsNodesOnly()
        {
            var g = Forward("        a = exp(x) + exp(x)\n        #pragma optimize(2)\n        b = relu(x) + relu(x)\n        #pragma end\n        return a + b\n", level: 0);
            Assert.Equal(2, Ops(g).Count(o => o == "exp"));
            Assert.Single(Ops(g), o => o == "relu");
        }

        [Fact]
        public void OptimizingTwiceChangesNothingMore()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            var g = Optimize(HirLowering.Lower(r.Program, r.Project.Diagnostics)!, 3);
            var once = HirPrinter.Print(g);
            Assert.Equal(once, HirPrinter.Print(Optimize(g, 3)));
        }
    }
}
