using Helios.Compiler.Hir;
using Helios.Compiler.Tests.Fir;

namespace Helios.Compiler.Tests.Hir
{
    /// <summary>Lowering typed programs to the flat HIR: inlining, params, consts, attributes and metadata.</summary>
    public class HirLoweringTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private static HirGraph Clean(FirHelper.Result r)
        {
            Assert.Equal("", r.Messages);
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics);
            Assert.Equal("", r.Messages);
            Assert.NotNull(g);
            Assert.Empty(HirVerifier.Verify(g, compacted: true));
            return g;
        }

        private HirGraph Lower(string models, string run) => Clean(_h.Resolve("#compiler optimize(2)\n" + models + run));

        private static IEnumerable<(NodeId Node, string Op)> Nodes(HirGraph g) =>
            Enumerable.Range(0, g.NodeCount).Select(i => (new NodeId(i), g.Op(new NodeId(i)).Name));

        private const string B =
            "model B:\n    init():\n        self.w: tensor[float32, (8, 8)] = param()\n" +
            "    forward(y: tensor[float32, (4, 8)]):\n        return y @ self.w\n    backward() = default\n";

        [Fact]
        public void FullTransformerExample()
        {
            var g = Clean(_h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm)));
            Snapshot.Match(HirPrinter.Print(g));
        }

        [Fact]
        public void CallingOneMemberTwiceSharesItsParams()
        {
            var g = Lower(B + "model M:\n    init():\n        self.a = B()\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        return self.a.forward(self.a.forward(x))\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            Assert.Single(Nodes(g), n => n.Op == "param");
            var matmuls = Nodes(g).Where(n => n.Op == "matmul").ToArray();
            Assert.Equal(2, matmuls.Length);
            Assert.All(matmuls, m => Assert.Equal("a", g.Scope(m.Node)));
            Assert.Equal("a.w", g.Name(g.Operands(matmuls[0].Node)[1]));
            Assert.Equal(g.Operands(matmuls[0].Node)[1], g.Operands(matmuls[1].Node)[1]);
            Assert.Equal(g.Result(matmuls[0].Node), g.Operands(matmuls[1].Node)[0]);
        }

        [Fact]
        public void TwoMembersOfOneModelHaveSeparateParams()
        {
            var g = Lower(B + "model M:\n    init():\n        self.a = B()\n        self.b = B()\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        return self.a.forward(x) + self.b.forward(x)\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            Assert.Equal(["a.w", "b.w"], Nodes(g).Where(n => n.Op == "param").Select(n => g.Name(g.Result(n.Node))));
            Assert.Equal(["a", "b", ""], Nodes(g).Where(n => n.Op is "matmul" or "add").Select(n => g.Scope(n.Node)));
        }

        [Fact]
        public void ParamInitBecomesAnAttributeOnlyWhenWritten()
        {
            var g = Lower("model M:\n    init():\n        self.a: tensor[float32, (4)] = param(init=zeros)\n" +
                          "        self.b: tensor[float32, (4)] = param(init=uniform)\n        self.c: tensor[float32, (4)] = param()\n" +
                          "    forward(x: tensor[float32, (4)]):\n        return x + self.a + self.b + self.c\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            var text = HirPrinter.Print(g);
            Assert.Contains("param \"a\" {init=0} : float32[4]", text);
            Assert.Contains("param \"b\" {init=7} : float32[4]", text);
            Assert.Contains("param \"c\" : float32[4]", text);
        }

        [Fact]
        public void NestedSubmodelParamsAreNamedByTheirPath()
        {
            const string outer = "model O:\n    init():\n        self.inner = B()\n" +
                "    forward(z: tensor[float32, (4, 8)]):\n        return relu(self.inner.forward(z))\n    backward() = default\n";
            var g = Lower(B + outer + "model M:\n    init():\n        self.o = O()\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        return self.o.forward(x)\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            var p = Nodes(g).Single(n => n.Op == "param").Node;
            Assert.Equal("o.inner.w", g.Name(g.Result(p)));
            Assert.Equal("o.inner", g.Scope(p));
            Assert.Equal("o.inner", g.Scope(Nodes(g).Single(n => n.Op == "matmul").Node));
            Assert.Equal("o", g.Scope(Nodes(g).Single(n => n.Op == "relu").Node));
        }

        [Fact]
        public void ScalarOperandBecomesARankZeroConst()
        {
            var g = Lower("model M:\n    init(k: float):\n        self.s = k * 2\n" +
                          "    forward(x: tensor[float16, (4)]):\n        return x * self.s - 1\n    backward() = default\n",
                          "run M(k=0.25):\n    forward(x)\n");
            Assert.Equal(
                "(hir\n" +
                "  %0 = input \"x\" : float16[4]\n" +
                "  %1 = const 0.5 : float16[]\n" +
                "  %2 = mul %0, %1 : float16[4]\n" +
                "  %3 = const 1 : float16[]\n" +
                "  %4 = sub %2, %3 : float16[4]\n" +
                "  return %4)\n", HirPrinter.Print(g));
        }

        [Fact]
        public void AttributesAreFoldedPerInstance()
        {
            const string c = "model C:\n    init(n: int):\n        self.k = n\n" +
                "    forward(y: tensor[float32, (4, 8)]):\n        return chunk(y, chunks=self.k, axis=1)[0]\n    backward() = default\n";
            var g = Lower(c + "model M:\n    init():\n        self.a = C(n=2)\n        self.b = C(n=4)\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        return tuple(self.a.forward(x), self.b.forward(x))\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            var text = HirPrinter.Print(g);
            Assert.Contains("%1, %2 = chunk %0 {chunks=2, axis=1} : float32[4, 4], float32[4, 4]  ; a", text);
            Assert.Contains("%3, %4, %5, %6 = chunk %0 {chunks=4, axis=1} : float32[4, 2], float32[4, 2], float32[4, 2], float32[4, 2]  ; b", text);
        }

        [Fact]
        public void TupleAssignmentAndIndexingAddNoNodes()
        {
            var g = Lower("model M:\n    init():\n        self.z = 0\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        a, b = chunk(x, chunks=2, axis=1)\n        c = chunk(x, chunks=2, axis=1)\n" +
                          "        return tuple(a + c[1], b)\n    backward() = default\n",
                          "run M():\n    forward(x)\n");
            Assert.Equal(["input", "chunk", "chunk", "add"], Nodes(g).Select(n => n.Op));
            var add = new NodeId(3);
            Assert.Equal([g.Result(new NodeId(1), 0), g.Result(new NodeId(2), 1)], g.Operands(add).ToArray());
            Assert.Equal([g.Result(add), g.Result(new NodeId(1), 1)], g.Outputs.ToArray());
        }

        [Fact]
        public void PragmaLevelIsInheritedByInlinedBodies()
        {
            var g = Lower(B + "model M:\n    init():\n        self.a = B()\n" +
                          "    forward(x: tensor[float32, (4, 8)]):\n        #pragma optimize(4)\n        y = self.a.forward(x)\n        #pragma end\n" +
                          "        return relu(y)\n    backward() = optimize_default(4)\n",
                          "run M():\n    forward(x)\n");
            Assert.Equal(4, g.OptLevel(Nodes(g).Single(n => n.Op == "matmul").Node));
            Assert.Equal(-1, g.OptLevel(Nodes(g).Single(n => n.Op == "relu").Node));
            Assert.Equal(-1, g.OptLevel(Nodes(g).Single(n => n.Op == "param").Node));
        }

        [Fact]
        public void InputsTakeTheRunLabels()
        {
            var g = Lower("model M:\n    init():\n        self.z = 0\n" +
                          "    forward(x: tensor[float32, (4)], y: tensor[float32, (4)]):\n        return x + y\n    backward() = default\n",
                          "run M():\n    forward(tokens, mask)\n");
            Assert.Equal(["tokens", "mask"], Nodes(g).Where(n => n.Op == "input").Select(n => g.Name(g.Result(n.Node))));
        }

        [Fact]
        public void TypeErrorsStopLowering()
        {
            var r = _h.Resolve("#compiler optimize(2)\nmodel M:\n    init():\n        self.z = 0\n" +
                               "    forward(x: tensor[float32, (4, 8)]):\n        return x @ x\n    backward() = default\nrun M():\n    forward(x)\n");
            Assert.Null(HirLowering.Lower(r.Program, r.Project.Diagnostics));
            Assert.StartsWith("H-0600-", r.Codes);
        }

        [Fact]
        public void ResolverErrorsStopLowering()
        {
            var r = _h.Resolve("#compiler optimize(2)\nmodel M:\n    init():\n        self.z = 0\n" +
                               "    forward(x: tensor[float32, (4)]):\n        return undefined\n    backward() = default\nrun M():\n    forward(x)\n");
            Assert.Null(HirLowering.Lower(r.Program, r.Project.Diagnostics));
            Assert.Equal("H-0300-0001", r.Codes);
        }
    }
}
