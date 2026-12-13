using Helios.Compiler.Fir;
using Helios.Compiler.Hir;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Tests.Hir
{
    public class HirVerifierTests
    {
        private static readonly HirNodeInfo Info = new("", -1, default);
        private static OpSchema S(string name) => OpSchemaRegistry.Schemas[name];

        private static (HirGraph G, ValueId X, HirType T) WithInput()
        {
            var g = new HirGraph();
            var t = g.Type(Dtype.Float32, [4, 8]);
            return (g, g.Result(g.AddNode(S("input"), [], [t], HirAttrPool.None, Info)), t);
        }

        [Fact]
        public void CleanGraphPasses()
        {
            var (g, x, t) = WithInput();
            var half = g.Type(Dtype.Float32, [4, 4]);
            var c = g.AddNode(S("chunk"), [x], [half, half], HirAttrPool.None, Info);
            var two = g.AddConst(ScalarValue.OfFloat(2), g.Type(Dtype.Float32, []), Info);
            var m = g.AddNode(S("mul"), [g.Result(c, 0), two], [half], HirAttrPool.None, Info);
            g.AddOutput(g.Result(m));
            g.AddOutput(g.Result(c, 1));
            Assert.Empty(HirVerifier.Verify(g));
            Assert.Empty(HirVerifier.Verify(g.Compact(), compacted: true));
        }

        [Fact]
        public void WrongArityIsReported()
        {
            var (g, x, t) = WithInput();
            g.AddNode(S("add"), [x], [t], HirAttrPool.None, Info);
            g.AddNode(S("relu"), [x], [t, t], HirAttrPool.None, Info);
            var errors = HirVerifier.Verify(g);
            Assert.Equal(["n1 (add): 1 operands, schema takes 2", "n2 (relu): 2 results, schema gives 1"], errors);
        }

        [Fact]
        public void UseBeforeDefinitionIsReportedUntilCompacted()
        {
            var (g, x, t) = WithInput();
            var a = g.Result(g.AddNode(S("relu"), [x], [t], HirAttrPool.None, Info));
            var user = g.AddNode(S("neg"), [a], [t], HirAttrPool.None, Info);
            g.AddOutput(g.Result(user));
            var b = g.Result(g.AddNode(S("exp"), [x], [t], HirAttrPool.None, Info));
            g.ReplaceAllUses(a, b);

            Assert.Equal(["n2 (neg): operand 0 is %3, defined later by n3"], HirVerifier.Verify(g));
            Assert.Empty(HirVerifier.Verify(g.Compact(), compacted: true));
        }

        [Fact]
        public void TombstonesAreOnlyAllowedBeforeCompaction()
        {
            var (g, x, t) = WithInput();
            g.Delete(g.Def(g.Result(g.AddNode(S("relu"), [x], [t], HirAttrPool.None, Info))));
            Assert.Empty(HirVerifier.Verify(g));
            Assert.Equal(["n1 (relu): tombstone after compaction"], HirVerifier.Verify(g, compacted: true));
            Assert.Empty(HirVerifier.Verify(g.Compact(), compacted: true));
        }
    }
}
