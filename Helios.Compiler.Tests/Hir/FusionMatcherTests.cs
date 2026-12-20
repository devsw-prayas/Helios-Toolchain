using Helios.Compiler.Hir;
using Helios.Compiler.Tests.Fir;

namespace Helios.Compiler.Tests.Hir
{
    /// <summary>Which patterns are usable, and what the matcher fuses or leaves alone.</summary>
    public class FusionMatcherTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private (HirGraph G, FusionPlan Plan) Fuse(string body, int level, string inputs = "x: tensor[float32, (4, 8)]", string run = "x", string init = "        self.z = 0\n")
        {
            var r = _h.Resolve($"#compiler optimize({level})\nmodel M:\n    init():\n{init}    forward({inputs}):\n{body}" +
                               $"    backward() = optimize_default(4)\nrun M():\n    forward({run})\n");
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics);
            Assert.True(g is not null, r.Messages);
            g = HirPasses.Optimize(g, level);
            var plan = FusionMatcher.Run(g, level);
            CheckSchedule(g, plan);
            return (g, plan);
        }

        private string Fused(string body, int level, string inputs = "x: tensor[float32, (4, 8)]", string run = "x", string init = "        self.z = 0\n") =>
            string.Join(' ', Fuse(body, level, inputs, run, init).Plan.Regions.Select(r => r.Op.Name));

        /// <summary>Running each region at its root defines every value before it is read, and runs every node once.</summary>
        private static void CheckSchedule(HirGraph g, FusionPlan plan)
        {
            var order = new List<NodeId>();
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                var region = plan.RegionOf(n);
                if (region is null) order.Add(n);
                else if (region.Root == n) order.AddRange(region.Nodes);
            }
            Assert.Equal(g.NodeCount, order.Distinct().Count());
            var done = new HashSet<NodeId>();
            foreach (var n in order)
            {
                foreach (var v in g.Operands(n)) Assert.Contains(g.Def(v), done);
                done.Add(n);
            }
        }

        private const string Qkv = "q: tensor[float32, (2, 6, 8)], k: tensor[float32, (2, 5, 8)], v: tensor[float32, (2, 5, 3)]";

        [Fact]
        public void UsablePatterns() =>
            Snapshot.Match(string.Concat(FusionPattern.All.Select(p => $"O{p.MinLevel} {p}\n")));

        [Fact]
        public void TransformerExample()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            var g = HirPasses.Optimize(HirLowering.Lower(r.Program, r.Project.Diagnostics)!, 4);
            var plan = FusionMatcher.Run(g, 4);
            CheckSchedule(g, plan);
            Snapshot.Match(HirPrinter.Print(g, plan));
        }

        [Theory]
        [InlineData(1, "")]
        [InlineData(2, "hfx1.add_gelu")]
        [InlineData(3, "hfx2.matmul_add_gelu")]
        public void TheLevelDecidesTheTier(int level, string expected) =>
            Assert.Equal(expected, Fused("        return gelu(x @ self.w + self.b)\n", level,
                init: "        self.w: tensor[float32, (8, 8)] = param()\n        self.b: tensor[float32, (8)] = param()\n"));

        [Fact]
        public void APragmaRegionRaisesTheTierForItsNodes() =>
            Assert.Equal("hfx1.add_relu", Fused("        #pragma optimize(2)\n        y = relu(x + exp(x))\n        #pragma end\n        return relu(y + exp(y))\n", 1));

        [Fact]
        public void CommutativeOperandsMatchEitherWay()
        {
            Assert.Equal("hfx2.matmul_add", Fused("        return self.b + x @ self.w\n", 3,
                init: "        self.w: tensor[float32, (8, 8)] = param()\n        self.b: tensor[float32, (8)] = param()\n"));
            Assert.Equal("", Fused("        return exp(x) - x\n", 4));
        }

        [Fact]
        public void AnInteriorValueUsedElsewhereBlocksFusion()
        {
            Assert.Equal("", Fused("        y = x - sin(x)\n        return tuple(relu(y), y)\n", 2));
            Assert.Equal("", Fused("        y = x - sin(x)\n        return tuple(relu(y), sin(y))\n", 2));
        }

        [Fact]
        public void SquaringNeedsTheSameOperandTwice()
        {
            Assert.Equal("hfx2.rms", Fused("        return sqrt(reduce_mean(x * x, axes=1))\n", 3));
            Assert.Equal("", Fused("        return sqrt(reduce_mean(x * sin(x), axes=1))\n", 3));
        }

        // ── Attention ──────────────────────────────────────────────

        [Theory]
        [InlineData("q @ transpose(k)")]
        [InlineData("q @ transpose(k, dim0=1, dim1=2)")]
        [InlineData("matmul(q, k, transpose_b=1)")]
        public void AttentionTakesKUntransposed(string scores)
        {
            var (g, plan) = Fuse($"        return softmax({scores} * 0.35) @ v\n", 4, Qkv, "q, k, v");
            var region = Assert.Single(plan.Regions);
            Assert.Equal("hfx3.scaled_dot_product_attn", region.Op.Name);
            Assert.Equal("matmul", g.Op(region.Root).Name);
        }

        [Theory]
        [InlineData("softmax(q @ transpose(k) * 0.35, axis=1) @ v")] // normalizes over queries
        [InlineData("softmax(q @ transpose(k) * s) @ v")]           // the scale is not a constant
        [InlineData("softmax(q @ transpose(k)) @ v")]               // no scale
        public void AttentionLookalikesAreNotAttention(string expr) =>
            Assert.DoesNotContain("attn", Fused($"        return {expr}\n", 4, Qkv + ", s: tensor[float32, (1)]", "q, k, v, s"));

        [Fact]
        public void ATransposedMatmulIsNotFusedWhenTheOpCannotSaySo() =>
            Assert.Equal("", Fused("        return matmul(x, x, transpose_b=1) + self.b\n", 3,
                init: "        self.b: tensor[float32, (4)] = param()\n"));

        [Fact]
        public void AResultTheFusedOpCannotGiveIsNotFused() =>
            // the bias broadcasts the product to a larger shape
            Assert.Equal("", Fused("        return x @ self.w + self.b\n", 3,
                init: "        self.w: tensor[float32, (8, 8)] = param()\n        self.b: tensor[float32, (2, 4, 8)] = param()\n"));
    }
}
