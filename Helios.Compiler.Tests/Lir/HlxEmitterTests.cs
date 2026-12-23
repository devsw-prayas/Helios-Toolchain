using Helios.Compiler.Fir;
using Helios.Compiler.Hir;
using Helios.Compiler.Hlx;
using Helios.Compiler.Lir;
using Helios.Compiler.Registry;
using Helios.Compiler.Tests.Fir;

namespace Helios.Compiler.Tests.Lir
{
    public class HlxEmitterTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private static string Listing(HirGraph g, int level, bool fuse = true)
        {
            g = HirPasses.Optimize(g, level);
            var image = HlxEmitter.Emit(g, fuse ? FusionMatcher.Run(g, level) : null).ToArray();
            Assert.Empty(HlxVerifier.Verify(image));
            return HlxDisassembler.Disassemble(image);
        }

        private string Compile(string body, int level = 2)
        {
            var r = _h.Resolve($"#compiler optimize({level})\nmodel M:\n    init():\n        self.w: tensor[float32, (8, 8)] = param(init=ones)\n" +
                               $"    forward(x: tensor[float32, (4, 8)]):\n{body}    backward() = default\nrun M():\n    forward(x)\n");
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics);
            Assert.True(g is not null, r.Messages);
            return Listing(g, level);
        }

        [Fact]
        public void TransformerExample()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            Snapshot.Match(Listing(HirLowering.Lower(r.Program, r.Project.Diagnostics)!, 4));
        }

        [Fact]
        public void RemovingTheMarkersGivesTheUnfusedOps()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            var g = HirLowering.Lower(r.Program, r.Project.Diagnostics)!;
            static IEnumerable<string> Ops(string s) => s[s.IndexOf("\ncode ", StringComparison.Ordinal)..].Split('\n').Skip(2)
                .Where(l => !l.Contains("fuse_")).Order(StringComparer.Ordinal);
            var fused = Listing(g, 4);
            Assert.Contains("fuse_begin", fused);
            Assert.Equal(Ops(Listing(g, 4, fuse: false)), Ops(fused));
        }

        [Fact]
        public void OutputsComeLastInReturnOrder()
        {
            var text = Compile("        a = sin(x)\n        b = cos(x @ self.w)\n        return tuple(b, a)\n");
            Assert.Contains("output float32[4,8]\n  %4 output float32[4,8]\n", text);
            Assert.Contains("%3:float32[4,8] = cos", text);
            Assert.Contains("%4:float32[4,8] = sin", text);
        }

        [Fact]
        public void ReturnedInputsAndRepeatsAreCopied()
        {
            var text = Compile("        a = sin(x)\n        return tuple(a, x, a)\n");
            Assert.Contains("%1:float32[4,8] = sin %0\n", text);
            Assert.Contains("%2:float32[4,8] = identity %0\n", text);
            Assert.Contains("%3:float32[4,8] = identity %1\n", text);
        }

        [Fact]
        public void NamesAndParamInitAreKept()
        {
            var text = Compile("        return x @ self.w\n");
            Assert.Contains("input float32[4,8] \"x\"", text);
            Assert.Contains("param float32[8,8] \"w\"", text);
            Assert.Contains("= param {init=1}", text);
        }

        // ── Debug source map ───────────────────────────────────────

        [Fact]
        public void EveryInstructionHasAnOrigin()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            var g = HirPasses.Optimize(HirLowering.Lower(r.Program, r.Project.Diagnostics)!, 4);
            var origins = new List<NodeId>();
            var b = HlxEmitter.Emit(g, FusionMatcher.Run(g, 4), origins);
            Assert.Equal(b.InstructionCount, origins.Count);
            Assert.Contains(NodeId.None, origins);
            Assert.All(origins.Where(n => !n.IsNone), n => Assert.False(g.IsDead(n)));
            Assert.Equal(origins.Count(n => !n.IsNone), origins.Where(n => !n.IsNone).Distinct().Count());
        }

        [Fact]
        public void SourceMapOfTheTransformer()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            var g = HirPasses.Optimize(HirLowering.Lower(r.Program, r.Project.Diagnostics)!, 4);
            var origins = new List<NodeId>();
            HlxEmitter.Emit(g, FusionMatcher.Run(g, 4), origins);
            var map = DebugSourceMap.Write(g, origins, r.Project.Sources, r.Project.RootDirectory);
            Assert.StartsWith(DebugSourceMap.Header + "\nfile 0 ", map);
            Snapshot.Match(map);
        }

        // ── Constants ──────────────────────────────────────────────

        private static string Hex(ScalarValue v, Dtype d)
        {
            Span<byte> b = stackalloc byte[8];
            int n = ConstEncoder.Write(v, d, b);
            b[..n].Reverse();
            return Convert.ToHexString(b[..n]);
        }

        [Theory]
        [InlineData(0.1, Dtype.Float32, "3DCCCCCD")]
        [InlineData(0.1, Dtype.Float16, "2E66")]
        [InlineData(1.0, Dtype.BFloat16, "3F80")]
        [InlineData(-2.5, Dtype.BFloat16, "C020")]
        [InlineData(1.00390625, Dtype.BFloat16, "3F80")] // a tie: 1 + 2^-8 goes to even
        [InlineData(1.01171875, Dtype.BFloat16, "3F82")] // a tie: 1 + 3 * 2^-8 goes to even
        [InlineData(1.99999, Dtype.BFloat16, "4000")]    // the carry reaches the exponent
        [InlineData(9.183549615799121e-41, Dtype.BFloat16, "0001")] // the smallest subnormal
        [InlineData(-0.0, Dtype.BFloat16, "8000")]
        [InlineData(double.NaN, Dtype.BFloat16, "7FC0")]
        [InlineData(448.0, Dtype.Float8E4M3, "7E")]
        [InlineData(1.0, Dtype.Float8E4M3, "38")]
        [InlineData(57344.0, Dtype.Float8E5M2, "7B")]
        [InlineData(1.0, Dtype.Float8E5M2, "3C")]
        public void FloatsEncode(double v, Dtype d, string hex) => Assert.Equal(hex, Hex(ScalarValue.OfFloat(v), d));

        [Fact]
        public void BFloat16MatchesRoundedFloat32()
        {
            // every bfloat16 is the top half of a float32
            for (int bits = 0; bits < 0x7F80; bits++)
                Assert.Equal(bits.ToString("X4"), Hex(ScalarValue.OfFloat(BitConverter.Int32BitsToSingle(bits << 16)), Dtype.BFloat16));
        }

        [Fact]
        public void IntsEncode()
        {
            Assert.Equal("FE", Hex(ScalarValue.OfInt(-2), Dtype.Int8));
            Assert.Equal("01", Hex(ScalarValue.OfInt(1), Dtype.Bool));
            Assert.Equal("FFFFFFFFFFFFFFFE", Hex(ScalarValue.OfInt(-2), Dtype.Int64));
            Assert.Equal("3F800000", Hex(ScalarValue.OfInt(1), Dtype.Float32));
        }
    }
}
