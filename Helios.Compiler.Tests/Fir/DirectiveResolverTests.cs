namespace Helios.Compiler.Tests.Fir
{
    /// <summary><c>#compiler</c> settings, their placement rules, and <c>#pragma optimize</c> regions.</summary>
    public class DirectiveResolverTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private const string Body =
            "model M:\n    init():\n        self.z = 0\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n" +
            "run M():\n    forward(x)\n    backward() = default\n";

        private FirHelper.Result Top(string directives) => _h.Resolve(directives + Body);

        [Fact]
        public void SupportedSettingsAreRead()
        {
            var r = Top("#compiler optimize(3)\n#compiler target(gpu)\n#compiler seed(7, hash)\n#compiler verify\n#compiler debug(on)\n#compiler profile(off)\n#compiler memory(static)\n");
            Assert.Equal("", r.Messages);
            Assert.StartsWith("(options optimize=3 target=gpu seed=7:hash verify debug memory=static)\n", r.Printed);
        }

        [Theory]
        [InlineData("", "H-0200-0018")]
        [InlineData("#compiler seed(1)\n#compiler optimize(2)\n", "H-0200-0019")]
        [InlineData("#compiler optimize(2)\n#compiler optimize(3)\n", "H-0200-0020")]
        [InlineData("#compiler optimize(5)\n", "H-0200-0025")]
        [InlineData("#compiler optimize\n", "H-0200-0025")]
        [InlineData("#compiler optimize(2)\n#compiler fastmath\n", "H-0200-0040")]
        [InlineData("#compiler optimize(2)\n#compiler seed(x)\n", "H-0200-0041")]
        [InlineData("#compiler optimize(2)\n#compiler seed(1, often)\n", "H-0200-0041")]
        [InlineData("#compiler optimize(2)\n#compiler debug(maybe)\n", "H-0200-0041")]
        [InlineData("#compiler optimize(2)\n#compiler memory(huge)\n", "H-0200-0041")]
        [InlineData("#pragma optimize(2)\n", "H-0200-0043 H-0200-0018")]
        public void PlacementAndShape(string directives, string codes) => Assert.Equal(codes, Top(directives).Codes);

        [Fact]
        public void DirectiveAfterAModel()
        {
            var r = _h.Resolve("#compiler optimize(1)\n" + Body.Replace("run M()", "#compiler seed(1)\nrun M()"));
            Assert.Equal("H-0200-0021", r.Codes);
        }

        [Theory]
        [InlineData("#compiler mix_prec(f16, f32)", "H-0300-0059")]
        [InlineData("#compiler mix_prec(f32, f16)", "H-0200-0023")]
        [InlineData("#compiler mix_prec(f32)", "H-0200-0022")]
        [InlineData("#compiler quantize(int8)", "H-0300-0059")]
        [InlineData("#compiler quantize(int4)", "H-0300-0059")]
        [InlineData("#compiler quantize(int2)", "H-0200-0024")]
        [InlineData("#compiler grad_clip(norm, 1.0)", "H-0300-0059")]
        [InlineData("#compiler enforce(reuse)", "H-0300-0059")]
        [InlineData("#compiler memory(dynamic)", "H-0300-0059")]
        public void NumericsAndMemoryDirectivesAreRejected(string line, string code)
        {
            var r = Top("#compiler optimize(2)\n" + line + "\n");
            Assert.Equal(code, r.Codes);
        }

        [Fact]
        public void MixPrecAndQuantizeTogether()
        {
            var r = Top("#compiler optimize(2)\n#compiler mix_prec(bf16, f32)\n#compiler quantize(int8)\n");
            Assert.Equal("H-0300-0059 H-0300-0059 H-0200-0026", r.Codes);
        }

        [Theory]
        [InlineData("#compiler target(tpu)", "W-0200-0001")]
        [InlineData("#compiler target", "W-0200-0001")]
        [InlineData("#compiler profile", "W-0300-0006")]
        [InlineData("#compiler seed(1, replicate)", "W-0300-0004")]
        public void Warnings(string line, string code)
        {
            var r = Top("#compiler optimize(2)\n" + line + "\n");
            Assert.Equal(code, r.Codes);
            Assert.False(r.Project.Diagnostics.HasErrors);
        }

        [Fact]
        public void CompilerDirectivesBelongInTheEntryFile()
        {
            var lib = "#compiler optimize(1)\nmodel L:\n    init():\n        self.z = 0\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n";
            var r = _h.Resolve(("main.hds", "#compiler optimize(2)\ninclude \"lib.hds\"\n" + Body), ("lib.hds", lib));
            Assert.Equal("H-0200-0043 lib.hds:1:1 #compiler directives belong in the file with the run statement\n", r.Messages);
        }

        // ── #pragma optimize regions ───────────────────────────────

        private FirHelper.Result Forward(string body, string backward = "backward() = optimize_default(3)") =>
            _h.Resolve("#compiler optimize(2)\nmodel M:\n    init():\n        self.z = 0\n    forward(x: tensor[float32, (4, 8)]):\n" + body +
                       $"    {backward}\nrun M():\n    forward(x)\n");

        [Fact]
        public void RegionTagsTheStatementsInside()
        {
            var r = Forward("        a = relu(x)\n        #pragma optimize(4)\n        b = relu(a)\n        c = relu(b)\n        #pragma end\n        return c\n");
            Assert.Equal("", r.Messages);
            Assert.Contains("(= a#0 (op relu x))\n    [O4] (= b#1 (op relu a#0))\n    [O4] (= c#2 (op relu b#1))\n    (return c#2))", r.Printed);
        }

        [Theory]
        [InlineData("        #pragma optimize(1)\n        return x\n        #pragma end\n", "H-0300-0018")]
        [InlineData("        #pragma optimize(9)\n        return x\n        #pragma end\n", "H-0200-0025")]
        [InlineData("        #pragma optimize(3)\n        #pragma optimize(3)\n        return x\n        #pragma end\n", "H-0200-0042")]
        [InlineData("        #pragma end\n        return x\n", "H-0200-0042")]
        [InlineData("        #pragma optimize(3)\n        return x\n", "H-0200-0042")]
        [InlineData("        #pragma end(1)\n        return x\n", "H-0200-0041 H-0200-0042")]
        [InlineData("        #pragma loop_depth(4)\n        return x\n", "H-0200-0032")]
        [InlineData("        #pragma grow(x, 1:0)\n        return x\n", "H-0200-0032")]
        [InlineData("        #pragma unroll\n        return x\n", "H-0200-0040")]
        [InlineData("        #compiler seed(1)\n        return x\n", "H-0200-0043")]
        public void RegionErrors(string body, string codes) => Assert.Equal(codes, Forward(body).Codes);

        [Theory]
        [InlineData("backward() = optimize_default(1)", "H-0300-0019")]
        [InlineData("backward() = optimize_default(7)", "H-0200-0025")]
        public void OptimizeDefaultLevel(string backward, string code) =>
            Assert.Equal(code, Forward("        return x\n", backward).Codes);

        [Fact]
        public void RegionWithDefaultBackwardWarns()
        {
            var r = Forward("        #pragma optimize(3)\n        y = relu(x)\n        #pragma end\n        return y\n", "backward() = default");
            Assert.Equal("W-0300-0003", r.Codes);
        }

        [Fact]
        public void DirectiveInInit()
        {
            var r = _h.Resolve("#compiler optimize(2)\nmodel M:\n    init():\n        #pragma optimize(3)\n        self.z = 0\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\nrun M():\n    forward(x)\n");
            Assert.Equal("H-0200-0043", r.Codes);
        }
    }
}
