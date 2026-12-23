using Helios.Cli;
using Helios.Compiler.Hlx;
using Helios.Compiler.Tests.Project;

namespace Helios.Compiler.Tests.Cli
{
    public sealed class CliDriverTests : IDisposable
    {
        private readonly string _dir = Directory.CreateTempSubdirectory("helios-c-").FullName;

        public void Dispose() => Directory.Delete(_dir, recursive: true);

        private string WriteHds(string source, string name = "m.hds")
        {
            var path = Path.Combine(_dir, name);
            File.WriteAllText(path, source);
            return path;
        }

        private static (int Exit, string Out, string Err) Run(params string[] args)
        {
            var o = new StringWriter();
            var e = new StringWriter();
            var code = Driver.Run(args, o, e);
            return (code, o.ToString(), e.ToString());
        }

        private const string Valid =
            "model M:\n    init():\n        self.w = param()\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n";

        [Fact]
        public void HelpAndUsage()
        {
            Assert.Equal((0, Driver.Usage, ""), Run("--help"));
            Assert.Equal(Driver.ExitUsage, Run().Exit);
            var r = Run("--bogus", "x.hds");
            Assert.Equal(Driver.ExitUsage, r.Exit);
            Assert.StartsWith("helios-c: unknown option '--bogus'", r.Err);
            Assert.Equal(Driver.ExitUsage, Run("a.hds", "b.hds").Exit);
        }

        [Fact]
        public void MissingInputIsAUsageError()
        {
            var r = Run(Path.Combine(_dir, "nope.hds"));
            Assert.Equal(Driver.ExitUsage, r.Exit);
            Assert.StartsWith("helios-c: cannot read", r.Err);
            Assert.Equal(Driver.ExitUsage, Run(Path.Combine(_dir, "nope.hdxproj")).Exit);
        }

        [Fact]
        public void CheckOnlyPrintsNothingForAValidFile() =>
            Assert.Equal((0, "", ""), Run(WriteHds(Valid)));

        [Fact]
        public void DumpTokens()
        {
            // A bare statement is a parse error at top level; the tokens are dumped regardless.
            var r = Run("--dump-tokens", WriteHds("y = a @ b\n"));
            Assert.Equal(Driver.ExitErrors, r.Exit);
            Assert.Equal(
                "1:1 Name 0+1 \"y\"\n" +
                "1:3 Equals 2+1 \"=\"\n" +
                "1:5 Name 4+1 \"a\"\n" +
                "1:7 Matmul 6+1 \"@\"\n" +
                "1:9 Name 8+1 \"b\"\n" +
                "1:10 NewLine 9+1 \"\\n\"\n" +
                "2:1 EoF 10+0\n",
                r.Out);
        }

        [Fact]
        public void DumpAstAndFormat()
        {
            var path = WriteHds(Valid);
            var ast = Run("--dump-ast", path);
            Assert.Equal(0, ast.Exit);
            Assert.StartsWith("(unit", ast.Out);
            Assert.Contains("(return x)", ast.Out);
            Assert.EndsWith("\n", ast.Out);

            Assert.Equal((0, Valid, ""), Run("--format", path));
        }

        [Fact]
        public void BothDumpsComeTokensFirst()
        {
            var r = Run("--dump-ast", "--dump-tokens", WriteHds(Valid));
            Assert.True(r.Out.IndexOf("1:1 Model ", StringComparison.Ordinal) < r.Out.IndexOf("(unit", StringComparison.Ordinal));
        }

        [Fact]
        public void ErrorsAreRenderedToStderrWithExitOne()
        {
            var r = Run("--dump-ast", WriteHds("model M:\n    init():\n        self.w = param()\n    forward(x: tensor[float32, (4, 8)]):\n        y = = x\n        return y\n    backward() = default\n"));
            Assert.Equal(Driver.ExitErrors, r.Exit);
            Assert.Contains("(assign y <error>)", r.Out);
            Assert.Contains("error[H-0200-0010]: expected expression, got '='\n", r.Err);
            Assert.Contains("5 |         y = = x\n  |             ^\n", r.Err);
            Assert.EndsWith("\n1 error, 0 warnings\n", r.Err);
        }

        [Fact]
        public void ProjectDumpsEveryFileInCompileOrder()
        {
            var r = Run("--dump-ast", ProjectLoaderTests.Fixture("transformer"));
            Assert.Equal((0, ""), (r.Exit, r.Err));
            var headers = r.Out.Split('\n').Where(l => l.StartsWith("== ", StringComparison.Ordinal)).ToArray();
            Assert.Equal(4, headers.Length);
            Assert.EndsWith("transformer.hds ==", headers[^1]);
        }

        [Fact]
        public void DumpFirResolvesTheFileWithItsIncludes()
        {
            WriteHds("model L:\n    init():\n        self.k = 2\n    forward(y: tensor[float32, (4, 8)]):\n        return relu(y)\n    backward() = default\n", "lib.hds");
            var main = WriteHds("#compiler optimize(1)\ninclude \"lib.hds\"\nmodel M:\n    init():\n        self.l = L()\n" +
                                "    forward(x: tensor[float32, (4, 8)]):\n        return self.l.forward(x)\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-fir", main);
            Assert.Equal((0, ""), (r.Exit, r.Err));
            Assert.StartsWith("(options optimize=1)\n(model L (init)\n", r.Out);
            Assert.Contains("(return (self.l.forward x)))", r.Out);
        }

        [Fact]
        public void DumpFirReportsResolverErrors()
        {
            var r = Run("--dump-fir", WriteHds(Valid));
            Assert.Equal(Driver.ExitErrors, r.Exit);
            Assert.Contains("H-0300-0047", r.Err); // param without annotation
            Assert.Contains("H-0300-0043", r.Err); // no run
        }

        [Fact]
        public void DumpHirInlinesSubmodels()
        {
            WriteHds("model L:\n    init():\n        self.w: tensor[float32, (8, 8)] = param()\n    forward(y: tensor[float32, (4, 8)]):\n" +
                     "        return relu(y @ self.w)\n    backward() = default\n", "lib.hds");
            var main = WriteHds("#compiler optimize(1)\ninclude \"lib.hds\"\nmodel M:\n    init():\n        self.l = L()\n" +
                                "    forward(x: tensor[float32, (4, 8)]):\n        return self.l.forward(x)\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-hir", main);
            Assert.Equal((0, ""), (r.Exit, r.Err));
            Assert.Equal(
                "(hir\n" +
                "  %0 = input \"x\" : float32[4, 8]\n" +
                "  %1 = param \"l.w\" : float32[8, 8]  ; l\n" +
                "  %2 = matmul %0, %1 : float32[4, 8]  ; l\n" +
                "  %3 = relu %2 : float32[4, 8]  ; l\n" +
                "  return %3)\n", r.Out);
        }

        [Fact]
        public void DumpHirAndFirTogether()
        {
            var main = WriteHds("#compiler optimize(1)\nmodel M:\n    init():\n        self.k = 1\n" +
                                "    forward(x: tensor[float32, (4)]):\n        return -x\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-fir", "--dump-hir", main);
            Assert.Equal(0, r.Exit);
            Assert.StartsWith("(options optimize=1)\n", r.Out);
            Assert.EndsWith("  %1 = neg %0 : float32[4]\n  return %1)\n", r.Out);
        }

        [Fact]
        public void DumpHirOptPrintsTheOptimizedGraph()
        {
            var main = WriteHds("#compiler optimize(1)\nmodel M:\n    init():\n        self.k = 1\n" +
                                "    forward(x: tensor[float32, (4)]):\n        dead = relu(x)\n        return exp(x) + exp(x)\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-hir-opt", main);
            Assert.Equal(0, r.Exit);
            Assert.Equal(
                "(hir\n" +
                "  %0 = input \"x\" : float32[4]\n" +
                "  %1 = exp %0 : float32[4]\n" +
                "  %2 = add %1, %1 : float32[4]\n" +
                "  return %2)\n", r.Out);
        }

        [Fact]
        public void DumpFusedMarksRegions()
        {
            var main = WriteHds("#compiler optimize(2)\nmodel M:\n    init():\n        self.k = 1\n" +
                                "    forward(x: tensor[float32, (4)]):\n        return relu(x + exp(x))\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-fused", main);
            Assert.Equal(0, r.Exit);
            Assert.Equal(
                "(hir\n" +
                "  %0 = input \"x\" : float32[4]\n" +
                "  %1 = exp %0 : float32[4]\n" +
                "  fuse hfx1.add_relu {\n" +
                "    %2 = add %0, %1 : float32[4]\n" +
                "    %3 = relu %2 : float32[4]\n" +
                "  }\n" +
                "  return %3)\n", r.Out);
        }

        private const string Small = "#compiler optimize(2)\nmodel M:\n    init():\n        self.k = 1\n" +
            "    forward(x: tensor[float32, (4)]):\n        return relu(x + exp(x))\n    backward() = default\nrun M():\n    forward(x)\n";

        [Fact]
        public void CompilesToAVerifiedImage()
        {
            var hlx = Path.Combine(_dir, "m.hlx");
            Assert.Equal((0, "", ""), Run("-o", hlx, WriteHds(Small)));
            Assert.True(HlxVerifier.IsValid(File.ReadAllBytes(hlx)));
        }

        [Fact]
        public void DebugMapIsWrittenOnRequest()
        {
            var hlx = Path.Combine(_dir, "m.hlx");
            var src = WriteHds(Small);
            Assert.Equal((0, "", ""), Run("-o", hlx, src));
            Assert.False(File.Exists(hlx + ".map"));

            Assert.Equal((0, "", ""), Run("-g", "-o", hlx, src));
            var lines = File.ReadAllText(hlx + ".map").Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.Equal(["helios-srcmap 1", "file 0 m.hds"], lines[..2]);
            Assert.Contains("0 0 5 13", lines); // the input x, from the forward() signature
            File.Delete(hlx + ".map");

            Assert.Equal((0, "", ""), Run("-o", hlx, WriteHds(Small.Replace("optimize(2)\n", "optimize(2)\n#compiler debug\n"))));
            Assert.True(File.Exists(hlx + ".map"));
        }

        [Fact]
        public void CompilesTheBackwardPass()
        {
            var hlx = Path.Combine(_dir, "m.hlx");
            var src = WriteHds("#compiler optimize(2)\nmodel M:\n    init():\n        self.w: tensor[float32, (4, 4)] = param()\n" +
                               "    forward(x: tensor[float32, (2, 4)]):\n        return reduce_mean(relu(x @ self.w))\n" +
                               "    backward() = default\nrun M():\n    forward(x)\n    backward() = default\n");
            Assert.Equal((0, "", ""), Run("-o", hlx, src));
            var listing = HlxDisassembler.Disassemble(File.ReadAllBytes(hlx));
            Assert.Contains("output float32[4,4] \"w.grad\"", listing);

            var r = Run("--dump-hir-opt", src);
            Assert.Equal(0, r.Exit);
            Assert.Contains("\"w.grad\")", r.Out);
            Assert.Contains(" bwd", r.Out);
        }

        [Fact]
        public void NoImageIsWrittenOnFailure()
        {
            var hlx = Path.Combine(_dir, "m.hlx");
            var r = Run("-o", hlx, WriteHds(Small + "    backward() = default\n"));
            Assert.Equal(Driver.ExitErrors, r.Exit);
            Assert.Contains("H-0600-0027", r.Err); // backward() needs a rank-0 loss

            Assert.Equal(Driver.ExitErrors, Run("-o", hlx, WriteHds(Small.Replace("exp(x)", "nope"))).Exit);
            Assert.False(File.Exists(hlx));
            Assert.Equal(Driver.ExitUsage, Run(WriteHds(Small), "-o").Exit);
        }

        [Fact]
        public void DumpHirPrintsNothingWhenTypingFails()
        {
            var main = WriteHds("#compiler optimize(1)\nmodel M:\n    init():\n        self.k = 1\n" +
                                "    forward(x: tensor[float32, (4, 8)]):\n        return x @ x\n    backward() = default\nrun M():\n    forward(x)\n");
            var r = Run("--dump-hir", main);
            Assert.Equal((Driver.ExitErrors, ""), (r.Exit, r.Out));
            Assert.Contains("H-0600-", r.Err);
        }
    }
}
