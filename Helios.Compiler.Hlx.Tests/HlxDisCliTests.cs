using Helios.HlxDis;
using static Helios.Compiler.Hlx.Tests.Programs;

namespace Helios.Compiler.Hlx.Tests
{
    public sealed class HlxDisCliTests : IDisposable
    {
        private readonly string _dir = Directory.CreateTempSubdirectory("hlx-dis-").FullName;

        public void Dispose() => Directory.Delete(_dir, recursive: true);

        private string PathOf(string name) => Path.Combine(_dir, name);

        private static (int Exit, string Out, string Err) Run(params string[] args)
        {
            var o = new StringWriter();
            var e = new StringWriter();
            var code = HlxDisDriver.Run(args, o, e);
            return (code, o.ToString(), e.ToString());
        }

        [Fact]
        public void DisassembleToStdoutAndFile()
        {
            var img = Base().ToArray();
            File.WriteAllBytes(PathOf("a.hlx"), img);
            var expected = HlxDisassembler.Disassemble(img);

            Assert.Equal((0, expected, ""), Run(PathOf("a.hlx")));
            Assert.Equal((0, "", ""), Run("-o", PathOf("a.txt"), PathOf("a.hlx")));
            Assert.Equal(expected, File.ReadAllText(PathOf("a.txt")));
        }

        [Fact]
        public void AssembleRoundTripsThroughFiles()
        {
            var img = AdamStep().ToArray();
            File.WriteAllText(PathOf("adam.txt"), HlxDisassembler.Disassemble(img));
            Assert.Equal((0, "", ""), Run("--asm", "-o", PathOf("adam.hlx"), PathOf("adam.txt")));
            Assert.Equal(img, File.ReadAllBytes(PathOf("adam.hlx")));
        }

        [Fact]
        public void VerifyReportsOkOrDiagnostics()
        {
            var img = Base().ToArray();
            File.WriteAllBytes(PathOf("ok.hlx"), img);
            Assert.Equal((0, PathOf("ok.hlx") + ": ok\n", ""), Run("--verify", PathOf("ok.hlx")));

            img[4] = 9; // major version
            File.WriteAllBytes(PathOf("bad.hlx"), img);
            var r = Run("--verify", PathOf("bad.hlx"));
            Assert.Equal(HlxDisDriver.ExitInvalid, r.Exit);
            Assert.Contains("H-0700-0003", r.Out);

            var d = Run(PathOf("bad.hlx"));
            Assert.Equal((HlxDisDriver.ExitInvalid, ""), (d.Exit, d.Out));
            Assert.StartsWith("; helios-dlx hlx: invalid image\n", d.Err);
        }

        [Fact]
        public void AssemblerErrorsNameFileAndLine()
        {
            File.WriteAllText(PathOf("bad.txt"), "tensors 1\n  %0 input float32[1]\ncode 1\n  %0:float32[1] = nosuch\n");
            var r = Run("--asm", "-o", PathOf("out.hlx"), PathOf("bad.txt"));
            Assert.Equal(HlxDisDriver.ExitInvalid, r.Exit);
            Assert.Equal(PathOf("bad.txt") + ":line 4: unknown op 'nosuch'\n", r.Err);
            Assert.False(File.Exists(PathOf("out.hlx")));
        }

        [Fact]
        public void UsageErrors()
        {
            Assert.Equal((0, HlxDisDriver.Usage, ""), Run("--help"));
            Assert.Equal(HlxDisDriver.ExitUsage, Run().Exit);
            Assert.Equal(HlxDisDriver.ExitUsage, Run("--nope", "x").Exit);
            Assert.Equal(HlxDisDriver.ExitUsage, Run("--asm", "x.txt").Exit);
            Assert.Equal(HlxDisDriver.ExitUsage, Run("-o").Exit);
            Assert.Equal(HlxDisDriver.ExitUsage, Run("a.hlx", "b.hlx").Exit);
            var missing = Run(PathOf("missing.hlx"));
            Assert.Equal(HlxDisDriver.ExitUsage, missing.Exit);
            Assert.StartsWith("hlx-dis: ", missing.Err);
        }
    }
}
