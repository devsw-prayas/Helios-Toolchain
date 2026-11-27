using Helios.Compiler.Diagnostics;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Diagnostics
{
    public class CompilerMessagesTests
    {
        [Theory]
        [InlineData("H-0100-0001", "lexer")]
        [InlineData("H-0200-0006", "parser")]
        [InlineData("H-0300-0009", "resolver")]
        [InlineData("W-0400-0001", "scalar folder")]
        [InlineData("H-0500-0001", "emitter")]
        [InlineData("H-0600-0013", "type checker")]
        [InlineData("H-0700-0002", "hlx verifier")]
        [InlineData("H-0900-0001", "unknown")]
        [InlineData("bad", "unknown")]
        public void StageFromCode(string code, string stage) => Assert.Equal(stage, CompilerMessages.StageOf(code));

        [Fact]
        public void SplitsErrorsAndWarningsWithLineCol()
        {
            var map = new SourceMap();
            var file = map.Add(new SourceText("attention.hds", "model A:\n    init():\n        w_q = param()\n"));
            var bag = new DiagnosticBag();
            bag.Report("W-0300-0001", new SourceLocation(file, new TextSpan(9, 4)));
            bag.Report("H-0300-0009", new SourceLocation(file, new TextSpan(29, 3)));

            var (errors, warnings) = CompilerMessages.From(bag, map);

            var e = Assert.Single(errors);
            Assert.Equal("H-0300-0009", e.Code);
            Assert.Equal("resolver", e.Stage);
            Assert.Equal("attention.hds", e.File);
            Assert.Equal(3, e.Line);
            Assert.Equal(9, e.Column);

            var w = Assert.Single(warnings);
            Assert.Equal((2, 1), (w.Line, w.Column));
            Assert.Equal("unused param declared in init", w.Message);
        }

        [Fact]
        public void NoFileGivesEmptyPathAndZeroLineCol()
        {
            var bag = new DiagnosticBag();
            bag.Report("H-0300-0001", SourceLocation.None);

            var e = Assert.Single(CompilerMessages.From(bag, new SourceMap()).Errors);
            Assert.Equal("", e.File);
            Assert.Equal((0, 0), (e.Line, e.Column));
            Assert.Equal("error H-0300-0001 [resolver]: undefined name", e.ToString());
        }

        [Fact]
        public void FormatIncludesNote()
        {
            var map = new SourceMap();
            var file = map.Add(new SourceText("p.hds", "x"));
            var bag = new DiagnosticBag();
            bag.Report("H-0200-0023", new SourceLocation(file, new TextSpan(0, 1)));

            var e = Assert.Single(CompilerMessages.From(bag, map).Errors);
            Assert.Equal(
                "error H-0200-0023 [parser] p.hds:1:1: mix_prec lower precision must be strictly less than higher precision\n" +
                "  note: precision hierarchy is f16 < bf16 < f32 < f64",
                e.ToString());
        }

        [Fact]
        public void OrderFollowsTheBag()
        {
            var map = new SourceMap();
            var f = map.Add(new SourceText("a.hds", "abcdef"));
            var bag = new DiagnosticBag();
            bag.Report("H-0100-0002", new SourceLocation(f, new TextSpan(5, 1)));
            bag.Report("H-0100-0001", new SourceLocation(f, new TextSpan(1, 1)));

            Assert.Equal(["H-0100-0001", "H-0100-0002"], CompilerMessages.From(bag, map).Errors.Select(e => e.Code));
        }
    }
}
