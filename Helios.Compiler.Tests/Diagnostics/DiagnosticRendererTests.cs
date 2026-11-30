using Helios.Compiler.Diagnostics;
using Helios.Compiler.Text;
using Helios.Compiler.Tests.Parser;

namespace Helios.Compiler.Tests.Diagnostics
{
    public class DiagnosticRendererTests
    {
        private static readonly SourceFileId File = new(0);

        private static string RenderOne(string source, int start, int length, string code = "H-0200-0016", string? message = null)
        {
            var text = new SourceText("t.hds", source);
            var bag = new DiagnosticBag();
            bag.Report(code, new SourceLocation(File, new TextSpan(start, length)), message);
            return DiagnosticRenderer.RenderAll(bag, text, File);
        }

        [Fact]
        public void UnderlinesTheSpan()
        {
            Assert.Equal(
                "error[H-0200-0016]: unexpected token in block\n" +
                " --> t.hds:2:5\n" +
                "  |\n" +
                "2 |     oops = 1\n" +
                "  |     ^^^^\n",
                RenderOne("a = 1\n    oops = 1\n", 10, 4));
        }

        [Fact]
        public void EmptySpanGetsOneCaret() =>
            Assert.EndsWith("1 | abc\n  |  ^\n", RenderOne("abc\n", 1, 0));

        [Fact]
        public void SpanPastTheLineIsClippedToIt() =>
            Assert.EndsWith("1 | ab\n  |  ^\n", RenderOne("ab\ncd\n", 1, 4));

        [Fact]
        public void CaretAtLineBreakSitsPastTheLastCharacter()
        {
            Assert.EndsWith("1 | ab\n  |   ^\n", RenderOne("ab\ncd", 2, 1));
            Assert.EndsWith("1 | ab\n  |   ^\n", RenderOne("ab\r\ncd", 3, 1)); // between \r and \n
        }

        [Fact]
        public void EndOfFileOnAnEmptyLastLine() =>
            Assert.EndsWith("2 | \n  | ^\n", RenderOne("ab\n", 3, 0));

        [Fact]
        public void TabsExpandInLineAndUnderline() =>
            Assert.EndsWith("1 |     \tx\n".Replace("\t", "    ") + "  |         ^\n", RenderOne("\t\tx\n", 2, 1));

        [Fact]
        public void GutterWidensForLongLineNumbers()
        {
            var src = string.Concat(Enumerable.Repeat("a\n", 11)) + "bad\n";
            Assert.Equal(
                "error[H-0200-0016]: unexpected token in block\n" +
                "  --> t.hds:12:1\n" +
                "   |\n" +
                "12 | bad\n" +
                "   | ^^^\n",
                RenderOne(src, 22, 3));
        }

        [Fact]
        public void NoteAndWarning()
        {
            Assert.EndsWith("  = note: indent with spaces only; the tab was counted as 4 spaces\n", RenderOne("\tx\n", 0, 1, "H-0100-0008"));
            Assert.StartsWith("warning[W-0300-0001]: unused param declared in init\n", RenderOne("x\n", 0, 1, "W-0300-0001"));
        }

        [Fact]
        public void DiagnosticWithoutAFileHasNoSourceLines()
        {
            var bag = new DiagnosticBag();
            bag.Report("H-0100-0008", SourceLocation.None);
            Assert.Equal(
                "error[H-0100-0008]: " + Helios.Compiler.Registry.DiagnosticRegistry.Diagnostics["H-0100-0008"] + "\n" +
                " = note: indent with spaces only; the tab was counted as 4 spaces\n",
                DiagnosticRenderer.RenderAll(bag, new SourceMap()));
        }

        [Fact]
        public void RenderAllUsesTheSourceMapAndSeparatesWithBlankLines()
        {
            var map = new SourceMap();
            var a = map.Add(new SourceText("a.hds", "x\n"));
            var b = map.Add(new SourceText("b.hds", "y\n"));
            var bag = new DiagnosticBag();
            bag.Report("H-0200-0016", new SourceLocation(b, new TextSpan(0, 1)));
            bag.Report("H-0200-0016", new SourceLocation(a, new TextSpan(0, 1)));
            var s = DiagnosticRenderer.RenderAll(bag, map);
            Assert.True(s.IndexOf("a.hds", StringComparison.Ordinal) < s.IndexOf("b.hds", StringComparison.Ordinal));
            Assert.Contains("^\n\nerror[", s);
        }

        /// <summary>Caret output for the parser's recovery cases, all in one file, as a golden snapshot.</summary>
        [Fact]
        public void RecoveryCasesRendered()
        {
            const string src =
                "model M:\n" +
                "    init(a: tensor):\n" +
                "        self.w = param()\n" +
                "    forward(x) oops:\n" +
                "        y = = x\n" +
                "        z = foo(a=1, 2)\n" +
                "        return z\n" +
                "    backward() = default\n" +
                "run M(\n";
            var r = ParseHelper.Unit(src);
            Snapshot.Match(DiagnosticRenderer.RenderAll(r.Diagnostics, r.Source, File));
        }
    }
}
