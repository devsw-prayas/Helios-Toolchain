using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>
    /// parse → print is stable, and parse → format → parse → print gives the same dump. Also the
    /// formatter is idempotent: formatting its own output changes nothing.
    /// </summary>
    public class RoundTripTests
    {
        private static (CompilationUnit Unit, NameTable Names, SourceText Text, DiagnosticBag Diags) ParseFile(string src)
        {
            var text = new SourceText("rt.hds", src);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new SourceFileId(0), names, diags);
            return (Helios.Compiler.Parser.Parser.Parse(text, new SourceFileId(0), tokens, names, diags), names, text, diags);
        }

        private static void RoundTrips(string src)
        {
            var a = ParseFile(src);
            Assert.Equal(0, a.Diags.Count);
            var printed = AstPrinter.Print(a.Unit, a.Names, a.Text);
            var again = ParseFile(src);
            Assert.Equal(printed, AstPrinter.Print(again.Unit, again.Names, again.Text));

            var formatted = HdsFormatter.Format(a.Unit, a.Names, a.Text);
            var b = ParseFile(formatted);
            Assert.True(b.Diags.Count == 0, "formatted source has errors:\n" + formatted);
            Assert.Equal(printed, AstPrinter.Print(b.Unit, b.Names, b.Text));
            Assert.Equal(formatted, HdsFormatter.Format(b.Unit, b.Names, b.Text));
        }

        [Fact]
        public void FullExample() => RoundTrips(TestSources.FullExample);

        [Fact]
        public void FullExampleFormatsCanonically()
        {
            var a = ParseFile(TestSources.FullExample);
            Snapshot.Match(HdsFormatter.Format(a.Unit, a.Names, a.Text));
        }

        [Fact]
        public void EveryConstruct() => RoundTrips(
            "#compiler optimize(3)\n" +
            "include \"a/b.hds\"\n" +
            "model M:\n" +
            "    init(a: int, b: float, c):\n" +
            "        self.w = param()\n" +
            "        self.s = -(a + b) ** 2 / c - 1e-5\n" +
            "    forward(x: tensor[bfloat16, (batch, 512)], y):\n" +
            "        #pragma loop_depth(4)\n" +
            "        z = (x @ self.w) * (y - x - (x - y))\n" +
            "        return tuple(z, self.n.forward(z, eps=1e-5))\n" +
            "    backward():\n" +
            "        g = grad(z)\n" +
            "        return g\n" +
            "run M(a=1, b=2.0, c=0x10):\n" +
            "    forward(tokens, mask)\n" +
            "    backward()\n");

        [Fact]
        public void TupleAssignmentAndIndexing() => RoundTrips(
            "model M:\n" +
            "    init():\n" +
            "        self.w = param()\n" +
            "    forward(x):\n" +
            "        q, k, v = chunk(x @ self.w, chunks=3)\n" +
            "        top = topk(q, k=4)[0]\n" +
            "        return -split(v, 2)[1][0] + (q + k)[0] + top\n" +
            "    backward() = default\n" +
            "run M():\n" +
            "    forward(x)\n");

        [Fact]
        public void AnnotationsBindingsAndBackwardModes() => RoundTrips(
            "#compiler optimize(2)\n" +
            "#compiler seed(7, replicate)\n" +
            "model M:\n" +
            "    init(d: int, h: int):\n" +
            "        self.k = d // h\n" +
            "        self.w: tensor[float32, (d, self.k)] = param(init=zeros)\n" +
            "    forward(x: tensor[float32, (batch, d)]):\n" +
            "        #pragma optimize(3)\n" +
            "        y = x @ self.w\n" +
            "        #pragma end\n" +
            "        return y\n" +
            "    backward() = optimize_default(3)\n" +
            "run M(d=8, h=2) where batch=4, seq=?:\n" +
            "    forward(tokens)\n" +
            "    backward() = default\n");

        [Theory]
        [InlineData("a - (b - c)", "a - (b - c)")]
        [InlineData("(a - b) - c", "a - b - c")]
        [InlineData("(a * b) + c", "a * b + c")]
        [InlineData("a * (b + c)", "a * (b + c)")]
        [InlineData("(-a) ** 2", "(-a) ** 2")]
        [InlineData("-(a ** 2)", "-a ** 2")]
        [InlineData("2 ** (-1)", "2 ** -1")]
        [InlineData("(a ** b) ** c", "(a ** b) ** c")]
        [InlineData("a ** (b ** c)", "a ** b ** c")]
        [InlineData("(f(x)).y", "f(x).y")]
        [InlineData("(a + b).c", "(a + b).c")]
        [InlineData("(a @ b)(c)", "(a @ b)(c)")]
        [InlineData("--a", "--a")]
        [InlineData("(1).m", "(1).m")]
        [InlineData("(2.5).m", "2.5.m")]
        public void FormatterUsesOnlyNeededParentheses(string src, string formatted)
        {
            var text = new SourceText("e.hds", src);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new SourceFileId(0), names, diags);
            var e = Helios.Compiler.Parser.Parser.ParseExpression(text, new SourceFileId(0), tokens, names, diags);
            Assert.Equal(0, diags.Count);
            Assert.Equal(formatted, HdsFormatter.FormatExpr(e, names, text));
        }

        /// <summary>Random expressions with random redundant parentheses all survive format → reparse.</summary>
        [Fact]
        public void RandomExpressionsRoundTrip()
        {
            var rng = new Random(2811);
            for (int i = 0; i < 2000; i++)
            {
                var src = RandomExpr(rng, 4);
                var (printed, formatted) = ExprRoundTrip(src);
                var (printed2, formatted2) = ExprRoundTrip(formatted);
                Assert.True(printed == printed2, $"{src}\n  formatted: {formatted}\n  {printed}\n  {printed2}");
                Assert.Equal(formatted, formatted2);
            }
        }

        private static (string Printed, string Formatted) ExprRoundTrip(string src)
        {
            var text = new SourceText("e.hds", src);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new SourceFileId(0), names, diags);
            var e = Helios.Compiler.Parser.Parser.ParseExpression(text, new SourceFileId(0), tokens, names, diags);
            Assert.True(diags.Count == 0, src);
            return (AstPrinter.PrintExpr(e, names, text), HdsFormatter.FormatExpr(e, names, text));
        }

        private static readonly string[] Leaves = ["a", "b", "x", "self.w", "1", "2.5", "1e-5", "0x1p3"];
        private static readonly string[] Ops = ["+", "-", "*", "/", "//", "@", "**"];

        private static string RandomExpr(Random rng, int depth)
        {
            if (depth == 0 || rng.Next(4) == 0) return Leaves[rng.Next(Leaves.Length)];
            string e = rng.Next(6) switch
            {
                0 => "-" + RandomExpr(rng, depth - 1),
                1 => $"f({RandomExpr(rng, depth - 1)}, k={RandomExpr(rng, depth - 1)})",
                2 => $"({RandomExpr(rng, depth - 1)}).m",
                _ => $"{RandomExpr(rng, depth - 1)} {Ops[rng.Next(Ops.Length)]} {RandomExpr(rng, depth - 1)}",
            };
            return rng.Next(3) == 0 ? $"({e})" : e;
        }
    }
}
