using System.Text;
using Helios.Compiler.Syntax.Ast;
using static Helios.Compiler.Tests.Parser.ParseHelper;
using ParserType = Helios.Compiler.Parser.Parser;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>
    /// The 1024-level expression nesting limit (H-0200-0039): exactly at the limit parses, prints and formats; one past
    /// it reports once and recovers at the next line; far past it never overflows the stack.
    /// </summary>
    public class ExpressionDepthTests
    {
        private const int Limit = ParserType.MaxExpressionDepth;

        private static string InForward(string expr) =>
            "model M:\n    init():\n        self.w = param()\n    forward(x):\n        y = " + expr +
            "\n        z = y + 1\n        return z\n    backward() = default\n";

        private static string Repeat(string s, int n) => new StringBuilder(s.Length * n).Insert(0, s, n).ToString();

        /// <summary>Shapes that nest by one level per repetition, with n repetitions on top of a leaf.</summary>
        public static TheoryData<string> Shapes() => new()
        {
            "parens", "unary", "call", "member", "postfix_call", "left_add", "left_mul", "right_pow", "neg_pow", "right_sub",
        };

        /// <summary>An expression whose depth (tree height and parser nesting, whichever is larger) is n + 1.</summary>
        private static string Build(string shape, int n) => shape switch
        {
            "parens" => Repeat("(", n) + "x" + Repeat(")", n),
            "unary" => Repeat("-", n) + "x",
            "call" => Repeat("f(", n) + "x" + Repeat(")", n),
            "member" => "x" + Repeat(".m", n),
            "postfix_call" => "f" + Repeat("()", n),
            "left_add" => "x" + Repeat(" + x", n),
            "left_mul" => "x" + Repeat(" * x", n),
            "right_pow" => Repeat("x ** ", n) + "x",
            "neg_pow" => Repeat("x ** -", n / 2) + "x" + (n % 2 == 1 ? " ** x" : ""),
            "right_sub" => Repeat("x - (", n) + "x" + Repeat(")", n),
            _ => throw new ArgumentException(shape),
        };

        [Theory]
        [MemberData(nameof(Shapes))]
        public void AtTheLimitParsesPrintsAndRoundTrips(string shape)
        {
            var n = Limit - 1;
            var r = Unit(InForward(Build(shape, n)));
            Assert.Equal("", r.Codes);

            // print, format and reparse a tree this deep without overflowing either walker
            var formatted = HdsFormatter.Format(r.Tree!, r.Names, r.Source);
            var again = Unit(formatted);
            Assert.Equal("", again.Codes);
            Assert.Equal(r.Printed, again.Printed);
        }

        [Theory]
        [MemberData(nameof(Shapes))]
        public void OnePastTheLimitReportsOnceAndRecovers(string shape)
        {
            var r = Unit(InForward(Build(shape, Limit)));
            Assert.Equal("H-0200-0039", r.Codes);
            Assert.Contains("(assign z (+ y 1))", r.Printed);
            Assert.Contains("(return z)", r.Printed);
        }

        [Theory]
        [MemberData(nameof(Shapes))]
        public void FarPastTheLimitNeverOverflows(string shape)
        {
            var r = Unit(InForward(Build(shape, 100_000)));
            Assert.Equal("H-0200-0039", r.Codes);
            Assert.Contains("(return z)", r.Printed);
        }

        [Fact]
        public void ErrorPointsAtTheTokenThatCrossedTheLimit()
        {
            var src = InForward(Build("parens", Limit));
            var r = Unit(src);
            var d = Assert.Single(r.Diagnostics.InOrder());
            // "y = " opens level 1 and each '(' one more; the error sits on the first token of level 1025, after the 1024th '('
            Assert.Equal(src.IndexOf("y = ", StringComparison.Ordinal) + 4 + Limit, d.Location.Span.Start);
            Assert.Contains("1024", d.Note);
        }

        /// <summary>
        /// Where the error lands, as an offset into the expression, for shapes one level past the limit. Infix and
        /// postfix chains point at the operator, '.', or '(' that added level 1025; prefix chains (unary minus, the
        /// right-folded '**') at their outermost operator, which is the expression start.
        /// </summary>
        [Theory]
        [InlineData("left_add", 1 + 1023 * 4 + 1)]   // "x" then " + x" × 1024: the 1024th '+'
        [InlineData("left_mul", 1 + 1023 * 4 + 1)]
        [InlineData("member", 1 + 1023 * 2)]         // "x" then ".m" × 1024: the 1024th '.'
        [InlineData("postfix_call", 1 + 1023 * 2)]   // "f" then "()" × 1024: the 1024th '('
        [InlineData("unary", 0)]
        [InlineData("right_pow", 0)]
        [InlineData("parens", Limit)]                // first token after the 1024th '('
        public void ErrorPointsAtTheOperatorThatAddedTheLevel(string shape, int offsetInExpr)
        {
            var src = InForward(Build(shape, Limit));
            var d = Assert.Single(Unit(src).Diagnostics.InOrder());
            Assert.Equal(src.IndexOf("y = ", StringComparison.Ordinal) + 4 + offsetInExpr, d.Location.Span.Start);
        }

        [Fact]
        public void PrecedenceIsUnchanged()
        {
            Assert.Equal("(neg (** a 2))", Expr("-a ** 2").Printed);
            Assert.Equal("(** 2 (neg 1))", Expr("2 ** -1").Printed);
            Assert.Equal("(** a (** b c))", Expr("a ** b ** c").Printed);
            Assert.Equal("(neg (** a (neg (neg (** b c)))))", Expr("-a ** --b ** c").Printed);
            Assert.Equal("(- (- a (* b c)) (@ d e))", Expr("a - b * c - d @ e").Printed);
            Assert.Equal("(+ (* (** a b) c) (neg d))", Expr("a ** b * c + -d").Printed);
            Assert.Equal("(** (. (call f x) y) (call g))", Expr("f(x).y ** g()").Printed);
        }

        [Fact]
        public void SpansMatchTheRecursiveGrammar()
        {
            var e = (UnaryExpr)ParseTree("-a ** -b");
            Assert.Equal((0, 8), (e.Span.Start, e.Span.End));
            var pow = (BinaryExpr)e.Operand;
            Assert.Equal((1, 8), (pow.Span.Start, pow.Span.End));
            Assert.Equal((6, 8), (pow.Right.Span.Start, pow.Right.Span.End));

            var sum = (BinaryExpr)ParseTree("a * b + c * d - e");
            Assert.Equal((0, 17), (sum.Span.Start, sum.Span.End));
            var inner = (BinaryExpr)sum.Left;
            Assert.Equal((0, 13), (inner.Span.Start, inner.Span.End));
            Assert.Equal((8, 13), (((BinaryExpr)inner.Right).Span.Start, ((BinaryExpr)inner.Right).Span.End));
        }

        [Fact]
        public void DepthIsTreeHeight()
        {
            Assert.Equal(1, ParseTree("x").Depth);
            Assert.Equal(1, ParseTree("((x))").Depth);
            Assert.Equal(3, ParseTree("-(a + b)").Depth);
            Assert.Equal(4, ParseTree("f(a, g(b.c))").Depth);
            Assert.Equal(3, ParseTree("a + b + c").Depth);
        }

        /// <summary>
        /// In an optimized build a 1 MB stack (a console or WPF main thread) holds every shape at the limit, so the
        /// limit, not the stack backstop, decides. Unoptimized Debug frames are several times larger, so there the
        /// backstop may report H-0200-0039 earlier; it must still never crash. CI runs the Release assertion.
        /// </summary>
        [Fact]
        public void OneMegabyteThreadReachesTheFullLimit()
        {
            var results = new List<string>();
            Exception? failure = null;
            var t = new Thread(() =>
            {
                try
                {
                    foreach (string shape in Shapes())
                    {
                        var r = Unit(InForward(Build(shape, Limit - 1)));
                        var formatted = HdsFormatter.Format(r.Tree!, r.Names, r.Source);
                        results.Add($"{shape}:{r.Codes}:{Unit(formatted).Codes}");
                    }
                }
                catch (Exception e) { failure = e; }
            }, maxStackSize: 1024 * 1024);
            t.Start();
            t.Join();
            Assert.Null(failure);
            Assert.Equal(10, results.Count);
#if !DEBUG
            Assert.Equal("", string.Join(" ", results.Where(l => !l.EndsWith("::", StringComparison.Ordinal))));
#endif
        }

        /// <summary>On a thread with a small stack the backstop reports H-0200-0039 instead of overflowing.</summary>
        [Fact]
        public void SmallStackThreadReportsInsteadOfCrashing()
        {
            string codes = "";
            Exception? failure = null;
            var t = new Thread(() =>
            {
                try { codes = Unit(InForward(Build("parens", Limit - 1))).Codes; }
                catch (Exception e) { failure = e; }
            }, maxStackSize: 192 * 1024);
            t.Start();
            t.Join();
            Assert.Null(failure);
            Assert.True(codes is "" or "H-0200-0039", codes);
        }

        private static Helios.Compiler.Syntax.Ast.Expr ParseTree(string src)
        {
            var text = new Helios.Compiler.Text.SourceText("e.hds", src);
            var names = new Helios.Compiler.Syntax.NameTable();
            var diags = new Helios.Compiler.Diagnostics.DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new Helios.Compiler.Text.SourceFileId(0), names, diags);
            var e = ParserType.ParseExpression(text, new Helios.Compiler.Text.SourceFileId(0), tokens, names, diags);
            Assert.Equal(0, diags.Count);
            return e;
        }
    }
}
