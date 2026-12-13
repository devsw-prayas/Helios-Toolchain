using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    public class ExpressionParserTests
    {
        private static void Parses(string src, string printed)
        {
            var r = Expr(src);
            Assert.Equal("", r.Codes);
            Assert.Equal(printed, r.Printed);
        }

        // ── One test per precedence / associativity rule ────────────

        [Fact] public void AdditiveIsLeftAssociative() => Parses("a - b - c", "(- (- a b) c)");
        [Fact] public void MultiplicativeIsLeftAssociative() => Parses("a / b * c", "(* (/ a b) c)");
        [Fact] public void MatmulSharesTheMultiplicativeLevel() => Parses("x @ w * s", "(* (@ x w) s)");
        [Fact] public void MultiplicativeBindsTighterThanAdditive() => Parses("a + b * c - d", "(- (+ a (* b c)) d)");
        [Fact] public void UnaryBindsTighterThanMultiplicative() => Parses("-a * b", "(* (neg a) b)");
        [Fact] public void PowerBindsTighterThanUnary() => Parses("-a ** 2", "(neg (** a 2))");
        [Fact] public void PowerRightSideMayBeUnary() => Parses("2 ** -1", "(** 2 (neg 1))");
        [Fact] public void PowerIsRightAssociative() => Parses("a ** b ** c", "(** a (** b c))");
        [Fact] public void PostfixBindsTighterThanPower() => Parses("f(x) ** 2", "(** (call f x) 2)");
        [Fact] public void MemberCallThenBinary() => Parses("self.norm.forward(x) + r", "(+ (call (. (. self norm) forward) x) r)");
        [Fact] public void DoubleNegation() => Parses("--a", "(neg (neg a))");
        [Fact] public void ParenthesesGroup() => Parses("(a + b) * c", "(* (+ a b) c)");

        // ── Primaries and calls ───────────────────────────────────────

        [Fact] public void Literals() => Parses("1.0 / sqrt(d_model) + 1e-5 + 0x1F", "(+ (+ (/ 1.0 (call sqrt d_model)) 1e-5) 0x1F)");
        [Fact] public void EmptyCall() => Parses("param()", "(call param)");
        [Fact] public void NestedCalls() => Parses("matmul(q, transpose(k))", "(call matmul q (call transpose k))");
        [Fact] public void KeywordArguments() => Parses("Attention(heads=heads, d_model=512)", "(call Attention (kw heads heads) (kw d_model 512))");
        [Fact] public void PositionalThenKeyword() => Parses("f(x, eps=1e-5)", "(call f x (kw eps 1e-5))");
        [Fact] public void CallOnACallResult() => Parses("f(a)(b)", "(call (call f a) b)");
        [Fact] public void Tuple() => Parses("tuple(q, scores)", "(tuple q scores)");
        [Fact] public void ArgumentsMaySpanLines() => Parses("f(a,\n  b)", "(call f a b)");
        [Fact] public void IndexIsPostfix() => Parses("chunk(x, chunks=2)[1] @ w", "(@ (index (call chunk x (kw chunks 2)) 1) w)");
        [Fact] public void IndexChains() => Parses("-c[0][1] ** 2", "(neg (** (index (index c 0) 1) 2))");
        [Fact] public void IndexThenMember() => Parses("self.s.forward(x)[0]", "(index (call (. (. self s) forward) x) 0)");

        [Fact]
        public void KeywordsAfterADotAreMemberNames() =>
            Parses("self.norm.forward(out)", "(call (. (. self norm) forward) out)");

        [Fact]
        public void DirectiveWordsAreNamesInExpressions() =>
            Parses("norm + value * seed", "(+ norm (* value seed))");

        // ── Errors ────────────────────────────────────────────────────

        [Fact]
        public void PositionalAfterKeywordIsReported()
        {
            var r = Expr("f(a=1, b)");
            Assert.Equal("H-0200-0031", r.Codes);
            Assert.Equal("(call f (kw a 1) b)", r.Printed);
        }

        [Fact]
        public void TupleNeedsTwoElements()
        {
            var r = Expr("tuple(q)");
            Assert.Equal("H-0200-0012", r.Codes);
            Assert.Equal("(tuple q)", r.Printed);
        }

        [Theory]
        [InlineData("a +", "H-0200-0010 1:4 expected expression, got end of line\n", "(+ a <error>)")]
        [InlineData("f(a", "H-0100-0010 1:2 unclosed bracket\nH-0200-0006 1:4 expected ')' or ',', got end of line\n", "(call f a)")]
        [InlineData("(a + b", "H-0100-0010 1:1 unclosed bracket\nH-0200-0006 1:7 expected ')', got end of line\n", "(+ a b)")]
        [InlineData("self.", "H-0200-0006 1:6 expected member name after '.', got end of line\n", "(. self <missing>)")]
        [InlineData("a b", "H-0200-0016 1:3 unexpected 'b' at end of statement\n", "a")]
        [InlineData("model", "H-0200-0010 1:1 expected expression, got 'model'\n", "<error>")]
        [InlineData("c[i]", "H-0200-0044 1:3 expected a non-negative integer literal index, got 'i'\n", "<error>")]
        [InlineData("c[-1] + d", "H-0200-0044 1:3 expected a non-negative integer literal index, got '-'\n", "(+ <error> d)")]
        [InlineData("c[0", "H-0100-0010 1:2 unclosed bracket\nH-0200-0006 1:4 expected ']', got end of line\n", "(index c 0)")]
        public void ErrorsAreReportedOnce(string src, string messages, string printed)
        {
            var r = Expr(src);
            Assert.Equal(messages, Messages(r.Source, r.Diagnostics));
            Assert.Equal(printed, r.Printed);
        }

        [Fact]
        public void OnlyOneErrorPerLine()
        {
            var r = Expr("f(+, *, /)");
            Assert.Equal(1, r.Diagnostics.Count);
        }
    }
}
