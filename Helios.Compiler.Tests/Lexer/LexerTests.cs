using Helios.Compiler.Registry;
using static Helios.Compiler.Tests.Lexer.LexHelper;

namespace Helios.Compiler.Tests.Lexer
{
    public class LexerTests
    {
        [Theory]
        [InlineData("", "EoF")]
        [InlineData("\n\n   \n", "EoF")]
        [InlineData("x", "Name NewLine EoF")]
        [InlineData("x\n", "Name NewLine EoF")]
        [InlineData("x = y", "Name Equals Name NewLine EoF")]
        [InlineData("a + b - c * d / e @ f", "Name Plus Name Minus Name Star Name Slash Name Matmul Name NewLine EoF")]
        [InlineData("a ** b", "Name StarStar Name NewLine EoF")]
        [InlineData("a * * b", "Name Star Star Name NewLine EoF")]
        [InlineData("self.w.x", "Self Dot Name Dot Name NewLine EoF")]
        [InlineData("f(a, b): c | d", "Name LParen Name Comma Name RParen Colon Name Pipe Name NewLine EoF")]
        [InlineData("t[i]", "Name LBracket Name RBracket NewLine EoF")]
        public void Operators(string src, string kinds)
        {
            var r = Lex(src);
            Assert.Equal(kinds, r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
            AssertWellFormed(r.Tokens);
        }

        [Fact]
        public void KeywordsAndNames()
        {
            var r = Lex("model init forward backward return self default tensor float32 int float bool hash mymodel _x x9");
            Assert.Equal(
                "Model Init Forward Backward Return Self Default Tensor Float32 IntType FloatType Bool Hash Name Name Name NewLine EoF",
                r.Kinds);
        }

        [Fact]
        public void CompilerAndPragmaAreNamesWithoutHash()
        {
            Assert.Equal("Name Name NewLine EoF", Lex("compiler pragma").Kinds);
        }

        [Fact]
        public void NamesAreInterned()
        {
            var r = Lex("abc x abc");
            Assert.Equal(r.Tokens[0].Name, r.Tokens[2].Name);
            Assert.NotEqual(r.Tokens[0].Name, r.Tokens[1].Name);
            Assert.Equal("abc", r.Names[r.Tokens[0].Name]);
        }

        [Fact]
        public void KeywordsCarryNoName()
        {
            Assert.True(Lex("model").Tokens[0].Name.IsNone);
        }

        [Fact]
        public void IndentAndDedent()
        {
            var r = Lex("a:\n    b:\n        c\n    d\ne\n");
            Assert.Equal("Name Colon NewLine Indent Name Colon NewLine Indent Name NewLine Dedent Name NewLine Dedent Name NewLine EoF",
                         r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void PendingDedentsAtEndOfFile()
        {
            var r = Lex("a:\n  b:\n    c");
            Assert.Equal("Name Colon NewLine Indent Name Colon NewLine Indent Name NewLine Dedent Dedent EoF", r.Kinds);
            AssertWellFormed(r.Tokens);
        }

        [Fact]
        public void BlankAndCommentLinesEmitNothing()
        {
            var r = Lex("a:\n\n   # comment\n        \n    b  # trailing\n# top\n\n    c\n");
            Assert.Equal("Name Colon NewLine Indent Name NewLine Name NewLine Dedent EoF", r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void AllLineBreakStyles()
        {
            var r = Lex("a\r\nb\rc\nd");
            Assert.Equal("Name NewLine Name NewLine Name NewLine Name NewLine EoF", r.Kinds);
            Assert.Equal(2, r.Tokens[1].Length);
            Assert.Equal(1, r.Tokens[3].Length);
        }

        [Fact]
        public void BracketsJoinLines()
        {
            var r = Lex("x = f(a,\n      b,\n# comment\n  [c,\n d])\ny\n");
            Assert.Equal("Name Equals Name LParen Name Comma Name Comma LBracket Name Comma Name RBracket RParen NewLine Name NewLine EoF",
                         r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void TabInIndentationIsReportedAndCountsAsFourSpaces()
        {
            var r = Lex("a:\n\tb\n    c\n");
            Assert.Equal("Name Colon NewLine Indent Name NewLine Name NewLine Dedent EoF", r.Kinds);
            Assert.Equal("H-0100-0008", r.Codes);
            Assert.NotNull(r.Diagnostics.InOrder()[0].Note);
        }

        [Fact]
        public void TabOnBlankLineIsIgnored()
        {
            Assert.Equal(0, Lex("a\n\t\nb\n").Diagnostics.Count);
        }

        [Fact]
        public void TabAfterTheIndentIsFine()
        {
            Assert.Equal(0, Lex("a\tb\n").Diagnostics.Count);
        }

        [Fact]
        public void InconsistentDedentReanchorsTheBlockAndIsReportedOnce()
        {
            // c and d dedent to column 2, between levels 0 and 4: the block is re-anchored at 2, so both stay in it.
            var r = Lex("a:\n    b\n  c\n  d\ne\n");
            Assert.Equal("H-0100-0006", r.Codes);
            Assert.Equal("Name Colon NewLine Indent Name NewLine Name NewLine Name NewLine Dedent Name NewLine EoF", r.Kinds);
            AssertWellFormed(r.Tokens);
        }

        [Fact]
        public void IndentedFirstLineIsReported()
        {
            var r = Lex("   a\n   b\n");
            Assert.Equal("H-0100-0005", r.Codes);
            Assert.Equal("Name NewLine Name NewLine EoF", r.Kinds);
            AssertWellFormed(r.Tokens);
        }

        [Fact]
        public void UnmatchedCloserIsReported()
        {
            var r = Lex("a)\n");
            Assert.Equal("H-0100-0009", r.Codes);
            Assert.Equal("Name RParen NewLine EoF", r.Kinds);
        }

        [Fact]
        public void MismatchedCloserIsReported()
        {
            var r = Lex("f(a]\nb\n");
            Assert.Equal("H-0100-0011", r.Codes);
            Assert.Equal("Name LParen Name RBracket NewLine Name NewLine EoF", r.Kinds);
        }

        [Fact]
        public void UnclosedBracketIsReportedAtTheOpener()
        {
            var r = Lex("x = f(a,\n  b\n");
            Assert.Equal("H-0100-0010", r.Codes);
            Assert.Equal(5, r.Diagnostics.InOrder()[0].Location.Span.Start);
            Assert.Equal(TokenKind.KdEoF, r.Tokens[r.Tokens.Count - 1].Kind);
        }

        [Fact]
        public void Strings()
        {
            var r = Lex("include \"layers/norm.hds\"\n");
            Assert.Equal("Include StringLiteral NewLine EoF", r.Kinds);
            Assert.Equal("\"layers/norm.hds\"", r.Text(r.Tokens[1]));
        }

        [Fact]
        public void BackslashInStringIsLiteral()
        {
            var r = Lex("\"a\\b\"");
            Assert.Equal("StringLiteral NewLine EoF", r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void UnterminatedStringStopsAtLineEnd()
        {
            var r = Lex("include \"abc\nx\n");
            Assert.Equal("H-0100-0002", r.Codes);
            Assert.Equal("Include Error NewLine Name NewLine EoF", r.Kinds);
            Assert.Equal("\"abc", r.Text(r.Tokens[1]));
        }

        [Theory]
        [InlineData("a $ b", "'$'")]
        [InlineData("a ! b", "'!'")]
        [InlineData("a \u00e9 b", "'\u00e9'")]
        [InlineData("a \u0001 b", "U+0001")]
        [InlineData("a \U0001F600 b", "U+1F600")]
        public void BadCharacterBecomesErrorTokenAndLexingContinues(string src, string shown)
        {
            var r = Lex(src);
            Assert.Equal("Name Error Name NewLine EoF", r.Kinds);
            var d = Assert.Single(r.Diagnostics.InOrder());
            Assert.Equal("H-0100-0001", d.Code);
            Assert.Equal($"unexpected character {shown}", d.Message);
        }

        [Fact]
        public void LoneSurrogateIsOneErrorToken()
        {
            var r = Lex("a \uD800 b");
            Assert.Equal("Name Error Name NewLine EoF", r.Kinds);
            Assert.Contains("U+D800", r.Diagnostics.InOrder()[0].Message);
        }

        [Theory]
        [InlineData("1", "IntegerLiteral")]
        [InlineData("512", "IntegerLiteral")]
        [InlineData("1.0", "FloatingLiteral")]
        [InlineData("1.", "FloatingLiteral")]
        [InlineData(".5", "FloatingLiteral")]
        public void BasicNumbers(string src, string kind)
        {
            var r = Lex(src);
            Assert.Equal($"{kind} NewLine EoF", r.Kinds);
            Assert.Equal(src.Length, r.Tokens[0].Length);
        }

        [Fact]
        public void StructuralTokensHaveEmptySpansAtTheirPosition()
        {
            var r = Lex("a:\n  b");
            var indent = r.Tokens[3];
            Assert.Equal(TokenKind.KdIndent, indent.Kind);
            Assert.Equal((5, 0), (indent.Start, indent.Length));
            Assert.Equal((6, 0), (r.Tokens[r.Tokens.Count - 1].Start, r.Tokens[r.Tokens.Count - 1].Length));
        }
    }
}
