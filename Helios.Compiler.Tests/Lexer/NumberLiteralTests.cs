using static Helios.Compiler.Tests.Lexer.LexHelper;

namespace Helios.Compiler.Tests.Lexer
{
    public class NumberLiteralTests
    {
        [Theory]
        [InlineData("0", "IntegerLiteral")]
        [InlineData("2048", "IntegerLiteral")]
        [InlineData("0x1F", "IntegerLiteral")]
        [InlineData("0XabCD", "IntegerLiteral")]
        [InlineData("1e-5", "FloatingLiteral")]
        [InlineData("1e5", "FloatingLiteral")]
        [InlineData("3.0E+2", "FloatingLiteral")]
        [InlineData("2.5e10", "FloatingLiteral")]
        [InlineData("1.e3", "FloatingLiteral")]
        [InlineData(".5", "FloatingLiteral")]
        [InlineData(".5e-3", "FloatingLiteral")]
        [InlineData("0x1.8p3", "FloatingLiteral")]
        [InlineData("0x1p-2", "FloatingLiteral")]
        [InlineData("0X.8P+1", "FloatingLiteral")]
        [InlineData("0x1.p0", "FloatingLiteral")]
        [InlineData("0xA.Bp10", "FloatingLiteral")]
        public void ValidLiterals(string src, string kind)
        {
            var r = Lex(src);
            Assert.Equal($"{kind} NewLine EoF", r.Kinds);
            Assert.Equal(src.Length, r.Tokens[0].Length);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Theory]
        [InlineData("1e", "invalid number literal '1e': exponent has no digits")]
        [InlineData("1e+", "invalid number literal '1e+': exponent has no digits")]
        [InlineData("2.5E-", "invalid number literal '2.5E-': exponent has no digits")]
        [InlineData("0x", "invalid number literal '0x': hex literal has no digits")]
        [InlineData("0xg1", "invalid number literal '0xg1': hex literal has no digits")]
        [InlineData("0x1p", "invalid number literal '0x1p': exponent has no digits")]
        [InlineData("12abc", "invalid number literal '12abc'")]
        [InlineData("1.5f", "invalid number literal '1.5f'")]
        [InlineData("0x1Fz", "invalid number literal '0x1Fz'")]
        [InlineData("1e5x", "invalid number literal '1e5x'")]
        public void InvalidLiteralsAreOneErrorToken(string src, string message)
        {
            var r = Lex(src);
            Assert.Equal("Error NewLine EoF", r.Kinds);
            Assert.Equal(src.Length, r.Tokens[0].Length);
            var d = Assert.Single(r.Diagnostics.InOrder());
            Assert.Equal("H-0100-0004", d.Code);
            Assert.Equal(message, d.Message);
        }

        [Theory]
        [InlineData("0x1.8")]
        [InlineData("0x.8")]
        [InlineData("0x1F.e")]
        public void HexFloatWithoutExponentHasANote(string src)
        {
            var r = Lex(src);
            Assert.Equal("Error NewLine EoF", r.Kinds);
            var d = Assert.Single(r.Diagnostics.InOrder());
            Assert.Equal("H-0100-0012", d.Code);
            Assert.Contains("0x1.8p0", d.Note);
        }

        [Fact]
        public void SignIsAnOperatorNotPartOfTheLiteral()
        {
            Assert.Equal("Minus IntegerLiteral Plus FloatingLiteral NewLine EoF", Lex("-1 + .5e2").Kinds);
        }

        [Fact]
        public void ExponentSignStaysInTheLiteral()
        {
            var r = Lex("eps=1e-5-x");
            Assert.Equal("Name Equals FloatingLiteral Minus Name NewLine EoF", r.Kinds);
            Assert.Equal("1e-5", r.Text(r.Tokens[2]));
        }

        [Fact]
        public void LexingContinuesAfterAnInvalidLiteral()
        {
            var r = Lex("a = 1e+ b\nc = 2\n");
            Assert.Equal("Name Equals Error Name NewLine Name Equals IntegerLiteral NewLine EoF", r.Kinds);
        }

        [Fact]
        public void DotBeforeADigitStartsAFloat()
        {
            // '.' followed by a digit is always a FLOAT, even after a name; the parser rejects "x.5".
            Assert.Equal("Self Dot Name NewLine EoF", Lex("self.w1").Kinds);
            Assert.Equal("Name FloatingLiteral NewLine EoF", Lex("x.5").Kinds);
        }

        [Fact]
        public void NumbersInsideShapes()
        {
            Assert.Equal("Tensor LBracket Float32 Comma LParen Name Comma IntegerLiteral RParen RBracket NewLine EoF",
                         Lex("tensor[float32, (batch, 512)]").Kinds);
        }
    }
}
