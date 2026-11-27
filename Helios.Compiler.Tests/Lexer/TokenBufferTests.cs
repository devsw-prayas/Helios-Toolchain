using Helios.Compiler.Lexer;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;

namespace Helios.Compiler.Tests.Lexer
{
    public class TokenBufferTests
    {
        [Fact]
        public void GrowsAndKeepsOrder()
        {
            var b = new TokenBuffer(4);
            for (int i = 0; i < 100; i++) b.Add(new Token(TokenKind.KdName, i, 1, new NameId((uint)i + 1)));

            Assert.Equal(100, b.Count);
            Assert.Equal(57, b[57].Start);
            Assert.Equal(new NameId(58), b[57].Name);
            Assert.Equal(100, b.AsSpan().Length);
        }

        [Fact]
        public void AtClampsToTheLastToken()
        {
            var b = new TokenBuffer();
            b.Add(new Token(TokenKind.KdName, 0, 1));
            b.Add(new Token(TokenKind.KdEoF, 1, 0));

            Assert.Equal(TokenKind.KdEoF, b.At(50).Kind);
            Assert.Equal(TokenKind.KdEoF, b.At(-1).Kind);
            Assert.Equal(TokenKind.KdName, b.At(0).Kind);
        }

        [Fact]
        public void IndexerIsBoundsChecked()
        {
            var b = new TokenBuffer();
            b.Add(new Token(TokenKind.KdEoF, 0, 0));

            Assert.Throws<ArgumentOutOfRangeException>(() => b[1]);
            Assert.Throws<InvalidOperationException>(() => new TokenBuffer().At(0));
        }

        [Fact]
        public void TokenSpanAndEnd()
        {
            var t = new Token(TokenKind.KdStringLiteral, 10, 6);

            Assert.Equal(16, t.End);
            Assert.Equal(new Helios.Compiler.Text.TextSpan(10, 6), t.Span);
            Assert.True(t.Name.IsNone);
        }
    }
}
