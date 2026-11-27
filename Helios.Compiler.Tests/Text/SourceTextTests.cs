using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Text
{
    public class SourceTextTests
    {
        [Theory]
        [InlineData("a\nbc\nd")]
        [InlineData("a\r\nbc\r\nd")]
        [InlineData("a\rbc\rd")]
        public void LineColAcrossLineBreakStyles(string text)
        {
            var s = new SourceText("t.hds", text);
            var b = text.IndexOf('b');
            var d = text.IndexOf('d');

            Assert.Equal(3, s.LineCount);
            Assert.Equal((1, 1), s.GetLineCol(0));
            Assert.Equal((2, 1), s.GetLineCol(b));
            Assert.Equal((2, 2), s.GetLineCol(b + 1));
            Assert.Equal((3, 1), s.GetLineCol(d));
        }

        [Fact]
        public void CrLfBreakBelongsToItsLine()
        {
            var s = new SourceText("t.hds", "ab\r\ncd");

            Assert.Equal((1, 3), s.GetLineCol(2)); // \r
            Assert.Equal((1, 4), s.GetLineCol(3)); // \n
            Assert.Equal((2, 1), s.GetLineCol(4));
        }

        [Fact]
        public void NoTrailingNewline()
        {
            var s = new SourceText("t.hds", "model M:\n    init():");

            Assert.Equal(2, s.LineCount);
            Assert.Equal("    init():", s.GetLineText(2).ToString());
            Assert.Equal((2, 12), s.GetLineCol(s.Length)); // EOF position is valid
        }

        [Fact]
        public void TrailingNewlineEndsWithEmptyLine()
        {
            var s = new SourceText("t.hds", "x\n");

            Assert.Equal(2, s.LineCount);
            Assert.Equal("", s.GetLineText(2).ToString());
            Assert.Equal((2, 1), s.GetLineCol(2));
        }

        [Fact]
        public void EmptyText()
        {
            var s = new SourceText("t.hds", "");

            Assert.Equal(1, s.LineCount);
            Assert.Equal((1, 1), s.GetLineCol(0));
            Assert.Equal("", s.GetLineText(1).ToString());
        }

        [Theory]
        [InlineData("one\ntwo\nthree")]
        [InlineData("one\r\ntwo\r\nthree")]
        [InlineData("one\rtwo\rthree\r\n")]
        public void LineTextExcludesBreaks(string text)
        {
            var s = new SourceText("t.hds", text);

            Assert.Equal("one", s.GetLineText(1).ToString());
            Assert.Equal("two", s.GetLineText(2).ToString());
            Assert.Equal("three", s.GetLineText(3).ToString());
        }

        [Fact]
        public void SpanIndexerSlicesWithoutCopyingText()
        {
            var s = new SourceText("t.hds", "self.w_q = param()");
            Assert.Equal("w_q", s[new TextSpan(5, 3)].ToString());
        }

        [Fact]
        public void OutOfRangeThrows()
        {
            var s = new SourceText("t.hds", "ab");

            Assert.Throws<ArgumentOutOfRangeException>(() => s.GetLineCol(3));
            Assert.Throws<ArgumentOutOfRangeException>(() => s.GetLineCol(-1));
            Assert.Throws<ArgumentOutOfRangeException>(() => s.GetLineSpan(0));
            Assert.Throws<ArgumentOutOfRangeException>(() => s.GetLineSpan(2));
        }

        [Fact]
        public void EveryOffsetMapsBackToItsLine()
        {
            var text = "a\r\n\nbb\rccc\n\r\nd";
            var s = new SourceText("t.hds", text);

            for (int off = 0; off <= text.Length; off++)
            {
                var (line, col) = s.GetLineCol(off);
                var span = s.GetLineSpan(line);
                Assert.Equal(span.Start + col - 1, off);
            }
        }

        [Fact]
        public void TextSpanBounds()
        {
            var span = TextSpan.FromBounds(3, 7);

            Assert.Equal(new TextSpan(3, 4), span);
            Assert.Equal(7, span.End);
            Assert.True(span.Contains(6));
            Assert.False(span.Contains(7));
            Assert.Throws<ArgumentOutOfRangeException>(() => TextSpan.FromBounds(5, 4));
        }

        [Fact]
        public void LocationNoneHasNoFile()
        {
            Assert.True(SourceLocation.None.File.IsNone);
            Assert.False(new SourceFileId(0).IsNone);
        }
    }
}
