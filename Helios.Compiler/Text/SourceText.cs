namespace Helios.Compiler.Text
{
    /// <summary>
    /// One source file, held once. A line-start table is built on construction, so line and column lookups are a
    /// binary search. Line breaks are <c>\r\n</c>, <c>\n</c> or a lone <c>\r</c>. Lines and columns are 1-based.
    /// Columns count UTF-16 code units.
    /// </summary>
    public sealed class SourceText
    {
        private readonly int[] _lineStarts;

        public string Path { get; }
        public string Text { get; }
        public int Length => Text.Length;
        public int LineCount => _lineStarts.Length;

        public SourceText(string path, string text)
        {
            Path = path ?? throw new ArgumentNullException(nameof(path));
            Text = text ?? throw new ArgumentNullException(nameof(text));
            _lineStarts = BuildLineStarts(text);
        }

        public static SourceText FromFile(string path) => new(path, File.ReadAllText(path));

        public ReadOnlySpan<char> this[TextSpan span] => Text.AsSpan(span.Start, span.Length);

        /// <summary>1-based line and column of an offset in <c>[0, Length]</c>. Length is the EOF position.</summary>
        public (int Line, int Column) GetLineCol(int offset)
        {
            if ((uint)offset > (uint)Text.Length)
                throw new ArgumentOutOfRangeException(nameof(offset), offset, $"text length is {Text.Length}");

            var i = Array.BinarySearch(_lineStarts, offset);
            if (i < 0) i = ~i - 1;
            return (i + 1, offset - _lineStarts[i] + 1);
        }

        /// <summary>Span of a 1-based line, excluding its line break.</summary>
        public TextSpan GetLineSpan(int line)
        {
            if (line < 1 || line > _lineStarts.Length)
                throw new ArgumentOutOfRangeException(nameof(line), line, $"line count is {_lineStarts.Length}");

            var start = _lineStarts[line - 1];
            var end = line < _lineStarts.Length ? _lineStarts[line] : Text.Length;
            // strip the break that ends this line: \r\n, \n or \r
            if (end > start && Text[end - 1] == '\n') end--;
            if (end > start && Text[end - 1] == '\r') end--;
            return TextSpan.FromBounds(start, end);
        }

        public ReadOnlySpan<char> GetLineText(int line) => this[GetLineSpan(line)];

        private static int[] BuildLineStarts(string text)
        {
            var starts = new List<int>(text.Length / 32 + 1) { 0 };
            for (int i = 0; i < text.Length; i++)
            {
                var c = text[i];
                if (c == '\r')
                {
                    if (i + 1 < text.Length && text[i + 1] == '\n') i++;
                    starts.Add(i + 1);
                }
                else if (c == '\n')
                {
                    starts.Add(i + 1);
                }
            }
            return starts.ToArray();
        }
    }
}
