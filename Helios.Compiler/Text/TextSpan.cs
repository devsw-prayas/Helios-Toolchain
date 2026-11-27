namespace Helios.Compiler.Text
{
    /// <summary>A half-open range <c>[Start, Start + Length)</c> of UTF-16 offsets into one <see cref="SourceText"/>.</summary>
    public readonly record struct TextSpan(int Start, int Length)
    {
        public int End => Start + Length;
        public bool IsEmpty => Length == 0;

        public static TextSpan FromBounds(int start, int end)
        {
            if (end < start) throw new ArgumentOutOfRangeException(nameof(end), $"end {end} < start {start}");
            return new TextSpan(start, end - start);
        }

        public bool Contains(int offset) => offset >= Start && offset < End;

        public override string ToString() => $"[{Start}..{End})";
    }
}
