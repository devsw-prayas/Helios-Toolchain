namespace Helios.Compiler.Text
{
    /// <summary>Index of a file in its compilation's SourceMap. <see cref="None"/> marks a location with no file.</summary>
    public readonly record struct SourceFileId(int Value)
    {
        public static readonly SourceFileId None = new(-1);

        public bool IsNone => Value < 0;

        public override string ToString() => IsNone ? "file:none" : $"file:{Value}";
    }

    /// <summary>A span inside one source file.</summary>
    public readonly record struct SourceLocation(SourceFileId File, TextSpan Span)
    {
        public static readonly SourceLocation None = new(SourceFileId.None, default);

        public override string ToString() => $"{File}{Span}";
    }
}
