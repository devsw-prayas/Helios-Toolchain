using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Text;

namespace Helios.Compiler.Lexer
{
    /// <summary>
    /// One lexed token: its kind and where it sits in the source. <see cref="Name"/> is set only for
    /// <see cref="TokenKind.KdName"/>. Literal values are not parsed here; later stages read them from the span.
    /// Structural tokens (NEWLINE, INDENT, DEDENT, EOF) have an empty span at the position they were produced.
    /// </summary>
    public readonly struct Token
    {
        public readonly TokenKind Kind;
        public readonly int Start;
        public readonly int Length;
        public readonly NameId Name;

        public Token(TokenKind kind, int start, int length, NameId name = default)
        {
            Kind = kind;
            Start = start;
            Length = length;
            Name = name;
        }

        public TextSpan Span => new(Start, Length);
        public int End => Start + Length;

        public override string ToString() => $"{Kind} {Start}+{Length}";
    }
}
