using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    /// <summary>
    /// Base of every AST node. Nodes are immutable, carry the span of the source they came from, and expose child
    /// lists as <see cref="System.Collections.Immutable.ImmutableArray{T}"/>. Names are interned <see cref="NameId"/>s;
    /// literal values are left in the source and read from the span by later stages.
    /// </summary>
    public abstract class SyntaxNode
    {
        protected SyntaxNode(TextSpan span) => Span = span;

        public TextSpan Span { get; }
    }

    /// <summary>An interned name and where it was written.</summary>
    public readonly record struct Identifier(NameId Name, TextSpan Span)
    {
        public bool IsMissing => Name.IsNone;
    }
}
