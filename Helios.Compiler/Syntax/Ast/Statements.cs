using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    public abstract class Stmt : SyntaxNode
    {
        protected Stmt(TextSpan span) : base(span) { }
    }

    /// <summary><c>self.Target = Value</c> inside <c>init</c>. Params, submodels and scalars all look like this; a later stage classifies them.</summary>
    public sealed class InitStmt(Identifier target, Expr value, TextSpan span) : Stmt(span)
    {
        public Identifier Target { get; } = target;
        public Expr Value { get; } = value;
    }

    /// <summary><c>Target = Value</c> inside <c>forward</c> or <c>backward</c>.</summary>
    public sealed class AssignStmt(Identifier target, Expr value, TextSpan span) : Stmt(span)
    {
        public Identifier Target { get; } = target;
        public Expr Value { get; } = value;
    }

    /// <summary><c>return Value</c>; a tuple return is a <see cref="TupleExpr"/>.</summary>
    public sealed class ReturnStmt(Expr value, TextSpan span) : Stmt(span)
    {
        public Expr Value { get; } = value;
    }

    /// <summary>
    /// A <c>#compiler</c> or <c>#pragma</c> line, kept opaque: directives have no grammar yet. The tokens are
    /// <see cref="FirstToken"/> .. <see cref="FirstToken"/> + <see cref="TokenCount"/> in the file's token buffer,
    /// starting with the directive token and ending before the NEWLINE.
    /// </summary>
    public sealed class DirectiveStmt(TokenKind kind, int firstToken, int tokenCount, TextSpan span) : Stmt(span)
    {
        public TokenKind Kind { get; } = kind;
        public int FirstToken { get; } = firstToken;
        public int TokenCount { get; } = tokenCount;
    }
}
