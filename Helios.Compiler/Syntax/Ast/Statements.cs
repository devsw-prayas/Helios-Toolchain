using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    public abstract class Stmt : SyntaxNode
    {
        protected Stmt(TextSpan span) : base(span) { }
    }

    /// <summary>
    /// <c>self.Target = Value</c> or <c>self.Target: tensor[...] = Value</c> inside <c>init</c>. Params, submodels and
    /// scalars all look like this; a later stage classifies them and checks that exactly the params are annotated.
    /// </summary>
    public sealed class InitStmt(Identifier target, TypeHint? annotation, Expr value, TextSpan span) : Stmt(span)
    {
        public Identifier Target { get; } = target;

        /// <summary>The declared dtype and shape, written <c>self.w: tensor[...] = param()</c>.</summary>
        public TypeHint? Annotation { get; } = annotation;

        public Expr Value { get; } = value;
    }

    /// <summary>
    /// <c>Target = Value</c> or <c>a, b, ... = Value</c> inside <c>forward</c> or <c>backward</c>. With several targets
    /// each name takes one output of the value, in order.
    /// </summary>
    public sealed class AssignStmt(ImmutableArray<Identifier> targets, Expr value, TextSpan span) : Stmt(span)
    {
        public AssignStmt(Identifier target, Expr value, TextSpan span) : this([target], value, span) { }

        /// <summary>One name, or two or more for a tuple assignment.</summary>
        public ImmutableArray<Identifier> Targets { get; } = targets;

        public Expr Value { get; } = value;
    }

    /// <summary><c>return Value</c>; a tuple return is a <see cref="TupleExpr"/>.</summary>
    public sealed class ReturnStmt(Expr value, TextSpan span) : Stmt(span)
    {
        public Expr Value { get; } = value;
    }

    /// <summary>
    /// A <c>#compiler</c> or <c>#pragma</c> line: <c>word</c> or <c>word(arg, ...)</c>. The parser only checks this
    /// shape; which words and arguments are valid, and where, is checked by the resolver. The tokens are
    /// <see cref="FirstToken"/> .. <see cref="FirstToken"/> + <see cref="TokenCount"/> in the file's token buffer,
    /// starting with the directive token and ending before the NEWLINE.
    /// </summary>
    public sealed class DirectiveStmt(
        TokenKind kind,
        DirectiveWord word,
        bool hasArgs,
        ImmutableArray<DirectiveArg> args,
        int firstToken,
        int tokenCount,
        TextSpan span) : Stmt(span)
    {
        /// <summary><see cref="TokenKind.KdCompiler"/> or <see cref="TokenKind.KdPragma"/>.</summary>
        public TokenKind Kind { get; } = kind;

        public DirectiveWord Word { get; } = word;

        /// <summary>True when the word was followed by a parenthesised argument list, even an empty one.</summary>
        public bool HasArgs { get; } = hasArgs;

        public ImmutableArray<DirectiveArg> Args { get; } = args;
        public int FirstToken { get; } = firstToken;
        public int TokenCount { get; } = tokenCount;
    }

    /// <summary>The word after <c>#compiler</c>/<c>#pragma</c>: its token kind (<see cref="TokenKind.KdName"/> when it is no keyword) and span.</summary>
    public readonly record struct DirectiveWord(TokenKind Kind, TextSpan Span)
    {
        public bool IsMissing => Span.Length == 0;
    }

    /// <summary>
    /// One directive argument: a single token (INT, FLOAT, or a word such as <c>static</c>), or <c>INT:INT</c> when
    /// <see cref="Second"/> is set. <see cref="Kind"/> is the first token's kind.
    /// </summary>
    public readonly record struct DirectiveArg(TokenKind Kind, TextSpan First, TextSpan? Second)
    {
        public TextSpan Span => Second is { } s ? TextSpan.FromBounds(First.Start, s.End) : First;
    }
}
