using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    /// <summary>One parsed <c>.hds</c> file.</summary>
    public sealed class CompilationUnit(
        SourceFileId file,
        ImmutableArray<DirectiveStmt> directives,
        ImmutableArray<IncludeDecl> includes,
        ImmutableArray<ModelDecl> models,
        RunDecl? run,
        TextSpan span) : SyntaxNode(span)
    {
        public SourceFileId File { get; } = file;

        /// <summary>Top-level directive lines, in source order. Their placement rules are checked by a later stage.</summary>
        public ImmutableArray<DirectiveStmt> Directives { get; } = directives;

        public ImmutableArray<IncludeDecl> Includes { get; } = includes;
        public ImmutableArray<ModelDecl> Models { get; } = models;
        public RunDecl? Run { get; } = run;
    }

    /// <summary><c>include "path"</c>. <see cref="Path"/> is the span of the text between the quotes.</summary>
    public sealed class IncludeDecl(TextSpan path, TextSpan span) : SyntaxNode(span)
    {
        public TextSpan Path { get; } = path;
    }

    /// <summary>
    /// <c>model Name:</c> with its three operations. Any of them is null when missing from the source (already
    /// reported), so later stages can still look at the rest.
    /// </summary>
    public sealed class ModelDecl(Identifier name, InitBlock? init, ForwardBlock? forward, BackwardBlock? backward, TextSpan span)
        : SyntaxNode(span)
    {
        public Identifier Name { get; } = name;
        public InitBlock? Init { get; } = init;
        public ForwardBlock? Forward { get; } = forward;
        public BackwardBlock? Backward { get; } = backward;
    }

    public enum ScalarTypeName : byte { None, Int, Float }

    /// <summary><c>name</c> or <c>name: int|float</c> in <c>init(...)</c>.</summary>
    public sealed class ScalarParam(Identifier name, ScalarTypeName type, TextSpan span) : SyntaxNode(span)
    {
        public Identifier Name { get; } = name;
        public ScalarTypeName Type { get; } = type;
    }

    /// <summary><c>name</c> or <c>name: tensor[...]</c> in <c>forward(...)</c>.</summary>
    public sealed class TensorParam(Identifier name, TypeHint? hint, TextSpan span) : SyntaxNode(span)
    {
        public Identifier Name { get; } = name;
        public TypeHint? Hint { get; } = hint;
    }

    /// <summary><c>tensor[DTYPE, (dim, ...)]</c>. <see cref="Dtype"/> is the dtype keyword's token kind.</summary>
    public sealed class TypeHint(TokenKind dtype, ImmutableArray<Dim> dims, TextSpan span) : SyntaxNode(span)
    {
        public TokenKind Dtype { get; } = dtype;
        public ImmutableArray<Dim> Dims { get; } = dims;
    }

    public abstract class Dim : SyntaxNode
    {
        protected Dim(TextSpan span) : base(span) { }
    }

    /// <summary>A named dimension such as <c>batch</c>.</summary>
    public sealed class NameDim(Identifier name) : Dim(name.Span)
    {
        public Identifier Name { get; } = name;
    }

    /// <summary>A fixed dimension such as <c>512</c>; the value is the span's text.</summary>
    public sealed class IntDim(TextSpan span) : Dim(span);

    /// <summary>A dimension taken from an init scalar, <c>self.d_head</c>.</summary>
    public sealed class SelfDim(Identifier name, TextSpan span) : Dim(span)
    {
        public Identifier Name { get; } = name;
    }

    public sealed class InitBlock(ImmutableArray<ScalarParam> parameters, ImmutableArray<Stmt> stmts, TextSpan span) : SyntaxNode(span)
    {
        public ImmutableArray<ScalarParam> Params { get; } = parameters;
        public ImmutableArray<Stmt> Stmts { get; } = stmts;
    }

    public sealed class ForwardBlock(ImmutableArray<TensorParam> parameters, ImmutableArray<Stmt> stmts, TextSpan span) : SyntaxNode(span)
    {
        public ImmutableArray<TensorParam> Params { get; } = parameters;
        public ImmutableArray<Stmt> Stmts { get; } = stmts;
    }

    public enum BackwardMode : byte { Custom, Default, OptimizeDefault }

    /// <summary>
    /// <c>backward() = default</c>, <c>backward() = optimize_default(N)</c> (both with no statements), or a
    /// <c>backward():</c> body. <see cref="Level"/> is the span of N for <see cref="BackwardMode.OptimizeDefault"/>.
    /// </summary>
    public sealed class BackwardBlock(BackwardMode mode, TextSpan? level, ImmutableArray<Stmt> stmts, TextSpan span) : SyntaxNode(span)
    {
        public BackwardMode Mode { get; } = mode;
        public TextSpan? Level { get; } = level;
        public bool IsDefault => Mode != BackwardMode.Custom;
        public ImmutableArray<Stmt> Stmts { get; } = stmts;
    }

    /// <summary>
    /// <c>run Model(args) where dim=N, ...:</c> with its <c>forward(...)</c> line and optional <c>backward()</c> line.
    /// The forward arguments are input labels; the resolver checks that each is a plain name.
    /// </summary>
    public sealed class RunDecl(
        Identifier model,
        ImmutableArray<Arg> args,
        ImmutableArray<DimBinding> where,
        ImmutableArray<Expr> forwardArgs,
        RunBackward? backward,
        TextSpan span) : SyntaxNode(span)
    {
        public Identifier Model { get; } = model;
        public ImmutableArray<Arg> Args { get; } = args;
        public ImmutableArray<DimBinding> Where { get; } = where;
        public ImmutableArray<Expr> ForwardArgs { get; } = forwardArgs;
        public RunBackward? Backward { get; } = backward;
    }

    /// <summary>
    /// <c>name=N</c> in a <c>where</c> clause. <see cref="Value"/> is the span of N, or null for the reserved
    /// symbolic form <c>name=?</c> (<see cref="IsSymbolic"/>) or when the value failed to parse.
    /// </summary>
    public sealed class DimBinding(Identifier name, TextSpan? value, bool isSymbolic, TextSpan span) : SyntaxNode(span)
    {
        public Identifier Name { get; } = name;
        public TextSpan? Value { get; } = value;
        public bool IsSymbolic { get; } = isSymbolic;
    }

    /// <summary><c>backward() = default</c> or <c>backward()</c> inside <c>run</c>.</summary>
    public sealed class RunBackward(bool isDefault, TextSpan span) : SyntaxNode(span)
    {
        public bool IsDefault { get; } = isDefault;
    }
}
