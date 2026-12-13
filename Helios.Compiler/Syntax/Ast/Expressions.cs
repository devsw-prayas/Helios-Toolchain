using System.Collections.Immutable;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    /// <summary>
    /// One expression grammar for scalars and tensors alike. The parser never decides which an expression is;
    /// a later stage classifies it.
    /// </summary>
    public abstract class Expr : SyntaxNode
    {
        protected Expr(TextSpan span, int depth = 1) : base(span) => Depth = depth;

        /// <summary>Height of this expression tree: 1 for a leaf. The parser keeps it at or below its nesting limit.</summary>
        public int Depth { get; }

        internal static int MaxDepth(ImmutableArray<Expr> items)
        {
            int d = 0;
            foreach (var e in items) d = Math.Max(d, e.Depth);
            return d;
        }

        internal static int MaxDepth(ImmutableArray<Arg> args)
        {
            int d = 0;
            foreach (var a in args) d = Math.Max(d, a.Value.Depth);
            return d;
        }
    }

    /// <summary>Binary operators. <see cref="FloorDiv"/> (<c>//</c>) is scalar-only; a later stage rejects it on tensors.</summary>
    public enum BinaryOp : byte { Add, Sub, Mul, Div, MatMul, Pow, FloorDiv }

    public enum UnaryOp : byte { Neg }

    public sealed class NameExpr(Identifier name) : Expr(name.Span)
    {
        public Identifier Name { get; } = name;
    }

    /// <summary>The <c>self</c> keyword.</summary>
    public sealed class SelfExpr(TextSpan span) : Expr(span);

    /// <summary><c>Target.Member</c>. The member may be written as a keyword, e.g. <c>self.norm.forward</c>.</summary>
    public sealed class MemberExpr(Expr target, Identifier member, TextSpan span) : Expr(span, target.Depth + 1)
    {
        public Expr Target { get; } = target;
        public Identifier Member { get; } = member;
    }

    /// <summary><c>Callee(Args)</c>. Builtin ops, <c>param()</c> and submodel constructors are all calls here.</summary>
    public sealed class CallExpr(Expr callee, ImmutableArray<Arg> args, TextSpan span)
        : Expr(span, 1 + Math.Max(callee.Depth, MaxDepth(args)))
    {
        public Expr Callee { get; } = callee;
        public ImmutableArray<Arg> Args { get; } = args;
    }

    /// <summary>A call argument: positional (<see cref="Name"/> is null) or keyword <c>name=value</c>.</summary>
    public sealed class Arg(Identifier? name, Expr value, TextSpan span) : SyntaxNode(span)
    {
        public Identifier? Name { get; } = name;
        public Expr Value { get; } = value;
    }

    public sealed class BinaryExpr(BinaryOp op, Expr left, Expr right, TextSpan span) : Expr(span, 1 + Math.Max(left.Depth, right.Depth))
    {
        public BinaryOp Op { get; } = op;
        public Expr Left { get; } = left;
        public Expr Right { get; } = right;
    }

    public sealed class UnaryExpr(UnaryOp op, Expr operand, TextSpan span) : Expr(span, operand.Depth + 1)
    {
        public UnaryOp Op { get; } = op;
        public Expr Operand { get; } = operand;
    }

    /// <summary><c>Target[Index]</c>: one output of a multi-output value. The index is an INT literal.</summary>
    public sealed class IndexExpr(Expr target, IntLit index, TextSpan span) : Expr(span, target.Depth + 1)
    {
        public Expr Target { get; } = target;
        public IntLit Index { get; } = index;
    }

    /// <summary>An INT literal; its value is the span's text.</summary>
    public sealed class IntLit(TextSpan span) : Expr(span);

    /// <summary>A FLOAT literal (decimal, scientific or hex); its value is the span's text.</summary>
    public sealed class FloatLit(TextSpan span) : Expr(span);

    /// <summary><c>tuple(a, b, ...)</c>, only valid as a return value.</summary>
    public sealed class TupleExpr(ImmutableArray<Expr> elements, TextSpan span) : Expr(span, 1 + MaxDepth(elements))
    {
        public ImmutableArray<Expr> Elements { get; } = elements;
    }

    /// <summary>Stands in for an expression that failed to parse; an error was already reported.</summary>
    public sealed class ErrorExpr(TextSpan span) : Expr(span);
}
