using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    /// <summary>
    /// What a FIR expression denotes: a compile-time scalar or a runtime tensor. Submodels are never values; they
    /// appear only as the target of a call (<see cref="FirSubmodelCall"/>) or inside a <see cref="FirPath"/>.
    /// </summary>
    public enum FirClass : byte { Scalar, Tensor }

    /// <summary>
    /// A resolved, classified expression. <see cref="Id"/> is dense within its model (0 .. <see cref="FirModel.NodeCount"/>),
    /// so per-instance facts such as types live in arrays indexed by it rather than on the node. Spans are in the
    /// file of the owning model.
    /// </summary>
    public abstract class FirExpr(int id, TextSpan span)
    {
        public int Id { get; } = id;
        public TextSpan Span { get; } = span;
        public abstract FirClass Class { get; }
    }

    // ── Scalars ───────────────────────────────────────────────────────

    public abstract class FirScalar(int id, TextSpan span) : FirExpr(id, span)
    {
        public sealed override FirClass Class => FirClass.Scalar;
    }

    /// <summary>A folded scalar.</summary>
    public sealed class FirConst(int id, TextSpan span, ScalarValue value) : FirScalar(id, span)
    {
        public ScalarValue Value { get; } = value;
    }

    /// <summary>An <c>init</c> parameter of the owning model; its value is known per instantiation.</summary>
    public sealed class FirInitParamRef(int id, TextSpan span, int index) : FirScalar(id, span)
    {
        public int Index { get; } = index;
    }

    /// <summary>A scalar member, <c>self.x</c> (or <c>self.sub.x</c>), whose value depends on init parameters.</summary>
    public sealed class FirScalarMemberRef(int id, TextSpan span, FirPath path) : FirScalar(id, span)
    {
        public FirPath Path { get; } = path;
    }

    public sealed class FirScalarBinary(int id, TextSpan span, BinaryOp op, FirExpr left, FirExpr right) : FirScalar(id, span)
    {
        public BinaryOp Op { get; } = op;
        public FirExpr Left { get; } = left;
        public FirExpr Right { get; } = right;
    }

    public sealed class FirScalarNeg(int id, TextSpan span, FirExpr operand) : FirScalar(id, span)
    {
        public FirExpr Operand { get; } = operand;
    }

    public sealed class FirScalarCall(int id, TextSpan span, ScalarFunc func, FirExpr arg) : FirScalar(id, span)
    {
        public ScalarFunc Func { get; } = func;
        public FirExpr Arg { get; } = arg;
    }

    // ── Tensors ───────────────────────────────────────────────────────

    public abstract class FirTensor(int id, TextSpan span) : FirExpr(id, span)
    {
        public sealed override FirClass Class => FirClass.Tensor;
    }

    /// <summary>A <c>forward()</c> parameter.</summary>
    public sealed class FirInputRef(int id, TextSpan span, int index) : FirTensor(id, span)
    {
        public int Index { get; } = index;
    }

    /// <summary>A value defined by an assignment in the same block: an index into <see cref="FirBlock.Locals"/>.</summary>
    public sealed class FirLocalRef(int id, TextSpan span, int local) : FirTensor(id, span)
    {
        public int Local { get; } = local;
    }

    /// <summary>A param, <c>self.w</c> (or <c>self.sub.w</c>).</summary>
    public sealed class FirParamRef(int id, TextSpan span, FirPath path) : FirTensor(id, span)
    {
        public FirPath Path { get; } = path;
    }

    /// <summary>
    /// A call of an ISA op. <see cref="Inputs"/> are the operands in schema order, tensors or scalars (a scalar
    /// operand becomes a constant of the tensor's dtype later). <see cref="Attrs"/> are scalar-valued attributes.
    /// </summary>
    public sealed class FirOpCall(int id, TextSpan span, OpSchema op, ImmutableArray<FirExpr> inputs, ImmutableArray<FirAttr> attrs)
        : FirTensor(id, span)
    {
        public OpSchema Op { get; } = op;
        public ImmutableArray<FirExpr> Inputs { get; } = inputs;
        public ImmutableArray<FirAttr> Attrs { get; } = attrs;
    }

    /// <summary>
    /// One attribute of an op call. <see cref="Values"/> holds one scalar for a scalar attribute, or the elements of a
    /// <c>tuple(...)</c> for a list attribute.
    /// </summary>
    public sealed record FirAttr(AttrSpec Spec, ImmutableArray<FirExpr> Values, TextSpan Span);

    /// <summary><c>self.sub.forward(args)</c>: inlined per call site later.</summary>
    public sealed class FirSubmodelCall(int id, TextSpan span, FirPath path, ImmutableArray<FirExpr> args) : FirTensor(id, span)
    {
        public FirPath Path { get; } = path;
        public ImmutableArray<FirExpr> Args { get; } = args;
    }

    /// <summary><c>tuple(a, b, ...)</c>, only as a return value.</summary>
    /// <summary><c>target[index]</c>: output <see cref="Index"/> of a multi-output value.</summary>
    public sealed class FirIndex(int id, TextSpan span, FirExpr target, long index) : FirTensor(id, span)
    {
        public FirExpr Target { get; } = target;
        public long Index { get; } = index;
    }

    public sealed class FirTuple(int id, TextSpan span, ImmutableArray<FirExpr> elements) : FirTensor(id, span)
    {
        public ImmutableArray<FirExpr> Elements { get; } = elements;
    }

    /// <summary>Stands in for an expression that failed to resolve; already reported. Its class is a guess.</summary>
    public sealed class FirError(int id, TextSpan span, FirClass cls) : FirExpr(id, span)
    {
        public override FirClass Class { get; } = cls;
    }

    // ── Paths ─────────────────────────────────────────────────────────

    /// <summary>One <c>.member</c> step: the member's index in the members of model <see cref="Model"/>.</summary>
    public readonly record struct FirPathStep(int Model, int Member);

    /// <summary>
    /// A member reached from <c>self</c>: <c>self.a.b</c> is two steps, the first in the owning model, each later one
    /// in the submodel the previous step names.
    /// </summary>
    public sealed record FirPath(ImmutableArray<FirPathStep> Steps)
    {
        public FirPathStep Last => Steps[^1];
    }

    // ── Statements and blocks ─────────────────────────────────────────

    /// <summary>
    /// A statement. <see cref="OptLevel"/> is the level of the enclosing <c>#pragma optimize</c> region, or -1 outside
    /// any region.
    /// </summary>
    public abstract class FirStmt(TextSpan span, int optLevel)
    {
        public TextSpan Span { get; } = span;
        public int OptLevel { get; } = optLevel;
    }

    /// <summary>
    /// <c>name = value</c> or <c>a, b, ... = value</c>: defines <see cref="FirBlock.Locals"/>[<see cref="Locals"/>[i]].
    /// One local holds every output of the value; with several, local i holds output i. Reassigning a name defines a
    /// new local.
    /// </summary>
    public sealed class FirAssign(TextSpan span, int optLevel, ImmutableArray<int> locals, FirExpr value) : FirStmt(span, optLevel)
    {
        public ImmutableArray<int> Locals { get; } = locals;
        public FirExpr Value { get; } = value;
    }

    public sealed class FirReturn(TextSpan span, int optLevel, FirExpr value) : FirStmt(span, optLevel)
    {
        public FirExpr Value { get; } = value;
    }

    /// <summary>One SSA value of a block: the name written and where it was assigned.</summary>
    public readonly record struct FirLocal(NameId Name, TextSpan Span);

    public sealed class FirBlock(ImmutableArray<FirLocal> locals, ImmutableArray<FirStmt> stmts)
    {
        public ImmutableArray<FirLocal> Locals { get; } = locals;
        public ImmutableArray<FirStmt> Stmts { get; } = stmts;

        public static readonly FirBlock Empty = new([], []);
    }

    // ── Types ─────────────────────────────────────────────────────────

    /// <summary>One dimension of a declared shape.</summary>
    public abstract class FirDim(TextSpan span)
    {
        public TextSpan Span { get; } = span;
    }

    public sealed class FirConstDim(TextSpan span, long value) : FirDim(span)
    {
        public long Value { get; } = value;
    }

    /// <summary>A dim given by an init parameter of the owning model.</summary>
    public sealed class FirInitParamDim(TextSpan span, int index) : FirDim(span)
    {
        public int Index { get; } = index;
    }

    /// <summary>A dim given by a scalar member, <c>self.d_head</c>, declared before its use.</summary>
    public sealed class FirMemberDim(TextSpan span, int member) : FirDim(span)
    {
        public int Member { get; } = member;
    }

    /// <summary>A named execution dim such as <c>batch</c>, bound by <c>where</c> when the model is run.</summary>
    public sealed class FirNamedDim(TextSpan span, NameId name) : FirDim(span)
    {
        public NameId Name { get; } = name;
    }

    /// <summary>A declared dtype and shape. <see cref="Dtype"/> is null when the hint had no valid dtype (already reported).</summary>
    public sealed record FirTensorType(Dtype? Dtype, ImmutableArray<FirDim> Dims, TextSpan Span);
}
