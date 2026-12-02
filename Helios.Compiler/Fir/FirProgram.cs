using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    /// <summary>Initializer named by <c>param(init=...)</c>. The values are the encoding of the <c>param</c> op's <c>init</c> attribute.</summary>
    public enum ParamInit : byte
    {
        Zeros = 0,
        Ones = 1,
        XavierUniform = 2,
        XavierNormal = 3,
        KaimingUniform = 4,
        KaimingNormal = 5,
        Normal = 6,
        Uniform = 7,
    }

    /// <summary>A parameter of <c>init(...)</c>.</summary>
    public readonly record struct FirInitParam(NameId Name, TextSpan Span, ScalarTypeName Type);

    /// <summary>A <c>self.x = ...</c> member declared in <c>init</c>.</summary>
    public abstract class FirMember(NameId name, TextSpan span)
    {
        public NameId Name { get; } = name;
        public TextSpan Span { get; } = span;
    }

    /// <summary><c>self.x = scalar_expr</c>. <see cref="Value"/> is a <see cref="FirConst"/> when it does not depend on init parameters.</summary>
    public sealed class FirScalarMember(NameId name, TextSpan span, FirExpr value) : FirMember(name, span)
    {
        public FirExpr Value { get; } = value;
    }

    /// <summary><c>self.w: tensor[...] = param(init=...)</c>.</summary>
    public sealed class FirParamMember(NameId name, TextSpan span, FirTensorType type, ParamInit? init) : FirMember(name, span)
    {
        public FirTensorType Type { get; } = type;
        public ParamInit? Init { get; } = init;
    }

    /// <summary>
    /// <c>self.sub = Model(args)</c>. <see cref="Args"/> has one scalar expression per init parameter of
    /// <see cref="Model"/>, in that model's parameter order.
    /// </summary>
    public sealed class FirSubmodelMember(NameId name, TextSpan span, int model, ImmutableArray<FirExpr> args) : FirMember(name, span)
    {
        public int Model { get; } = model;
        public ImmutableArray<FirExpr> Args { get; } = args;
    }

    /// <summary>
    /// One resolved model definition, generic over its init parameters. Immutable once built: later stages keep
    /// their per-instance facts in side tables indexed by <see cref="FirExpr.Id"/>.
    /// </summary>
    public sealed class FirModel(
        int id,
        NameId name,
        SourceFileId file,
        ModelDecl decl,
        ImmutableArray<FirInitParam> initParams,
        ImmutableArray<FirMember> members,
        ImmutableArray<FirTensorParam> inputs,
        FirBlock forward,
        BackwardMode backwardMode,
        int? backwardLevel,
        FirBlock backward,
        int nodeCount)
    {
        /// <summary>Index in <see cref="FirProgram.Models"/>.</summary>
        public int Id { get; } = id;

        public NameId Name { get; } = name;
        public SourceFileId File { get; } = file;
        public ModelDecl Decl { get; } = decl;
        public ImmutableArray<FirInitParam> InitParams { get; } = initParams;
        public ImmutableArray<FirMember> Members { get; } = members;

        /// <summary>The <c>forward()</c> parameters.</summary>
        public ImmutableArray<FirTensorParam> Inputs { get; } = inputs;

        public FirBlock Forward { get; } = forward;
        public BackwardMode BackwardMode { get; } = backwardMode;

        /// <summary>N of <c>backward() = optimize_default(N)</c>.</summary>
        public int? BackwardLevel { get; } = backwardLevel;

        /// <summary>The custom <c>backward():</c> body; empty for the default modes.</summary>
        public FirBlock Backward { get; } = backward;

        /// <summary>Number of expression ids handed out in this model.</summary>
        public int NodeCount { get; } = nodeCount;

        public int MemberIndex(NameId name)
        {
            for (int i = 0; i < Members.Length; i++)
                if (Members[i].Name == name) return i;
            return -1;
        }
    }

    /// <summary>A <c>forward()</c> parameter and its declared type, when written.</summary>
    public readonly record struct FirTensorParam(NameId Name, TextSpan Span, FirTensorType? Type);

    /// <summary><c>name=N</c> (or the reserved <c>name=?</c>) of a <c>where</c> clause.</summary>
    public readonly record struct FirDimBinding(NameId Name, TextSpan Span, long? Value, bool IsSymbolic);

    /// <summary>A <c>run forward(...)</c> argument: the name the input gets.</summary>
    public readonly record struct FirInputLabel(NameId Name, TextSpan Span);

    public enum RunBackwardMode : byte { None, Default, Custom }

    /// <summary>
    /// The resolved <c>run</c> statement. <see cref="Args"/> has one folded value per init parameter of the run model,
    /// or null where it could not be folded (reported).
    /// </summary>
    public sealed class FirRun(
        int model,
        SourceFileId file,
        RunDecl decl,
        ImmutableArray<ScalarValue?> args,
        ImmutableArray<FirDimBinding> where,
        ImmutableArray<FirInputLabel> inputs,
        RunBackwardMode backward)
    {
        public int Model { get; } = model;
        public SourceFileId File { get; } = file;
        public RunDecl Decl { get; } = decl;
        public ImmutableArray<ScalarValue?> Args { get; } = args;
        public ImmutableArray<FirDimBinding> Where { get; } = where;
        public ImmutableArray<FirInputLabel> Inputs { get; } = inputs;
        public RunBackwardMode Backward { get; } = backward;
    }

    public enum TargetKind : byte { Unspecified, Cpu, Gpu }

    public enum MemoryMode : byte { Unspecified, Static }

    /// <summary>
    /// The project's <c>#compiler</c> settings. Only the settings this version supports are here; the others are
    /// rejected when resolved.
    /// </summary>
    public sealed record FirOptions(
        int OptimizeLevel,
        TargetKind Target,
        long? Seed,
        TokenKind SeedStrategy,
        bool Verify,
        bool Debug,
        bool Profile,
        MemoryMode Memory)
    {
        public static readonly FirOptions Default = new(0, TargetKind.Unspecified, null, TokenKind.KdError, false, false, false, MemoryMode.Unspecified);
    }

    /// <summary>The resolved project: every model once, the entry point, and the compiler settings.</summary>
    public sealed class FirProgram(ImmutableArray<FirModel> models, FirRun? run, FirOptions options, NameTable names)
    {
        /// <summary>Every model of the project, in compile order (a file's models after the files it includes).</summary>
        public ImmutableArray<FirModel> Models { get; } = models;

        public FirRun? Run { get; } = run;
        public FirOptions Options { get; } = options;
        public NameTable Names { get; } = names;
    }
}
