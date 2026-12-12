using System.Collections.Immutable;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Kir
{
    /// <summary>
    /// The scalar values of one model instance: its init arguments, and its scalar members evaluated on demand and
    /// cached. A path such as <c>self.sub.x</c> is followed into the environment of the submodel instance, which is
    /// made once per submodel member from the submodel's init arguments (and shared through the <see cref="KirCache"/>, if any).
    /// </summary>
    /// <remarks>
    /// Every failure is reported once, at the expression that failed, in the file of the model that owns it. A value
    /// that depends on a failed one evaluates to null without a second report.
    /// </remarks>
    public sealed class ScalarEnv
    {
        private enum State : byte { Pending, Busy, Done }

        private readonly FirProgram _program;
        private readonly DiagnosticBag _diags;
        private readonly ImmutableArray<ScalarValue?> _args;
        private readonly State[] _state;
        private readonly ScalarValue?[] _members;
        private readonly ScalarEnv?[] _children;
        private readonly KirCache? _cache;

        /// <param name="args">One value per init parameter of <paramref name="model"/>, already of the parameter's
        /// type; null where the argument could not be evaluated (already reported).</param>
        /// <param name="cache">Where submodel environments come from, so equal ones are shared; without one each
        /// submodel member gets its own.</param>
        public ScalarEnv(FirProgram program, FirModel model, ImmutableArray<ScalarValue?> args, DiagnosticBag diags, KirCache? cache = null)
        {
            if (args.Length != model.InitParams.Length)
                throw new ArgumentException($"model has {model.InitParams.Length} init parameters, got {args.Length} arguments", nameof(args));
            _program = program;
            _diags = diags;
            _cache = cache;
            _args = args;
            Model = model;
            _state = new State[model.Members.Length];
            _members = new ScalarValue?[model.Members.Length];
            _children = new ScalarEnv?[model.Members.Length];
        }

        public FirModel Model { get; }

        /// <summary>The init arguments, one per init parameter; null where one failed.</summary>
        public ImmutableArray<ScalarValue?> Args => _args;

        /// <summary>The value of init parameter <paramref name="index"/>, or null if it failed.</summary>
        public ScalarValue? Arg(int index) => _args[index];

        /// <summary>The value of a scalar expression of this model, or null (reported) when it cannot be folded.</summary>
        public ScalarValue? Eval(FirExpr e)
        {
            switch (e)
            {
                case FirConst c:
                    return c.Value;
                case FirInitParamRef p:
                    return _args[p.Index];
                case FirScalarMemberRef m:
                    return Path(m.Path);
                case FirScalarBinary b:
                {
                    var l = Eval(b.Left);
                    var r = Eval(b.Right);
                    if (l is null || r is null) return null;
                    var err = ScalarMath.Binary(b.Op, l.Value, r.Value, out var v);
                    if (err == FoldError.None) return v;
                    Report(ScalarMath.Code(err), b.Span, err == FoldError.InexactDivision
                        ? $"{l.Value} / {r.Value} is not a whole number" : null);
                    return null;
                }
                case FirScalarNeg n:
                {
                    var x = Eval(n.Operand);
                    if (x is null) return null;
                    var err = ScalarMath.Negate(x.Value, out var v);
                    if (err == FoldError.None) return v;
                    Report(ScalarMath.Code(err), n.Span);
                    return null;
                }
                case FirScalarCall call:
                {
                    var x = Eval(call.Arg);
                    if (x is null) return null;
                    var err = ScalarMath.Call(call.Func, x.Value, out var v);
                    if (err == FoldError.None) return v;
                    Report(ScalarMath.Code(err), call.Span);
                    return null;
                }
                case FirError:
                    return null; // reported by the resolver
                default:
                    throw new InvalidOperationException($"{e.GetType().Name} is not a scalar expression");
            }
        }

        /// <summary>The value of scalar member <paramref name="index"/> of this model, or null if it failed.</summary>
        public ScalarValue? Member(int index)
        {
            switch (_state[index])
            {
                case State.Done:
                    return _members[index];
                case State.Busy:
                    // Members may only use members declared before them, so the resolver rules this out.
                    throw new InvalidOperationException($"scalar member {index} depends on itself");
            }
            if (Model.Members[index] is not FirScalarMember s)
                throw new InvalidOperationException($"member {index} of model {Model.Id} is not a scalar");

            _state[index] = State.Busy;
            var v = Eval(s.Value);
            _members[index] = v;
            _state[index] = State.Done;
            return v;
        }

        /// <summary>
        /// The environment of the submodel held by member <paramref name="index"/>. Its arguments are evaluated here
        /// and converted to the types of the submodel's init parameters.
        /// </summary>
        public ScalarEnv Child(int index)
        {
            if (_children[index] is { } done) return done;
            if (Model.Members[index] is not FirSubmodelMember sub)
                throw new InvalidOperationException($"member {index} of model {Model.Id} is not a submodel");

            var model = _program.Models[sub.Model];
            var args = ImmutableArray.CreateBuilder<ScalarValue?>(sub.Args.Length);
            for (int i = 0; i < sub.Args.Length; i++)
            {
                var v = Eval(sub.Args[i]);
                args.Add(v is null ? null : ToParamType(model.InitParams[i], v.Value, sub.Args[i].Span));
            }
            var a = args.MoveToImmutable();
            var child = _cache?.Scalars(sub.Model, a) ?? new ScalarEnv(_program, model, a, _diags);
            _children[index] = child;
            return child;
        }

        private ScalarValue? Path(FirPath path)
        {
            var env = this;
            var steps = path.Steps;
            for (int i = 0; i < steps.Length - 1; i++)
                env = env.Child(steps[i].Member);
            return env.Member(steps[^1].Member);
        }

        /// <summary>
        /// An <c>int</c> init parameter takes only an int; a <c>float</c> one takes either and stores a float. The
        /// resolver checks constant arguments; this catches the ones that depend on init parameters.
        /// </summary>
        private ScalarValue? ToParamType(FirInitParam p, ScalarValue v, TextSpan span)
        {
            switch (p.Type)
            {
                case ScalarTypeName.Int when !v.IsInt:
                    Report("H-0400-0004", span, $"init parameter '{_program.Names[p.Name]}' is an int, got {v}");
                    return null;
                case ScalarTypeName.Float when v.IsInt:
                    return ScalarValue.OfFloat(v.Int);
                default:
                    return v;
            }
        }

        internal void Report(string code, TextSpan span, string? message = null) =>
            _diags.Report(code, new SourceLocation(Model.File, span), message);
    }
}
