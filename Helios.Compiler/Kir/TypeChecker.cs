using System.Collections.Immutable;
using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Kir
{
    /// <summary>
    /// Types the <c>forward()</c> body of a model instance: every op use goes through shape and dtype inference with its
    /// folded attributes, scalar operands become rank-0 constants of the tensor's dtype, and each submodel call
    /// instantiates the submodel with the named dims its argument shapes bind and types that instance in turn. The
    /// results go into the instance's type table.
    /// </summary>
    /// <remarks>
    /// Each problem is reported once, where it happens, in the file of the model that owns it. An expression that
    /// depends on a failed one stays untyped without a second report. A submodel instance is checked once however
    /// many calls share it. Custom <c>backward()</c> bodies are not typed here.
    /// </remarks>
    public sealed class TypeChecker
    {
        private readonly KirCache _cache;
        private readonly FirProgram _program;
        private readonly KirInstance _inst;
        private readonly ScalarEnv _env;
        private readonly ImmutableArray<TensorType>[] _locals;

        private readonly List<ImmutableArray<long>> _outShapes = [];
        private readonly List<Dtype> _outDtypes = [];

        private TypeChecker(KirCache cache, FirProgram program, KirInstance inst)
        {
            _cache = cache;
            _program = program;
            _inst = inst;
            _env = inst.Scalars;
            _locals = new ImmutableArray<TensorType>[inst.Model.Forward.Locals.Length];
        }

        /// <summary>Resolves and types the program's entry instance. Null when the program has no run.</summary>
        public static KirInstance? CheckProgram(FirProgram program, DiagnosticBag diags)
        {
            var cache = new KirCache(program, diags);
            var entry = cache.Entry();
            if (entry is not null) Check(cache, program, entry);
            return entry;
        }

        /// <summary>Types <paramref name="inst"/>'s <c>forward()</c>, unless that was already done.</summary>
        public static void Check(KirCache cache, FirProgram program, KirInstance inst)
        {
            switch (inst.State)
            {
                case KirInstance.CheckState.Done:
                    return;
                case KirInstance.CheckState.Busy:
                    throw new InvalidOperationException("submodel cycle; the resolver rules these out");
            }
            inst.State = KirInstance.CheckState.Busy;
            new TypeChecker(cache, program, inst).Body();
            inst.State = KirInstance.CheckState.Done;
        }

        private void Body()
        {
            foreach (var s in _inst.Model.Forward.Stmts)
            {
                switch (s)
                {
                    case FirAssign a:
                        Assign(a);
                        break;
                    case FirReturn r:
                        _inst.Result = Expr(r.Value);
                        return;
                }
            }
        }

        /// <summary>One local takes every output; several take one output each, and their count must match.</summary>
        private void Assign(FirAssign a)
        {
            var t = Expr(a.Value);
            if (a.Locals.Length == 1)
            {
                _locals[a.Locals[0]] = t;
                return;
            }
            if (t.IsDefault) return;
            if (t.Length != a.Locals.Length)
            {
                _env.Report("H-0600-0025", a.Value.Span,
                    $"{a.Locals.Length} names are assigned, but {Describe(a.Value) ?? "the value"} has {Outputs(t)}");
                return;
            }
            for (int i = 0; i < t.Length; i++) _locals[a.Locals[i]] = [t[i]];
        }

        // ── Expressions ───────────────────────────────────────────────

        /// <summary>The types of a tensor expression (one per output), recorded in the type table. Default when untyped.</summary>
        private ImmutableArray<TensorType> Expr(FirExpr e)
        {
            var t = e switch
            {
                FirInputRef i => One(_inst.Input(i.Index)),
                FirLocalRef l => _locals[l.Local],
                FirParamRef p => One(Param(p.Path)),
                FirOpCall c => Call(c),
                FirSubmodelCall c => SubmodelCall(c),
                FirTuple tu => Tuple(tu),
                FirIndex x => Index(x),
                FirError => default,
                _ => throw new InvalidOperationException($"{e.GetType().Name} is not a tensor expression"),
            };
            if (!t.IsDefault) _inst.SetTypes(e.Id, t);
            return t;
        }

        /// <summary>A value used as one tensor: an operand, an argument or a tuple element.</summary>
        private TensorType? Single(FirExpr e)
        {
            var t = Expr(e);
            if (t.IsDefault) return null;
            if (t.Length == 1) return t[0];
            _env.Report("H-0600-0023", e.Span, t.Length == 0
                ? $"{Describe(e) ?? "this value"} has no outputs"
                : $"{Describe(e) ?? "this value"} has {t.Length} outputs ({Join(t)}); only one tensor can be used here");
            return null;
        }

        private ImmutableArray<TensorType> Index(FirIndex x)
        {
            var t = Expr(x.Target);
            if (t.IsDefault) return default;
            if (x.Index < t.Length) return [t[(int)x.Index]];
            _env.Report("H-0600-0026", x.Span, $"output {x.Index} does not exist: {Describe(x.Target) ?? "the value"} has {Outputs(t)}");
            return default;
        }

        private static string Outputs(ImmutableArray<TensorType> t) => t.Length switch
        {
            0 => "no outputs",
            1 => $"1 output ({t[0]})",
            _ => $"{t.Length} outputs ({Join(t)})",
        };

        private static ImmutableArray<TensorType> One(TensorType? t) => t is { } x ? [x] : default;

        private TensorType? Param(FirPath path)
        {
            var env = _env;
            for (int i = 0; i < path.Steps.Length - 1; i++) env = env.Child(path.Steps[i].Member);
            return _cache.ParamType(env, path.Last.Member);
        }

        private ImmutableArray<TensorType> Tuple(FirTuple t)
        {
            var items = ImmutableArray.CreateBuilder<TensorType>(t.Elements.Length);
            bool ok = true;
            foreach (var e in t.Elements)
            {
                if (Single(e) is { } x) items.Add(x);
                else ok = false;
            }
            return ok ? items.MoveToImmutable() : default;
        }

        // ── Op calls ──────────────────────────────────────────────────

        private ImmutableArray<TensorType> Call(FirOpCall c)
        {
            var op = c.Op;
            int n = c.Inputs.Length;
            var types = new TensorType?[n];
            bool ok = true;

            // Tensors first: a scalar operand takes its dtype from them.
            for (int i = 0; i < n; i++)
                if (c.Inputs[i].Class == FirClass.Tensor)
                {
                    types[i] = Single(c.Inputs[i]);
                    ok &= types[i] is not null;
                }
            for (int i = 0; i < n; i++)
                if (c.Inputs[i].Class == FirClass.Scalar)
                {
                    types[i] = ok ? ScalarOperand(c, i, types) : null;
                    ok &= types[i] is not null;
                }

            var attrs = AttrFolder.Fold(c, _env);
            if (!ok || attrs is not { } a) return default;

            var shapes = new ImmutableArray<long>[n];
            var dtypes = new Dtype[n];
            for (int i = 0; i < n; i++)
            {
                shapes[i] = types[i]!.Value.Shape;
                dtypes[i] = types[i]!.Value.Dtype;
            }

            if (op.Shape is ShapeRule.Declared or ShapeRule.Unspecified)
                throw new InvalidOperationException($"{op.Name} has no shape rule, so it cannot be called");
            var err = ShapeInference.Infer(op, shapes, a, _outShapes);
            err ??= DtypeInference.Infer(op, dtypes, a, [], _outShapes.Count, _outDtypes, out _);
            if (err is not null)
            {
                ReportOpError(c, err, types);
                return default;
            }

            var result = ImmutableArray.CreateBuilder<TensorType>(_outShapes.Count);
            for (int i = 0; i < _outShapes.Count; i++) result.Add(new TensorType(_outDtypes[i], _outShapes[i]));
            return result.MoveToImmutable();
        }

        /// <summary>
        /// A scalar operand becomes a rank-0 constant. Its dtype follows the operand's role: an index is int64, an int
        /// takes the first int tensor's dtype (else int32), a bool is bool, a float takes the first float tensor's dtype
        /// (else float32), and any other role takes the dtype of the call's first data tensor (else its first tensor).
        /// </summary>
        private TensorType? ScalarOperand(FirOpCall c, int i, TensorType?[] types)
        {
            var e = c.Inputs[i];
            var role = c.Op.InputRoles.Length == 0 ? DtypeRole.Any : c.Op.InputRoles[Math.Min(i, c.Op.InputRoles.Length - 1)];
            Dtype? d = role switch
            {
                DtypeRole.Index => Dtype.Int64,
                DtypeRole.Bool => Dtype.Bool,
                DtypeRole.Int => FirstTensor(c, types, DtypeClassRegistry.IsInt) ?? Dtype.Int32,
                DtypeRole.Float => FirstTensor(c, types, DtypeClassRegistry.IsFloat) ?? Dtype.Float32,
                _ => FirstData(c, types) ?? FirstTensor(c, types, _ => true),
            };
            if (d is not { } dtype)
            {
                _env.Report("H-0600-0024", e.Span, $"{c.Op.Name} has no tensor operand, so this scalar has no dtype");
                return null;
            }

            if (_env.Eval(e) is not { } v) return null; // reported
            if (ScalarCast.Check(v, dtype) is { } why)
            {
                _env.Report("H-0600-0022", e.Span, why);
                return null;
            }
            var t = new TensorType(dtype, []);
            _inst.SetTypes(e.Id, [t]);
            return t;
        }

        private static Dtype? FirstData(FirOpCall c, TensorType?[] types)
        {
            var roles = c.Op.InputRoles;
            for (int i = 0; i < types.Length; i++)
            {
                var role = roles.Length == 0 ? DtypeRole.Any : roles[Math.Min(i, roles.Length - 1)];
                if (c.Inputs[i].Class == FirClass.Tensor && role == DtypeRole.Data && types[i] is { } t) return t.Dtype;
            }
            return null;
        }

        private static Dtype? FirstTensor(FirOpCall c, TensorType?[] types, Func<Dtype, bool> accept)
        {
            for (int i = 0; i < types.Length; i++)
                if (c.Inputs[i].Class == FirClass.Tensor && types[i] is { } t && accept(t.Dtype)) return t.Dtype;
            return null;
        }

        /// <summary>Reports at the operand or attribute at fault, naming the operand and its type when it has a name.</summary>
        private void ReportOpError(FirOpCall c, TypeCheckError err, TensorType?[] types)
        {
            var span = c.Span;
            string message = $"{c.Op.Name}: {err.Message}";
            if (err.Input >= 0 && err.Input < c.Inputs.Length)
            {
                var e = c.Inputs[err.Input];
                span = e.Span;
                if (Describe(e) is { } name) message = $"{c.Op.Name}: {name} is {types[err.Input]}; {err.Message}";
            }
            else if (err.Attr is { } attr)
            {
                foreach (var a in c.Attrs)
                    if (a.Spec.Name == attr) span = a.Span;
            }
            _env.Report(err.Code, span, message);
        }

        // ── Submodel calls ────────────────────────────────────────────

        /// <summary>
        /// Binds the submodel's named dims from the argument shapes, checks every argument against the submodel's
        /// <c>forward()</c> signature, then types that instance and returns what its <c>forward()</c> returns.
        /// </summary>
        private ImmutableArray<TensorType> SubmodelCall(FirSubmodelCall c)
        {
            var env = _env;
            foreach (var step in c.Path.Steps) env = env.Child(step.Member);
            var sub = env.Model;

            var args = new TensorType?[c.Args.Length];
            bool ok = true;
            for (int i = 0; i < c.Args.Length; i++)
            {
                args[i] = Single(c.Args[i]);
                ok &= args[i] is not null;
            }
            if (!ok || c.Args.Length != sub.Inputs.Length) return default; // arity was reported by the resolver

            var dims = new List<KirDim>();
            for (int i = 0; i < args.Length; i++)
                if (!Bind(sub, env, i, args[i]!.Value, c.Args[i], dims)) ok = false;
            if (!ok) return default;

            var inst = _cache.Instance(sub.Id, env.Args, dims.ToArray());
            _inst.SetCallee(c.Id, inst);
            Check(_cache, _program, inst);
            return inst.Result;
        }

        /// <summary>Matches one argument against the declared type of the submodel's input, binding its named dims.</summary>
        private bool Bind(FirModel sub, ScalarEnv env, int index, TensorType arg, FirExpr at, List<KirDim> dims)
        {
            var param = sub.Inputs[index];
            if (param.Type is not { } decl || decl.Dtype is not { } dtype) return false; // reported by the resolver

            var want = new long?[decl.Dims.Length];
            bool known = true;
            for (int i = 0; i < decl.Dims.Length; i++)
            {
                var d = decl.Dims[i];
                if (d is FirNamedDim nd)
                {
                    foreach (var b in dims)
                        if (b.Name == nd.Name) want[i] = b.Value;
                }
                else if ((want[i] = _cache.DimSize(env, d)) is null) known = false; // reported
            }
            if (!known) return false;

            string? why = null;
            if (arg.Dtype != dtype) why = $"its dtype is {DtypeRegistry.Name(arg.Dtype)}";
            else if (arg.Shape.Length != decl.Dims.Length) why = $"its rank is {arg.Shape.Length}";
            else
            {
                for (int i = 0; i < want.Length && why is null; i++)
                {
                    if (want[i] is { } w)
                    {
                        if (w != arg.Shape[i])
                            why = decl.Dims[i] is FirNamedDim nd
                                ? $"dim {i} is {arg.Shape[i]}, but '{_program.Names[nd.Name]}' is already {w}"
                                : $"dim {i} is {arg.Shape[i]}, not {w}";
                    }
                    else
                    {
                        // First use of a named dim: the argument binds it.
                        var nd = (FirNamedDim)decl.Dims[i];
                        dims.Add(new KirDim(nd.Name, arg.Shape[i]));
                        want[i] = arg.Shape[i];
                    }
                }
            }
            if (why is null) return true;

            _env.Report("H-0600-0011", at.Span,
                $"{_program.Names[sub.Name]}.forward() takes {_program.Names[param.Name]} as {Declared(decl, env, dims)}, " +
                $"got {(Describe(at) is { } name ? name + " " : "")}{arg}: {why}");
            return false;
        }

        /// <summary>A declared type with sized dims as numbers and named dims by name (with their size once bound).</summary>
        private string Declared(FirTensorType t, ScalarEnv env, List<KirDim> dims)
        {
            var sb = new StringBuilder(DtypeRegistry.Name(t.Dtype!.Value)).Append('[');
            for (int i = 0; i < t.Dims.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                if (t.Dims[i] is FirNamedDim nd)
                {
                    sb.Append(_program.Names[nd.Name]);
                    foreach (var b in dims)
                        if (b.Name == nd.Name) sb.Append('=').Append(b.Value);
                }
                else sb.Append(_cache.DimSize(env, t.Dims[i]));
            }
            return sb.Append(']').ToString();
        }

        // ── Text ──────────────────────────────────────────────────────

        /// <summary>How a named operand reads in a message: an input or local by name, a param as <c>self.path</c>.</summary>
        private string? Describe(FirExpr e)
        {
            var names = _program.Names;
            switch (e)
            {
                case FirInputRef i:
                    return $"'{names[_inst.Model.Inputs[i.Index].Name]}'";
                case FirLocalRef l:
                    return $"'{names[_inst.Model.Forward.Locals[l.Local].Name]}'";
                case FirParamRef p:
                {
                    var sb = new StringBuilder("'self");
                    foreach (var s in p.Path.Steps) sb.Append('.').Append(names[_program.Models[s.Model].Members[s.Member].Name]);
                    return sb.Append('\'').ToString();
                }
                default:
                    return null;
            }
        }

        private static string Join(ImmutableArray<TensorType> ts)
        {
            var sb = new StringBuilder();
            for (int i = 0; i < ts.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(ts[i]);
            }
            return sb.ToString();
        }
    }
}
