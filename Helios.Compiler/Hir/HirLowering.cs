using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Kir;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Lowers the typed entry instance of a program to one <see cref="HirGraph"/>. Every submodel call is inlined at
    /// its call site, so the graph is flat: no call instruction exists.
    /// </summary>
    /// <remarks>
    /// <list type="bullet">
    /// <item>The run's <c>forward()</c> inputs become <c>input</c> nodes, named by the run's labels.</item>
    /// <item>
    /// A param becomes one <c>param</c> node per member path from the entry model, named by that path
    /// (<c>attn.w_q</c>). Calling the same submodel member twice inlines two bodies that share its params (weight
    /// tying); two members of the same model type have separate params. <c>init=</c> becomes its <c>init</c> attribute.
    /// </item>
    /// <item>Each assignment is SSA renaming: a local is bound to the values of its expression, so nothing is copied.</item>
    /// <item>A scalar operand becomes a rank-0 <c>const</c> node of the dtype the type checker gave it.</item>
    /// <item>Attributes are folded per instance and stored in the attribute pool.</item>
    /// <item>
    /// Each node records the inlining scope (the member path of the body it came from), the <c>#pragma optimize</c>
    /// level around it (inherited from the call site when the inlined statement has none), and its source location.
    /// </item>
    /// </list>
    /// Custom <c>backward()</c> bodies are not lowered here; every node is a forward node.
    /// </remarks>
    public sealed class HirLowering
    {
        private readonly FirProgram _program;
        private readonly KirCache _cache;
        private readonly DiagnosticBag _diags;
        private readonly HirGraph _g = new();
        private readonly Dictionary<string, ValueId> _params = [];

        private HirLowering(FirProgram program, KirCache cache, DiagnosticBag diags)
        {
            _program = program;
            _cache = cache;
            _diags = diags;
        }

        /// <summary>The context of one inlined body.</summary>
        private sealed class Frame(KirInstance inst, string scope, ValueId[] args, int optLevel)
        {
            public KirInstance Inst { get; } = inst;
            public FirModel Model => Inst.Model;
            public ScalarEnv Env => Inst.Scalars;
            public string Scope { get; } = scope;
            public ValueId[] Args { get; } = args;
            public ValueId[][] Locals { get; } = new ValueId[inst.Model.Forward.Locals.Length][];
            public int OptLevel { get; set; } = optLevel;
            public int Inherited { get; } = optLevel;
        }

        /// <summary>
        /// Types the program and lowers it. Null when the program has no run, or when anything reported so far, or
        /// reported while typing or lowering, is an error.
        /// </summary>
        public static HirGraph? Lower(FirProgram program, DiagnosticBag diags)
        {
            if (diags.HasErrors) return null;
            var cache = new KirCache(program, diags);
            var entry = cache.Entry();
            if (entry is null) return null;
            TypeChecker.Check(cache, program, entry);
            if (diags.HasErrors) return null;
            return Lower(program, cache, entry, diags);
        }

        /// <summary>Lowers <paramref name="entry"/>, which must have been type-checked without errors.</summary>
        public static HirGraph? Lower(FirProgram program, KirCache cache, KirInstance entry, DiagnosticBag diags)
        {
            int errors = diags.ErrorCount;
            var l = new HirLowering(program, cache, diags);
            var g = l._g;

            var model = entry.Model;
            var inputs = new ValueId[model.Inputs.Length];
            var labels = program.Run is { } run && run.Model == model.Id && run.Inputs.Length == inputs.Length ? run.Inputs : default;
            for (int i = 0; i < inputs.Length; i++)
            {
                var t = entry.Input(i) ?? throw Untyped($"input {i}");
                var p = model.Inputs[i];
                var node = g.AddNode(OpSchemaRegistry.Schemas["input"], [], [l.Type(t)], HirAttrPool.None,
                    new HirNodeInfo("", -1, new SourceLocation(model.File, p.Span)));
                inputs[i] = g.Result(node);
                g.SetName(inputs[i], program.Names[labels.IsDefault ? p.Name : labels[i].Name]);
            }

            foreach (var v in l.Body(new Frame(entry, "", inputs, -1))) g.AddOutput(v);
            return diags.ErrorCount > errors ? null : g;
        }

        // ── Bodies ────────────────────────────────────────────────────

        private ValueId[] Body(Frame f)
        {
            foreach (var s in f.Model.Forward.Stmts)
            {
                f.OptLevel = s.OptLevel >= 0 ? s.OptLevel : f.Inherited;
                switch (s)
                {
                    case FirAssign a:
                    {
                        var values = Expr(f, a.Value);
                        if (a.Locals.Length == 1) f.Locals[a.Locals[0]] = values;
                        else for (int i = 0; i < a.Locals.Length; i++) f.Locals[a.Locals[i]] = [values[i]];
                        break;
                    }
                    case FirReturn r:
                        return Expr(f, r.Value);
                }
            }
            throw new InvalidOperationException($"{_program.Names[f.Model.Name]}.forward() has no return; the resolver rules this out");
        }

        // ── Expressions ───────────────────────────────────────────────

        /// <summary>The values of a tensor expression, one per output.</summary>
        private ValueId[] Expr(Frame f, FirExpr e) => e switch
        {
            FirInputRef i => [f.Args[i.Index]],
            FirLocalRef l => f.Locals[l.Local] ?? throw Untyped($"local {l.Local}"),
            FirParamRef p => [Param(f, p)],
            FirOpCall c => Call(f, c),
            FirSubmodelCall c => SubmodelCall(f, c),
            FirTuple t => Tuple(f, t),
            FirIndex x => [Expr(f, x.Target)[x.Index]],
            _ => throw new InvalidOperationException($"{e.GetType().Name} cannot be lowered; the type checker reports it"),
        };

        private ValueId Single(Frame f, FirExpr e)
        {
            var v = Expr(f, e);
            return v.Length == 1 ? v[0] : throw new InvalidOperationException($"expected one value, got {v.Length}; the type checker reports this");
        }

        private ValueId[] Tuple(Frame f, FirTuple t)
        {
            var values = new ValueId[t.Elements.Length];
            for (int i = 0; i < values.Length; i++) values[i] = Single(f, t.Elements[i]);
            return values;
        }

        private ValueId[] Call(Frame f, FirOpCall c)
        {
            var operands = new ValueId[c.Inputs.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                var x = c.Inputs[i];
                if (x.Class == FirClass.Scalar)
                {
                    var t = One(f.Inst.Types(x.Id), x);
                    var v = f.Env.Eval(x) ?? throw Untyped("a scalar operand");
                    operands[i] = _g.AddConst(v, Type(t), Info(f, x.Span));
                }
                else operands[i] = Single(f, x);
            }

            var attrs = AttrFolder.Fold(c, f.Env) ?? throw Untyped($"the attributes of {c.Op.Name}");
            if (!_g.Attrs.TryAdd(attrs, out uint offset, out int bad))
            {
                var spec = c.Op.Attrs[bad];
                var span = c.Span;
                foreach (var a in c.Attrs)
                    if (a.Spec == spec) span = a.Span;
                _diags.Report("H-0600-0020", new SourceLocation(f.Model.File, span),
                    $"{c.Op.Name}: {spec.Name} has more than {HirAttrPool.MaxElements} elements");
                offset = HirAttrPool.None;
            }

            var types = f.Inst.Types(c.Id);
            if (types.IsDefault) throw Untyped(c.Op.Name);
            var results = new HirType[types.Length];
            for (int i = 0; i < results.Length; i++) results[i] = Type(types[i]);

            var node = _g.AddNode(c.Op, operands, results, offset, Info(f, c.Span));
            var values = new ValueId[results.Length];
            for (int i = 0; i < values.Length; i++) values[i] = _g.Result(node, i);
            return values;
        }

        private ValueId[] SubmodelCall(Frame f, FirSubmodelCall c)
        {
            var callee = f.Inst.Callee(c.Id) ?? throw Untyped("a submodel call");
            var args = new ValueId[c.Args.Length];
            for (int i = 0; i < args.Length; i++) args[i] = Single(f, c.Args[i]);
            return Body(new Frame(callee, Join(f.Scope, c.Path, c.Path.Steps.Length), args, f.OptLevel));
        }

        /// <summary>One <c>param</c> node per member path from the entry model, made at its first use.</summary>
        private ValueId Param(Frame f, FirParamRef p)
        {
            var steps = p.Path.Steps;
            var name = Join(f.Scope, p.Path, steps.Length);
            if (_params.TryGetValue(name, out var v)) return v;

            var env = f.Env;
            for (int i = 0; i < steps.Length - 1; i++) env = env.Child(steps[i].Member);
            var last = p.Path.Last;
            var t = _cache.ParamType(env, last.Member) ?? throw Untyped($"param {name}");
            var owner = _program.Models[last.Model];
            var member = (FirParamMember)owner.Members[last.Member];
            var op = OpSchemaRegistry.Schemas["param"];
            uint attrs = HirAttrPool.None;
            if (member.Init is { } init)
            {
                var written = new AttrValue?[op.Attrs.Length];
                written[Array.FindIndex(op.Attrs, a => a.Name == "init")] = AttrValue.Int((long)init);
                _g.Attrs.TryAdd(new OpAttrs(op, written), out attrs, out _);
            }
            var node = _g.AddNode(op, [], [Type(t)], attrs,
                new HirNodeInfo(Join(f.Scope, p.Path, steps.Length - 1), -1, new SourceLocation(owner.File, member.Span)));
            v = _g.Result(node);
            _g.SetName(v, name);
            _params[name] = v;
            return v;
        }

        // ── Helpers ───────────────────────────────────────────────────

        private HirType Type(TensorType t) => _g.Type(t.Dtype, t.Shape.AsSpan());

        private static HirNodeInfo Info(Frame f, TextSpan span) =>
            new(f.Scope, f.OptLevel, new SourceLocation(f.Model.File, span), BackwardLevel: f.Model.BackwardLevel ?? -1);

        private static TensorType One(System.Collections.Immutable.ImmutableArray<TensorType> types, FirExpr e) =>
            !types.IsDefault && types.Length == 1 ? types[0] : throw Untyped($"expression {e.Id}");

        /// <summary><paramref name="scope"/> followed by the member names of the first <paramref name="count"/> steps of <paramref name="path"/>.</summary>
        private string Join(string scope, FirPath path, int count)
        {
            var sb = new StringBuilder(scope);
            for (int i = 0; i < count; i++)
            {
                var step = path.Steps[i];
                if (sb.Length > 0) sb.Append('.');
                sb.Append(_program.Names[_program.Models[step.Model].Members[step.Member].Name]);
            }
            return sb.ToString();
        }

        private static InvalidOperationException Untyped(string what) =>
            new($"{what} has no type; lowering needs a program that type-checked without errors");
    }
}
