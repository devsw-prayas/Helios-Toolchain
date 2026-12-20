using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    public sealed partial class Resolver
    {
        /// <summary>Where an expression is being resolved; decides which names are visible and which ops are legal.</summary>
        private enum BlockKind : byte { Init, Signature, Forward, Backward, Run }

        // ── Per-model scope ───────────────────────────────────────────

        private ModelInfo _model = null!;
        private SourceFileId _file;
        private string _src = "";
        private BlockKind _block;
        private int _nextId;

        /// <summary>Resolved members so far; in <c>init</c>, only those declared before the current statement.</summary>
        private readonly List<FirMember> _members = [];

        private readonly Dictionary<NameId, int> _inputs = [];
        private readonly Dictionary<NameId, int> _localNames = [];
        private readonly List<FirLocal> _locals = [];

        /// <summary>[model][member]: read by some forward() or backward(), directly or through a submodel path.</summary>
        private bool[][] _used = [];

        private void BeginScope(ModelInfo model, SourceFileId file, BlockKind block)
        {
            _model = model;
            _file = file;
            _src = _project[file].Text.Text;
            _block = block;
            _nextId = 0;
            _members.Clear();
            _inputs.Clear();
            _localNames.Clear();
            _locals.Clear();
        }

        /// <summary>Warns about params and submodels no forward() or backward() reads.</summary>
        private void ReportUnused()
        {
            foreach (var m in _models)
            {
                for (int i = 0; i < m.Members.Count; i++)
                {
                    if (_used[m.Id][i]) continue;
                    var s = m.Members[i].Stmt;
                    if (m.Members[i].Kind == MemberKind.Param)
                        Report(m.File.Id, "W-0300-0001", s.Target.Span, $"param 'self.{Text(s.Target)}' is never used");
                    else if (m.Members[i].Kind == MemberKind.Submodel)
                        Report(m.File.Id, "W-0300-0002", s.Target.Span, $"submodel 'self.{Text(s.Target)}' is never used");
                }
            }
        }

        private int NextId() => _nextId++;

        // ── Model ─────────────────────────────────────────────────────

        private FirModel ResolveModel(ModelInfo m)
        {
            BeginScope(m, m.File.Id, BlockKind.Init);
            var decl = m.Decl;

            foreach (var s in decl.Init?.Stmts ?? [])
                if (s is DirectiveStmt d) Report("H-0200-0043", d.Span, "directives are not allowed in init()");
            foreach (var info in m.Members) _members.Add(ResolveMember(info));

            _block = BlockKind.Signature;
            var inputs = ImmutableArray.CreateBuilder<FirTensorParam>();
            foreach (var p in decl.Forward?.Params ?? [])
            {
                if (_inputs.ContainsKey(p.Name.Name))
                {
                    Report("H-0300-0005", p.Name.Span, $"forward parameter '{Text(p.Name)}' is declared twice");
                    continue;
                }
                _inputs[p.Name.Name] = inputs.Count;
                if (p.Hint is null) Report("H-0300-0067", p.Name.Span, $"forward parameter '{Text(p.Name)}' has no type hint");
                inputs.Add(new FirTensorParam(p.Name.Name, p.Name.Span, p.Hint is null ? null : ResolveType(p.Hint, forParam: false)));
            }

            _block = BlockKind.Forward;
            var forward = decl.Forward is { } f ? ResolveBlock(f.Stmts, f.Span) : FirBlock.Empty;
            bool forwardHasRegion = _sawRegion;

            var mode = decl.Backward?.Mode ?? BackwardMode.Default;
            int? level = null;
            var backward = FirBlock.Empty;
            if (decl.Backward is { } b)
            {
                if (b.Mode == BackwardMode.OptimizeDefault && b.Level is { } l) level = CheckLevel(l, "H-0300-0019");
                if (b.Mode == BackwardMode.Custom)
                {
                    Report("H-0300-0075", b.Span, $"model '{Text(decl.Name)}' has a custom backward() body, which is not supported in this version");
                    _block = BlockKind.Backward;
                    _localNames.Clear();
                    _locals.Clear();
                    backward = ResolveBlock(b.Stmts, b.Span);
                }
                else if (b.Mode == BackwardMode.Default && forwardHasRegion)
                    Report("W-0300-0003", b.Span);
            }

            return new FirModel(m.Id, decl.Name.Name, m.File.Id, decl, m.InitParams, [.. _members], inputs.ToImmutable(),
                                forward, mode, level, backward, _nextId);
        }

        // ── init members ──────────────────────────────────────────────

        private FirMember ResolveMember(MemberInfo info)
        {
            var s = info.Stmt;
            var name = s.Target.Name;
            switch (info.Kind)
            {
                case MemberKind.Param:
                {
                    var call = (CallExpr)s.Value;
                    ParamInit? init = null;
                    foreach (var a in call.Args)
                    {
                        if (a.Name is not { } kw || kw.Name != _init)
                        {
                            Report("H-0300-0049", a.Span, a.Name is { } k
                                ? $"param() has no argument '{Text(k)}'; only init= is recognised"
                                : "param() takes no positional arguments; only init= is recognised");
                            continue;
                        }
                        if (a.Value is NameExpr n && _initializers.TryGetValue(n.Name.Name, out var i)) init = i;
                        else Report("H-0300-0050", a.Value.Span);
                    }
                    if (s.Annotation is null)
                    {
                        Report("H-0300-0047", s.Target.Span, $"param 'self.{Text(s.Target)}' has no type annotation");
                        return new FirParamMember(name, s.Target.Span, new FirTensorType(null, [], s.Target.Span), init);
                    }
                    return new FirParamMember(name, s.Target.Span, ResolveType(s.Annotation, forParam: true), init);
                }

                case MemberKind.Submodel:
                {
                    if (s.Annotation is not null) Report("H-0300-0048", s.Annotation.Span, "a submodel takes no type annotation");
                    var call = (CallExpr)s.Value;
                    var target = _models[info.Target];
                    return new FirSubmodelMember(name, s.Target.Span, info.Target, MatchInitArgs(target, call.Args, call.Span));
                }

                default:
                {
                    var value = Scalar(s.Value);
                    // a broken value (e.g. a misplaced param()) is reported already; the annotation adds nothing
                    if (s.Annotation is not null && value is not FirError)
                        Report("H-0300-0048", s.Annotation.Span, "only a param() member takes a type annotation");
                    return new FirScalarMember(name, s.Target.Span, value);
                }
            }
        }

        /// <summary>
        /// Matches call arguments to the init parameters of <paramref name="target"/>: positional ones in order, then
        /// keyword ones by name. Returns one scalar expression per parameter (a <see cref="FirError"/> where one is missing).
        /// </summary>
        private ImmutableArray<FirExpr> MatchInitArgs(ModelInfo target, ImmutableArray<Arg> args, TextSpan callSpan)
        {
            var ps = target.InitParams;
            var result = new FirExpr?[ps.Length];
            var modelName = _names[target.Decl.Name.Name];
            int positional = 0;
            foreach (var a in args)
            {
                int index;
                if (a.Name is { } kw)
                {
                    index = -1;
                    for (int i = 0; i < ps.Length; i++)
                        if (ps[i].Name == kw.Name) { index = i; break; }
                    if (index < 0)
                    {
                        Report("H-0300-0057", kw.Span, $"{modelName} has no init parameter '{Text(kw)}'");
                        continue;
                    }
                }
                else
                {
                    index = positional++;
                    if (index >= ps.Length)
                    {
                        Report("H-0300-0057", a.Span, $"{modelName} takes {ps.Length} init argument(s)");
                        continue;
                    }
                }
                if (result[index] is not null)
                {
                    Report("H-0300-0057", a.Span, $"init parameter '{_names[ps[index].Name]}' of {modelName} is given twice");
                    continue;
                }
                var value = Scalar(a.Value);
                if (value is FirConst c)
                {
                    if (CheckInitArgType(ps[index], c) is not { } typed) value = new FirError(c.Id, c.Span, FirClass.Scalar);
                    else if (!typed.Equals(c.Value)) value = new FirConst(c.Id, c.Span, typed);
                }
                result[index] = value;
            }

            var built = ImmutableArray.CreateBuilder<FirExpr>(ps.Length);
            for (int i = 0; i < ps.Length; i++)
            {
                if (result[i] is null)
                    Report("H-0300-0057", callSpan, $"missing init argument '{_names[ps[i].Name]}' for {modelName}");
                built.Add(result[i] ?? new FirError(NextId(), callSpan, FirClass.Scalar));
            }
            return built.MoveToImmutable();
        }

        // ── Declared types ────────────────────────────────────────────

        /// <summary>
        /// A <c>tensor[dtype, (dims)]</c>. A NAME dim is an init parameter when one has that name, else a named
        /// execution dim. A <c>self.x</c> dim is a scalar member declared earlier. Constant dims must be positive integers.
        /// A param's shape may not use named execution dims (<paramref name="forParam"/>): weights never depend on them.
        /// </summary>
        private FirTensorType ResolveType(TypeHint h, bool forParam)
        {
            var dims = ImmutableArray.CreateBuilder<FirDim>(h.Dims.Length);
            foreach (var d in h.Dims)
            {
                switch (d)
                {
                    case IntDim i:
                        if (!Literals.TryInt(Slice(i.Span), out long v)) Report("H-0400-0002", i.Span, "dimension does not fit in 64 bits");
                        else if (v <= 0) Report("H-0400-0008", i.Span, $"dimension {v} is not positive");
                        dims.Add(new FirConstDim(i.Span, v));
                        break;
                    case NameDim n:
                    {
                        int p = InitParamIndex(n.Name.Name);
                        if (p < 0 && forParam)
                            Report("H-0300-0068", n.Span, $"'{Text(n.Name)}' is not an init parameter, so it cannot size a param");
                        dims.Add(p >= 0 ? new FirInitParamDim(n.Span, p) : new FirNamedDim(n.Span, n.Name.Name));
                        break;
                    }
                    case SelfDim s:
                        dims.Add(SelfDim(s));
                        break;
                }
            }
            Dtype? dtype = DtypeRegistry.TryFromToken(h.Dtype, out var dt) ? dt : null;
            return new FirTensorType(dtype, dims.MoveToImmutable(), h.Span);
        }

        private FirDim SelfDim(SelfDim s)
        {
            if (!_model.MemberIndex.TryGetValue(s.Name.Name, out int index) || index >= _members.Count)
            {
                Report("H-0300-0001", s.Span, index >= _members.Count && _model.MemberIndex.ContainsKey(s.Name.Name)
                    ? $"'self.{Text(s.Name)}' is used before it is declared"
                    : $"model {_names[_model.Decl.Name.Name]} has no member '{Text(s.Name)}'");
                return new FirConstDim(s.Span, 1);
            }
            if (_members[index] is not FirScalarMember sm)
            {
                Report("H-0300-0056", s.Span, $"'self.{Text(s.Name)}' is not a scalar and cannot size a dimension");
                return new FirConstDim(s.Span, 1);
            }
            if (sm.Value is FirConst c)
            {
                if (!c.Value.IsInt || c.Value.Int <= 0)
                {
                    Report("H-0400-0008", s.Span, $"'self.{Text(s.Name)}' is {c.Value}, not a positive integer");
                    return new FirConstDim(s.Span, 1);
                }
                return new FirConstDim(s.Span, c.Value.Int);
            }
            return new FirMemberDim(s.Span, index);
        }

        private int InitParamIndex(NameId name)
        {
            var ps = _model.InitParams;
            for (int i = 0; i < ps.Length; i++)
                if (ps[i].Name == name) return i;
            return -1;
        }

        /// <summary>An optimization level literal: 0..4 (else H-0200-0025) and at least the project floor (else <paramref name="belowFloor"/>).</summary>
        private int? CheckLevel(TextSpan span, string belowFloor)
        {
            if (!Literals.TryInt(Slice(span), out long v) || v > 4)
            {
                Report("H-0200-0025", span);
                return null;
            }
            if (v < _options.OptimizeLevel)
            {
                Report(belowFloor, span, $"level {v} is below the #compiler optimize floor of {_options.OptimizeLevel}");
                return null;
            }
            return (int)v;
        }
    }
}
