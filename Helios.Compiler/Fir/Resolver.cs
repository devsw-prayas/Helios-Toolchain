using System.Collections.Immutable;
using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Project;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    /// <summary>
    /// Turns a parsed project into FIR: every name bound, every expression classified as scalar or tensor, scalars
    /// folded where they do not depend on init parameters, block rules and directives checked. FIR stays generic over
    /// init parameters; binding them, and dtypes and shapes, come later. Like the parser, the resolver reports and keeps
    /// going; a FIR built from a project with errors is only good for further diagnostics.
    /// </summary>
    public sealed partial class Resolver
    {
        private readonly ParsedProject _project;
        private readonly NameTable _names;
        private readonly DiagnosticBag _diags;

        private readonly List<ModelInfo> _models = [];
        private readonly Dictionary<NameId, int> _modelIds = [];

        private FirOptions _options = FirOptions.Default;
        private bool _usesRandom;

        // Names compared by id.
        private readonly NameId _param, _forward, _init;
        private readonly Dictionary<NameId, ScalarFunc> _scalarFuncs = [];
        private readonly Dictionary<NameId, ParamInit> _initializers = [];

        private Resolver(ParsedProject project)
        {
            _project = project;
            _names = project.Names;
            _diags = project.Diagnostics;
            _param = _names.Intern("param");
            _forward = _names.Intern("forward");
            _init = _names.Intern("init");
            foreach (var (name, f) in new[] { ("sqrt", ScalarFunc.Sqrt), ("log", ScalarFunc.Log), ("exp", ScalarFunc.Exp),
                                              ("abs", ScalarFunc.Abs), ("floor", ScalarFunc.Floor), ("ceil", ScalarFunc.Ceil) })
                _scalarFuncs[_names.Intern(name)] = f;
            foreach (var (name, i) in new[] { ("zeros", ParamInit.Zeros), ("ones", ParamInit.Ones),
                                              ("xavier_uniform", ParamInit.XavierUniform), ("xavier_normal", ParamInit.XavierNormal),
                                              ("kaiming_uniform", ParamInit.KaimingUniform), ("kaiming_normal", ParamInit.KaimingNormal),
                                              ("normal", ParamInit.Normal), ("uniform", ParamInit.Uniform) })
                _initializers[_names.Intern(name)] = i;
        }

        /// <summary>Resolves the whole project. Problems go to the project's diagnostic bag.</summary>
        public static FirProgram Resolve(ParsedProject project) => new Resolver(project).Run();

        private enum MemberKind : byte { Scalar, Param, Submodel }

        /// <summary>A member as classified from its syntax alone, before anything is resolved.</summary>
        private readonly record struct MemberInfo(InitStmt Stmt, MemberKind Kind, int Target);

        /// <summary>What is known about a model before its bodies are resolved: enough to resolve references into it.</summary>
        private sealed class ModelInfo(int id, ModelDecl decl, ParsedFile file)
        {
            public int Id { get; } = id;
            public ModelDecl Decl { get; } = decl;
            public ParsedFile File { get; } = file;
            public List<MemberInfo> Members { get; } = [];
            public Dictionary<NameId, int> MemberIndex { get; } = [];
            public ImmutableArray<FirInitParam> InitParams { get; set; } = [];
            public FirModel? Fir { get; set; }
        }

        private FirProgram Run()
        {
            CollectModels();
            var entryFile = _project.EntryRun is { } er ? er.File : SourceFileId.None;
            CheckFileDirectives(entryFile);
            CheckCycles();
            _used = new bool[_models.Count][];
            foreach (var m in _models) _used[m.Id] = new bool[m.Members.Count];
            foreach (var m in _models) m.Fir = ResolveModel(m);
            ReportUnused();
            var run = _project.EntryRun is { } entry ? ResolveRun(entry) : null;
            if (_usesRandom && _options.Seed is null && run is not null)
                _diags.Report("W-0300-0005", new SourceLocation(run.File, run.Decl.Model.Span));
            if (run is not null && _options.SeedStrategy == Registry.TokenKind.KdReplicate && run.Backward != RunBackwardMode.None)
                _diags.Report("W-0300-0004", new SourceLocation(run.File, run.Decl.Model.Span));

            var models = ImmutableArray.CreateBuilder<FirModel>(_models.Count);
            foreach (var m in _models) models.Add(m.Fir!);
            return new FirProgram(models.MoveToImmutable(), run, _options, _names);
        }

        // ── Model table ───────────────────────────────────────────────

        /// <summary>Numbers the project's models in compile order and classifies their members.</summary>
        private void CollectModels()
        {
            foreach (var fileId in _project.CompileOrder)
            {
                var file = _project[fileId];
                foreach (var decl in file.Unit.Models)
                {
                    // Only the definition the project table kept; duplicates were reported when loading.
                    if (decl.Name.IsMissing || !_project.Models.TryGetValue(decl.Name.Name, out var entry) || entry.Decl != decl) continue;
                    var info = new ModelInfo(_models.Count, decl, file);
                    _modelIds[decl.Name.Name] = info.Id;
                    _models.Add(info);
                }
            }

            foreach (var m in _models)
            {
                if (m.Decl.Init is not { } init) continue;
                var ps = ImmutableArray.CreateBuilder<FirInitParam>();
                var seen = new HashSet<NameId>();
                foreach (var p in init.Params)
                {
                    if (!seen.Add(p.Name.Name))
                    {
                        Report(m.File.Id, "H-0300-0005", p.Name.Span, $"init parameter '{Text(p.Name)}' is declared twice");
                        continue;
                    }
                    ps.Add(new FirInitParam(p.Name.Name, p.Name.Span, p.Type));
                }
                m.InitParams = ps.ToImmutable();

                foreach (var s in init.Stmts)
                {
                    if (s is not InitStmt i) continue;
                    if (m.MemberIndex.ContainsKey(i.Target.Name))
                    {
                        Report(m.File.Id, "H-0300-0005", i.Target.Span, $"member 'self.{Text(i.Target)}' is declared twice");
                        continue;
                    }
                    var kind = MemberKind.Scalar;
                    int target = -1;
                    if (i.Value is CallExpr { Callee: NameExpr callee })
                    {
                        if (callee.Name.Name == _param) kind = MemberKind.Param;
                        else if (_modelIds.TryGetValue(callee.Name.Name, out target)) kind = MemberKind.Submodel;
                        else target = -1;
                    }
                    m.MemberIndex[i.Target.Name] = m.Members.Count;
                    m.Members.Add(new MemberInfo(i, kind, target));
                }
            }
        }

        /// <summary>Reports every model that contains itself through its submodels, once per cycle-closing member.</summary>
        private void CheckCycles()
        {
            var state = new byte[_models.Count]; // 0 unvisited, 1 on the current path, 2 done
            var path = new List<int>();
            for (int i = 0; i < _models.Count; i++)
                if (state[i] == 0) Visit(i);

            void Visit(int model)
            {
                state[model] = 1;
                path.Add(model);
                var m = _models[model];
                foreach (var member in m.Members)
                {
                    if (member.Kind != MemberKind.Submodel) continue;
                    if (state[member.Target] == 1)
                    {
                        var sb = new StringBuilder("submodel cycle: ");
                        for (int k = path.IndexOf(member.Target); k < path.Count; k++)
                            sb.Append(_names[_models[path[k]].Decl.Name.Name]).Append(" -> ");
                        sb.Append(_names[_models[member.Target].Decl.Name.Name]);
                        Report(m.File.Id, "H-0300-0058", member.Stmt.Target.Span, sb.ToString());
                    }
                    else if (state[member.Target] == 0) Visit(member.Target);
                }
                path.RemoveAt(path.Count - 1);
                state[model] = 2;
            }
        }

        // ── run ───────────────────────────────────────────────────────

        private FirRun? ResolveRun(RunEntry entry)
        {
            var decl = entry.Decl;
            if (decl.Model.IsMissing || !_modelIds.TryGetValue(decl.Model.Name, out int modelId)) return null; // reported when loading
            var target = _models[modelId];
            BeginScope(target, entry.File, BlockKind.Run);

            var exprs = MatchInitArgs(target, decl.Args, decl.Model.Span);
            var args = ImmutableArray.CreateBuilder<ScalarValue?>(exprs.Length);
            for (int i = 0; i < exprs.Length; i++)
            {
                var e = exprs[i];
                if (e is FirConst c) args.Add(c.Value); // already checked against the parameter's type
                else
                {
                    if (e is not FirError) Report("H-0400-0005", e.Span, "run arguments must be constants");
                    args.Add(null);
                }
            }

            var where = ImmutableArray.CreateBuilder<FirDimBinding>(decl.Where.Length);
            foreach (var w in decl.Where)
            {
                long? value = null;
                if (w.Value is { } v)
                {
                    if (Literals.TryInt(Slice(v), out long n)) value = n;
                    else Report("H-0400-0002", v, "dimension size does not fit in 64 bits");
                }
                where.Add(new FirDimBinding(w.Name.Name, w.Span, value, w.IsSymbolic));
            }

            var inputs = ImmutableArray.CreateBuilder<FirInputLabel>(decl.ForwardArgs.Length);
            var seen = new HashSet<NameId>();
            foreach (var a in decl.ForwardArgs)
            {
                if (a is not NameExpr n)
                {
                    if (a is not ErrorExpr) Report("H-0300-0066", a.Span);
                    continue;
                }
                if (!seen.Add(n.Name.Name))
                {
                    Report("H-0300-0005", n.Span, $"input '{Text(n.Name)}' is named twice");
                    continue;
                }
                inputs.Add(new FirInputLabel(n.Name.Name, n.Span));
            }

            var backward = decl.Backward is null ? RunBackwardMode.None
                         : decl.Backward.IsDefault ? RunBackwardMode.Default : RunBackwardMode.Custom;
            return new FirRun(modelId, entry.File, decl, args.MoveToImmutable(), where.MoveToImmutable(), inputs.ToImmutable(), backward);
        }

        /// <summary>
        /// An <c>int</c> init parameter takes only an int; a <c>float</c> one takes either and stores a float. Returns
        /// null (reported) on a mismatch.
        /// </summary>
        private ScalarValue? CheckInitArgType(FirInitParam p, FirConst c)
        {
            switch (p.Type)
            {
                case ScalarTypeName.Int when !c.Value.IsInt:
                    Report("H-0400-0004", c.Span, $"init parameter '{_names[p.Name]}' is an int, got {c.Value}");
                    return null;
                case ScalarTypeName.Float when c.Value.IsInt:
                    return ScalarValue.OfFloat(c.Value.Int);
                default:
                    return c.Value;
            }
        }

        // ── Diagnostics and text ──────────────────────────────────────

        private void Report(SourceFileId file, string code, TextSpan span, string? message = null) =>
            _diags.Report(code, new SourceLocation(file, span), message);

        private void Report(string code, TextSpan span, string? message = null) =>
            _diags.Report(code, new SourceLocation(_file, span), message);

        private string Text(Identifier id) => id.IsMissing ? "<missing>" : _names[id.Name];

        private ReadOnlySpan<char> Slice(TextSpan span) => _src.AsSpan(span.Start, span.Length);
    }
}
