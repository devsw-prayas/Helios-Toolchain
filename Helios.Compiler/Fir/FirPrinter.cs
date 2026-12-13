using System.Text;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax.Ast;

namespace Helios.Compiler.Fir
{
    /// <summary>
    /// Deterministic text dump of a FIR program, for snapshots and debugging. Init parameters and inputs print by
    /// name, locals as <c>name#n</c> (n is the SSA local index), members as <c>self.path</c>, and statements inside a
    /// <c>#pragma optimize(N)</c> region with an <c>[ON]</c> prefix.
    /// </summary>
    public sealed class FirPrinter
    {
        private readonly FirProgram _program;
        private readonly StringBuilder _sb = new();
        private FirModel _model = null!;
        private FirBlock _block = FirBlock.Empty;

        private FirPrinter(FirProgram program) => _program = program;

        public static string Print(FirProgram program)
        {
            var p = new FirPrinter(program);
            p.Program();
            return p._sb.ToString();
        }

        private string N(Syntax.NameId id) => id.IsNone ? "<missing>" : _program.Names[id];

        private void Program()
        {
            var o = _program.Options;
            _sb.Append("(options optimize=").Append(o.OptimizeLevel);
            if (o.Target != TargetKind.Unspecified) _sb.Append(" target=").Append(o.Target.ToString().ToLowerInvariant());
            if (o.Seed is { } seed)
            {
                _sb.Append(" seed=").Append(seed);
                if (o.SeedStrategy != Registry.TokenKind.KdError) _sb.Append(':').Append(o.SeedStrategy.ToString()[2..].ToLowerInvariant());
            }
            if (o.Verify) _sb.Append(" verify");
            if (o.Debug) _sb.Append(" debug");
            if (o.Profile) _sb.Append(" profile");
            if (o.Memory == MemoryMode.Static) _sb.Append(" memory=static");
            _sb.Append(")\n");

            foreach (var m in _program.Models) Model(m);
            if (_program.Run is { } r) Run(r);
        }

        private void Model(FirModel m)
        {
            _model = m;
            _sb.Append("(model ").Append(N(m.Name)).Append(" (init");
            foreach (var p in m.InitParams)
            {
                _sb.Append(' ').Append(N(p.Name));
                if (p.Type == ScalarTypeName.Int) _sb.Append(":int");
                else if (p.Type == ScalarTypeName.Float) _sb.Append(":float");
            }
            _sb.Append(")\n");

            _block = FirBlock.Empty;
            foreach (var member in m.Members)
            {
                _sb.Append("  ");
                switch (member)
                {
                    case FirScalarMember s:
                        _sb.Append("(scalar ").Append(N(s.Name)).Append(' ');
                        Expr(s.Value);
                        _sb.Append(')');
                        break;
                    case FirParamMember p:
                        _sb.Append("(param ").Append(N(p.Name)).Append(' ');
                        Type(p.Type);
                        if (p.Init is { } init) _sb.Append(" init=").Append(Snake(init.ToString()));
                        _sb.Append(')');
                        break;
                    case FirSubmodelMember sm:
                        _sb.Append("(submodel ").Append(N(sm.Name)).Append(' ').Append(N(_program.Models[sm.Model].Name));
                        foreach (var a in sm.Args) { _sb.Append(' '); Expr(a); }
                        _sb.Append(')');
                        break;
                }
                _sb.Append('\n');
            }

            _sb.Append("  (forward (inputs");
            foreach (var i in m.Inputs)
            {
                _sb.Append(' ');
                if (i.Type is null) _sb.Append(N(i.Name));
                else { _sb.Append('(').Append(N(i.Name)).Append(' '); Type(i.Type); _sb.Append(')'); }
            }
            _sb.Append(')');
            Block(m.Forward);

            switch (m.BackwardMode)
            {
                case BackwardMode.Default: _sb.Append("\n  (backward default)"); break;
                case BackwardMode.OptimizeDefault: _sb.Append("\n  (backward optimize_default ").Append(m.BackwardLevel?.ToString() ?? "?").Append(')'); break;
                default:
                    _sb.Append("\n  (backward");
                    Block(m.Backward);
                    break;
            }
            _sb.Append(")\n");
        }

        private void Block(FirBlock b)
        {
            _block = b;
            foreach (var s in b.Stmts)
            {
                _sb.Append("\n    ");
                if (s.OptLevel >= 0) _sb.Append("[O").Append(s.OptLevel).Append("] ");
                switch (s)
                {
                    case FirAssign a:
                        _sb.Append("(= ");
                        if (a.Locals.Length == 1) _sb.Append(Local(a.Locals[0]));
                        else
                        {
                            _sb.Append('(');
                            for (int i = 0; i < a.Locals.Length; i++) _sb.Append(i > 0 ? " " : "").Append(Local(a.Locals[i]));
                            _sb.Append(')');
                        }
                        _sb.Append(' ');
                        Expr(a.Value);
                        _sb.Append(')');
                        break;
                    case FirReturn r:
                        _sb.Append("(return ");
                        Expr(r.Value);
                        _sb.Append(')');
                        break;
                }
            }
            _sb.Append(')');
        }

        private string Local(int i) => $"{N(_block.Locals[i].Name)}#{i}";

        private void Type(FirTensorType t)
        {
            _sb.Append(t.Dtype is { } d ? DtypeRegistry.Name(d) : "<error>").Append(" (");
            for (int i = 0; i < t.Dims.Length; i++)
            {
                if (i > 0) _sb.Append(' ');
                _sb.Append(t.Dims[i] switch
                {
                    FirConstDim c => c.Value.ToString(),
                    FirInitParamDim p => N(_model.InitParams[p.Index].Name),
                    FirMemberDim md => "self." + N(_model.Members[md.Member].Name),
                    FirNamedDim nd => "$" + N(nd.Name),
                    _ => "?",
                });
            }
            _sb.Append(')');
        }

        private string Path(FirPath p)
        {
            var sb = new StringBuilder("self");
            foreach (var s in p.Steps) sb.Append('.').Append(N(_program.Models[s.Model].Members[s.Member].Name));
            return sb.ToString();
        }

        private void Expr(FirExpr e)
        {
            switch (e)
            {
                case FirConst c: _sb.Append(c.Value.ToString()); break;
                case FirInitParamRef p: _sb.Append(N(_model.InitParams[p.Index].Name)); break;
                case FirScalarMemberRef m: _sb.Append(Path(m.Path)); break;
                case FirParamRef p: _sb.Append(Path(p.Path)); break;
                case FirInputRef i: _sb.Append(N(_model.Inputs[i.Index].Name)); break;
                case FirLocalRef l: _sb.Append(Local(l.Local)); break;
                case FirIndex x:
                    _sb.Append("(index ");
                    Expr(x.Target);
                    _sb.Append(' ').Append(x.Index).Append(')');
                    break;
                case FirError: _sb.Append("<error>"); break;

                case FirScalarBinary b:
                    _sb.Append('(').Append(AstPrinter.OpText(b.Op)).Append(' ');
                    Expr(b.Left);
                    _sb.Append(' ');
                    Expr(b.Right);
                    _sb.Append(')');
                    break;
                case FirScalarNeg n:
                    _sb.Append("(neg ");
                    Expr(n.Operand);
                    _sb.Append(')');
                    break;
                case FirScalarCall sc:
                    _sb.Append('(').Append(sc.Func.ToString().ToLowerInvariant()).Append(' ');
                    Expr(sc.Arg);
                    _sb.Append(')');
                    break;

                case FirOpCall op:
                    _sb.Append("(op ").Append(op.Op.Name);
                    foreach (var i in op.Inputs) { _sb.Append(' '); Expr(i); }
                    foreach (var a in op.Attrs)
                    {
                        _sb.Append(' ').Append(a.Spec.Name).Append('=');
                        if (a.Values.Length == 1 && a.Spec.Type is not (Registry.AttrType.Ints or Registry.AttrType.Floats)) Expr(a.Values[0]);
                        else
                        {
                            _sb.Append('[');
                            for (int k = 0; k < a.Values.Length; k++) { if (k > 0) _sb.Append(' '); Expr(a.Values[k]); }
                            _sb.Append(']');
                        }
                    }
                    _sb.Append(')');
                    break;
                case FirSubmodelCall s:
                    _sb.Append('(').Append(Path(s.Path)).Append(".forward");
                    foreach (var a in s.Args) { _sb.Append(' '); Expr(a); }
                    _sb.Append(')');
                    break;
                case FirTuple t:
                    _sb.Append("(tuple");
                    foreach (var x in t.Elements) { _sb.Append(' '); Expr(x); }
                    _sb.Append(')');
                    break;
            }
        }

        private void Run(FirRun r)
        {
            var m = _program.Models[r.Model];
            _sb.Append("(run ").Append(N(m.Name));
            for (int i = 0; i < r.Args.Length; i++)
                _sb.Append(' ').Append(N(m.InitParams[i].Name)).Append('=').Append(r.Args[i]?.ToString() ?? "<error>");
            if (r.Where.Length > 0)
            {
                _sb.Append(" (where");
                foreach (var w in r.Where) _sb.Append(' ').Append(N(w.Name)).Append('=').Append(w.IsSymbolic ? "?" : w.Value?.ToString() ?? "<error>");
                _sb.Append(')');
            }
            _sb.Append(" (inputs");
            foreach (var i in r.Inputs) _sb.Append(' ').Append(N(i.Name));
            _sb.Append(')');
            if (r.Backward != RunBackwardMode.None) _sb.Append(" backward=").Append(r.Backward.ToString().ToLowerInvariant());
            _sb.Append(")\n");
        }

        private static string Snake(string pascal)
        {
            var sb = new StringBuilder();
            for (int i = 0; i < pascal.Length; i++)
            {
                if (i > 0 && char.IsUpper(pascal[i])) sb.Append('_');
                sb.Append(char.ToLowerInvariant(pascal[i]));
            }
            return sb.ToString();
        }
    }
}
