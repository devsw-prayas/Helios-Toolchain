using System.Text;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    /// <summary>
    /// Canonical HDS pretty-printer: AST back to source with 4-space indentation, one space around binary operators,
    /// and only the parentheses that precedence needs. Parsing the output gives the same tree (round-trip property).
    /// Directive lines are printed verbatim, and missing blocks are left out. Trees with <see cref="ErrorExpr"/> nodes
    /// have no faithful source form and print the placeholder <c>&lt;error&gt;</c>.
    /// </summary>
    public sealed class HdsFormatter
    {
        private const string Indent = "    ";

        // Binding strength, loosest first.
        private const int PrecAdditive = 1, PrecMultiplicative = 2, PrecUnary = 3, PrecPower = 4, PrecPostfix = 5;

        private readonly NameTable _names;
        private readonly string _src;
        private readonly StringBuilder _sb = new();

        private HdsFormatter(NameTable names, SourceText source)
        {
            _names = names;
            _src = source.Text;
        }

        public static string Format(CompilationUnit unit, NameTable names, SourceText source)
        {
            var f = new HdsFormatter(names, source);
            f.Unit(unit);
            return f._sb.ToString();
        }

        public static string FormatExpr(Expr expr, NameTable names, SourceText source)
        {
            var f = new HdsFormatter(names, source);
            f.Expr(expr, 0);
            return f._sb.ToString();
        }

        private void Unit(CompilationUnit u)
        {
            foreach (var d in u.Directives) Line(0, Text(d.Span));
            foreach (var i in u.Includes) Line(0, $"include \"{Text(i.Path)}\"");

            bool first = u.Directives.Length == 0 && u.Includes.Length == 0;
            foreach (var m in u.Models)
            {
                if (!first) _sb.Append('\n');
                first = false;
                Model(m);
            }

            if (u.Run is { } r)
            {
                if (!first) _sb.Append('\n');
                Run(r);
            }
        }

        private void Model(ModelDecl m)
        {
            Line(0, $"model {Name(m.Name)}:");

            if (m.Init is { } init)
            {
                var head = new StringBuilder("init(");
                for (int i = 0; i < init.Params.Length; i++)
                {
                    if (i > 0) head.Append(", ");
                    var p = init.Params[i];
                    head.Append(Name(p.Name));
                    if (p.Type == ScalarTypeName.Int) head.Append(": int");
                    else if (p.Type == ScalarTypeName.Float) head.Append(": float");
                }
                Line(1, head.Append("):").ToString());
                Body(init.Stmts);
            }

            if (m.Forward is { } fwd)
            {
                var head = new StringBuilder("forward(");
                for (int i = 0; i < fwd.Params.Length; i++)
                {
                    if (i > 0) head.Append(", ");
                    var p = fwd.Params[i];
                    head.Append(Name(p.Name));
                    if (p.Hint is { } h) head.Append(": ").Append(Hint(h));
                }
                Line(1, head.Append("):").ToString());
                Body(fwd.Stmts);
            }

            if (m.Backward is { } bwd)
            {
                if (bwd.Mode == BackwardMode.Default) Line(1, "backward() = default");
                else if (bwd.Mode == BackwardMode.OptimizeDefault)
                    Line(1, $"backward() = optimize_default({(bwd.Level is { } l ? Text(l) : "<error>")})");
                else
                {
                    Line(1, "backward():");
                    Body(bwd.Stmts);
                }
            }
        }

        private void Body(System.Collections.Immutable.ImmutableArray<Stmt> stmts)
        {
            foreach (var s in stmts)
            {
                switch (s)
                {
                    case InitStmt i:
                        Line(2, i.Annotation is { } ann
                            ? $"self.{Name(i.Target)}: {Hint(ann)} = {ExprText(i.Value)}"
                            : $"self.{Name(i.Target)} = {ExprText(i.Value)}");
                        break;
                    case AssignStmt a:
                    {
                        var names = new StringBuilder();
                        foreach (var t in a.Targets) names.Append(names.Length == 0 ? "" : ", ").Append(Name(t));
                        Line(2, $"{names} = {ExprText(a.Value)}");
                        break;
                    }
                    case ReturnStmt r: Line(2, $"return {ExprText(r.Value)}"); break;
                    case DirectiveStmt d: Line(2, Text(d.Span)); break;
                    default: throw new InvalidOperationException($"HdsFormatter: unhandled statement {s.GetType().Name}");
                }
            }
        }

        private void Run(RunDecl r)
        {
            var head = new StringBuilder($"run {Name(r.Model)}(");
            AppendArgs(head, r.Args);
            head.Append(')');
            for (int i = 0; i < r.Where.Length; i++)
            {
                var w = r.Where[i];
                head.Append(i == 0 ? " where " : ", ").Append(Name(w.Name)).Append('=')
                    .Append(w.IsSymbolic ? "?" : w.Value is { } v ? Text(v) : "<error>");
            }
            Line(0, head.Append(':').ToString());

            var fwd = new StringBuilder("forward(");
            for (int i = 0; i < r.ForwardArgs.Length; i++)
            {
                if (i > 0) fwd.Append(", ");
                fwd.Append(ExprText(r.ForwardArgs[i]));
            }
            Line(1, fwd.Append(')').ToString());

            if (r.Backward is { } b) Line(1, b.IsDefault ? "backward() = default" : "backward()");
        }

        private string Hint(TypeHint h)
        {
            var sb = new StringBuilder("tensor[").Append(AstPrinter.DtypeText(h.Dtype)).Append(", (");
            for (int i = 0; i < h.Dims.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(h.Dims[i] switch
                {
                    NameDim n => Name(n.Name),
                    SelfDim s => $"self.{Name(s.Name)}",
                    var d => Text(d.Span),
                });
            }
            return sb.Append(")]").ToString();
        }

        // ── Expressions ───────────────────────────────────────────────

        private string ExprText(Expr e)
        {
            var f = new HdsFormatter(_names, _src);
            f.Expr(e, 0);
            return f._sb.ToString();
        }

        private HdsFormatter(NameTable names, string src)
        {
            _names = names;
            _src = src;
        }

        private static int PrecOf(Expr e) => e switch
        {
            BinaryExpr { Op: BinaryOp.Add or BinaryOp.Sub } => PrecAdditive,
            BinaryExpr { Op: BinaryOp.Pow } => PrecPower,
            BinaryExpr => PrecMultiplicative,
            UnaryExpr => PrecUnary,
            _ => PrecPostfix,
        };

        /// <summary>Writes <paramref name="e"/>, parenthesised when it binds looser than <paramref name="min"/>.</summary>
        private void Expr(Expr e, int min)
        {
            int prec = PrecOf(e);
            bool parens = prec < min;
            if (parens) _sb.Append('(');

            switch (e)
            {
                case NameExpr n: _sb.Append(Name(n.Name)); break;
                case SelfExpr: _sb.Append("self"); break;
                case IntLit or FloatLit: _sb.Append(_src, e.Span.Start, e.Span.Length); break;
                case ErrorExpr: _sb.Append("<error>"); break;

                case MemberExpr m:
                    // "1.m" would lex as the float "1." followed by m, so an INT target keeps its parentheses.
                    if (m.Target is IntLit) { _sb.Append('('); Expr(m.Target, 0); _sb.Append(')'); }
                    else Expr(m.Target, PrecPostfix);
                    _sb.Append('.').Append(Name(m.Member));
                    break;

                case CallExpr c:
                    Expr(c.Callee, PrecPostfix);
                    _sb.Append('(');
                    AppendArgs(_sb, c.Args);
                    _sb.Append(')');
                    break;

                case IndexExpr x:
                    Expr(x.Target, PrecPostfix);
                    _sb.Append('[').Append(_src, x.Index.Span.Start, x.Index.Span.Length).Append(']');
                    break;

                case TupleExpr t:
                    _sb.Append("tuple(");
                    for (int i = 0; i < t.Elements.Length; i++)
                    {
                        if (i > 0) _sb.Append(", ");
                        Expr(t.Elements[i], 0);
                    }
                    _sb.Append(')');
                    break;

                case UnaryExpr u:
                    _sb.Append('-');
                    Expr(u.Operand, PrecUnary);
                    break;

                case BinaryExpr { Op: BinaryOp.Pow } b:
                    // Right-associative; the right side may be unary (2 ** -1).
                    Expr(b.Left, PrecPostfix);
                    _sb.Append(" ** ");
                    Expr(b.Right, PrecUnary);
                    break;

                case BinaryExpr b:
                    // Left-associative: the right operand at the same level needs parentheses.
                    Expr(b.Left, prec);
                    _sb.Append(' ').Append(AstPrinter.OpText(b.Op)).Append(' ');
                    Expr(b.Right, prec + 1);
                    break;

                default:
                    throw new InvalidOperationException($"HdsFormatter: unhandled expression {e.GetType().Name}");
            }

            if (parens) _sb.Append(')');
        }

        private void AppendArgs(StringBuilder sb, System.Collections.Immutable.ImmutableArray<Arg> args)
        {
            for (int i = 0; i < args.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                if (args[i].Name is { } n) sb.Append(Name(n)).Append('=');
                sb.Append(ExprText(args[i].Value));
            }
        }

        // ── Helpers ───────────────────────────────────────────────────

        private string Name(Identifier id) => id.IsMissing ? "<missing>" : _names[id.Name];

        private string Text(TextSpan span) => _src.Substring(span.Start, span.Length);

        private void Line(int depth, string text)
        {
            for (int i = 0; i < depth; i++) _sb.Append(Indent);
            _sb.Append(text).Append('\n');
        }
    }
}
