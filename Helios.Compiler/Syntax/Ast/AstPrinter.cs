using System.Text;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Syntax.Ast
{
    /// <summary>
    /// Deterministic S-expression dump of an AST, for snapshots and debugging. Spans are not printed, so two trees
    /// parsed from differently formatted sources print the same. Declarations and statements go one per line,
    /// indented by two spaces per level; expressions print on one line.
    /// </summary>
    public sealed class AstPrinter
    {
        private readonly NameTable _names;
        private readonly string _src;
        private readonly StringBuilder _sb = new();
        private int _depth;

        private AstPrinter(NameTable names, SourceText source)
        {
            _names = names;
            _src = source.Text;
        }

        public static string Print(SyntaxNode node, NameTable names, SourceText source)
        {
            var p = new AstPrinter(names, source);
            p.Node(node);
            return p._sb.ToString();
        }

        /// <summary>One expression on one line, without a trailing newline.</summary>
        public static string PrintExpr(Expr expr, NameTable names, SourceText source)
        {
            var p = new AstPrinter(names, source);
            p.Expr(expr);
            return p._sb.ToString();
        }

        // ── Declarations and statements (one per line) ────────────────

        private void Node(SyntaxNode node)
        {
            switch (node)
            {
                case CompilationUnit u:
                    Open("unit");
                    foreach (var d in u.Directives) Node(d);
                    foreach (var i in u.Includes) Node(i);
                    foreach (var m in u.Models) Node(m);
                    if (u.Run is not null) Node(u.Run);
                    Close();
                    break;

                case IncludeDecl i:
                    Line($"(include \"{Text(i.Path)}\")");
                    break;

                case ModelDecl m:
                    Open($"model {Name(m.Name)}");
                    if (m.Init is null) Line("(init <missing>)"); else Node(m.Init);
                    if (m.Forward is null) Line("(forward <missing>)"); else Node(m.Forward);
                    if (m.Backward is null) Line("(backward <missing>)"); else Node(m.Backward);
                    Close();
                    break;

                case InitBlock b:
                {
                    var head = new StringBuilder("init (params");
                    foreach (var p in b.Params)
                    {
                        head.Append(' ');
                        head.Append(p.Type switch
                        {
                            ScalarTypeName.Int => $"{Name(p.Name)}:int",
                            ScalarTypeName.Float => $"{Name(p.Name)}:float",
                            _ => Name(p.Name),
                        });
                    }
                    head.Append(')');
                    Open(head.ToString());
                    foreach (var s in b.Stmts) Node(s);
                    Close();
                    break;
                }

                case ForwardBlock b:
                {
                    var head = new StringBuilder("forward (params");
                    foreach (var p in b.Params)
                    {
                        head.Append(' ');
                        if (p.Hint is null) head.Append(Name(p.Name));
                        else head.Append('(').Append(Name(p.Name)).Append(' ').Append(Hint(p.Hint)).Append(')');
                    }
                    head.Append(')');
                    Open(head.ToString());
                    foreach (var s in b.Stmts) Node(s);
                    Close();
                    break;
                }

                case BackwardBlock { Mode: BackwardMode.Default }:
                    Line("(backward default)");
                    break;

                case BackwardBlock { Mode: BackwardMode.OptimizeDefault } b:
                    Line($"(backward optimize_default {(b.Level is { } l ? Text(l) : "<missing>")})");
                    break;

                case BackwardBlock b:
                    Open("backward");
                    foreach (var s in b.Stmts) Node(s);
                    Close();
                    break;

                case RunDecl r:
                {
                    var head = new StringBuilder($"run {Name(r.Model)}");
                    foreach (var a in r.Args) head.Append(' ').Append(ArgText(a));
                    if (r.Where.Length > 0)
                    {
                        head.Append(" (where");
                        foreach (var w in r.Where)
                            head.Append(' ').Append(Name(w.Name)).Append('=')
                                .Append(w.IsSymbolic ? "?" : w.Value is { } v ? Text(v) : "<missing>");
                        head.Append(')');
                    }
                    Open(head.ToString());
                    var fwd = new StringBuilder("(forward");
                    foreach (var e in r.ForwardArgs) fwd.Append(' ').Append(ExprText(e));
                    Line(fwd.Append(')').ToString());
                    if (r.Backward is not null) Line(r.Backward.IsDefault ? "(backward default)" : "(backward)");
                    Close();
                    break;
                }

                case InitStmt s:
                    Line(s.Annotation is { } ann
                        ? $"(set self.{Name(s.Target)} {Hint(ann)} {ExprText(s.Value)})"
                        : $"(set self.{Name(s.Target)} {ExprText(s.Value)})");
                    break;

                case AssignStmt s:
                {
                    if (s.Targets.Length == 1)
                    {
                        Line($"(assign {Name(s.Targets[0])} {ExprText(s.Value)})");
                        break;
                    }
                    var names = new StringBuilder();
                    foreach (var t in s.Targets) names.Append(names.Length == 0 ? "" : " ").Append(Name(t));
                    Line($"(assign ({names}) {ExprText(s.Value)})");
                    break;
                }

                case ReturnStmt s:
                    Line($"(return {ExprText(s.Value)})");
                    break;

                case DirectiveStmt d:
                    Line($"(directive \"{Text(d.Span)}\")");
                    break;

                case Expr e:
                    Line(ExprText(e));
                    break;

                default:
                    throw new InvalidOperationException($"AstPrinter: unhandled node {node.GetType().Name}");
            }
        }

        // ── Expressions (one line) ────────────────────────────────────

        private void Expr(Expr e)
        {
            switch (e)
            {
                case NameExpr n: _sb.Append(Name(n.Name)); break;
                case SelfExpr: _sb.Append("self"); break;
                case IntLit or FloatLit: _sb.Append(_src, e.Span.Start, e.Span.Length); break;
                case ErrorExpr: _sb.Append("<error>"); break;

                case MemberExpr m:
                    _sb.Append("(. ");
                    Expr(m.Target);
                    _sb.Append(' ').Append(Name(m.Member)).Append(')');
                    break;

                case CallExpr c:
                    _sb.Append("(call ");
                    Expr(c.Callee);
                    foreach (var a in c.Args) _sb.Append(' ').Append(ArgText(a));
                    _sb.Append(')');
                    break;

                case BinaryExpr b:
                    _sb.Append('(').Append(OpText(b.Op)).Append(' ');
                    Expr(b.Left);
                    _sb.Append(' ');
                    Expr(b.Right);
                    _sb.Append(')');
                    break;

                case UnaryExpr u:
                    _sb.Append("(neg ");
                    Expr(u.Operand);
                    _sb.Append(')');
                    break;

                case IndexExpr x:
                    _sb.Append("(index ");
                    Expr(x.Target);
                    _sb.Append(' ').Append(_src, x.Index.Span.Start, x.Index.Span.Length).Append(')');
                    break;

                case TupleExpr t:
                    _sb.Append("(tuple");
                    foreach (var x in t.Elements) { _sb.Append(' '); Expr(x); }
                    _sb.Append(')');
                    break;

                default:
                    throw new InvalidOperationException($"AstPrinter: unhandled expression {e.GetType().Name}");
            }
        }

        public static string OpText(BinaryOp op) => op switch
        {
            BinaryOp.Add => "+",
            BinaryOp.Sub => "-",
            BinaryOp.Mul => "*",
            BinaryOp.Div => "/",
            BinaryOp.MatMul => "@",
            BinaryOp.Pow => "**",
            BinaryOp.FloorDiv => "//",
            _ => throw new ArgumentOutOfRangeException(nameof(op)),
        };

        private string ExprText(Expr e)
        {
            var p = new AstPrinter(_names, _src);
            p.Expr(e);
            return p._sb.ToString();
        }

        private string ArgText(Arg a) => a.Name is { } n ? $"(kw {Name(n)} {ExprText(a.Value)})" : ExprText(a.Value);

        private string Hint(TypeHint h)
        {
            var sb = new StringBuilder("(tensor ");
            sb.Append(DtypeText(h.Dtype));
            foreach (var d in h.Dims)
            {
                sb.Append(' ');
                sb.Append(d switch
                {
                    NameDim nd => Name(nd.Name),
                    SelfDim sd => $"self.{Name(sd.Name)}",
                    _ => Text(d.Span),
                });
            }
            return sb.Append(')').ToString();
        }

        /// <summary>The source spelling of a dtype keyword kind, e.g. KdFloat32 → "float32".</summary>
        public static string DtypeText(TokenKind kind)
        {
            foreach (var (word, k) in KeywordRegistry.TokenRegistry)
                if (k == kind) return word;
            return "<error>";
        }

        private AstPrinter(NameTable names, string src)
        {
            _names = names;
            _src = src;
        }

        private string Name(Identifier id) => id.IsMissing ? "<missing>" : _names[id.Name];

        private string Text(TextSpan span) => _src.Substring(span.Start, span.Length);

        private void Open(string head)
        {
            Indent();
            _sb.Append('(').Append(head).Append('\n');
            _depth++;
        }

        private void Close()
        {
            _depth--;
            // Fold the closing paren onto the last line: "...)\n" → "...))\n".
            _sb.Length--;
            _sb.Append(")\n");
        }

        private void Line(string text)
        {
            Indent();
            _sb.Append(text).Append('\n');
        }

        private void Indent() => _sb.Append(' ', _depth * 2);
    }
}
