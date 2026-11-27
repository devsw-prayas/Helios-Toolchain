using System.Collections.Immutable;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Parser
{
    public sealed partial class Parser
    {
        /// <summary>Parses a whole file. Always returns a unit; problems are in <paramref name="diags"/>.</summary>
        public static CompilationUnit Parse(SourceText text, SourceFileId file, TokenBuffer tokens, NameTable names, DiagnosticBag diags) =>
            new Parser(text, file, tokens, names, diags).ParseUnit();

        // ── Top level ─────────────────────────────────────────────────
        //
        //   program := include_stmt* model_def+ run_stmt?      (directive lines may appear anywhere)

        private CompilationUnit ParseUnit()
        {
            var directives = ImmutableArray.CreateBuilder<DirectiveStmt>();
            var includes = ImmutableArray.CreateBuilder<IncludeDecl>();
            var models = ImmutableArray.CreateBuilder<ModelDecl>();
            RunDecl? run = null;
            bool sawModel = false;

            while (!At(TokenKind.KdEoF))
            {
                switch (Kind)
                {
                    case TokenKind.KdNewLine:
                    case TokenKind.KdDedent:
                        Advance();
                        break;
                    case TokenKind.KdIndent:
                        ErrorAtCurrent("H-0200-0016", "unexpected indent");
                        SkipBlock();
                        break;
                    case TokenKind.KdCompiler or TokenKind.KdPragma:
                        directives.Add(ParseDirective());
                        break;
                    case TokenKind.KdInclude:
                    {
                        bool late = sawModel || run is not null;
                        var include = ParseInclude();
                        if (include is null) break;
                        if (late) Structural("H-0200-0037", include.Span);
                        includes.Add(include);
                        break;
                    }
                    case TokenKind.KdModel:
                    {
                        sawModel = true;
                        var model = ParseModel();
                        if (model is null) break;
                        if (run is not null) Structural("H-0200-0036", model.Name.Span, $"model '{NameText(model.Name)}' is declared after run");
                        models.Add(model);
                        break;
                    }
                    case TokenKind.KdRun:
                    {
                        var r = ParseRun();
                        if (r is null) break;
                        if (run is not null) Structural("H-0200-0035", r.Model.Span);
                        else run = r;
                        break;
                    }
                    default:
                        if (IsControlFlow(Kind)) { ControlFlow(); break; }
                        ErrorAtCurrent("H-0200-0001", $"expected 'model', 'include' or 'run', got {Describe(Current)}");
                        SkipLine();
                        break;
                }
            }

            if (!sawModel) Structural("H-0200-0001", new TextSpan(_src.Length, 0), "a file must define at least one model");
            return new CompilationUnit(_file, directives.ToImmutable(), includes.ToImmutable(), models.ToImmutable(), run,
                                       new TextSpan(0, _src.Length));
        }

        /// <summary>A <c>#compiler</c>/<c>#pragma</c> line, kept as its token range.</summary>
        private DirectiveStmt ParseDirective()
        {
            int first = _pos;
            var kind = Kind;
            int start = Current.Start;
            while (!At(TokenKind.KdNewLine) && !At(TokenKind.KdEoF) && !At(TokenKind.KdDedent) && !At(TokenKind.KdIndent)) Advance();
            var d = new DirectiveStmt(kind, first, _pos - first, SpanFrom(start));
            EndOfLine();
            return d;
        }

        /// <summary><c>include STRING NEWLINE</c>. The path's shape (<c>.hds</c>, characters) is checked in S3.</summary>
        private IncludeDecl? ParseInclude()
        {
            int start = Advance().Start;
            if (!At(TokenKind.KdStringLiteral))
            {
                ErrorAtCurrent("H-0200-0015", $"expected a quoted path after include, got {Describe(Current)}");
                SkipLine();
                return null;
            }
            var str = Advance().Span;
            var include = new IncludeDecl(new TextSpan(str.Start + 1, str.Length - 2), SpanFrom(start));
            EndOfLine();
            return include;
        }

        // ── Model ─────────────────────────────────────────────────────
        //
        //   model_def := 'model' NAME ':' NEWLINE INDENT init_op forward_op backward_op DEDENT

        private ModelDecl? ParseModel()
        {
            int start = Advance().Start;
            var name = ExpectName("model name");
            if (name.IsMissing) { SkipLine(); return null; }
            if (!OpenBlock()) return new ModelDecl(name, null, null, null, SpanFrom(start)); // H-0200-0038 already reported

            InitBlock? init = null;
            ForwardBlock? forward = null;
            BackwardBlock? backward = null;

            while (!At(TokenKind.KdDedent) && !At(TokenKind.KdEoF))
            {
                var keyword = Current.Span;
                switch (Kind)
                {
                    case TokenKind.KdNewLine:
                        Advance();
                        break;
                    case TokenKind.KdInit:
                    {
                        var block = ParseInit();
                        if (init is not null) Structural("H-0200-0033", keyword, $"duplicate init in model '{NameText(name)}'");
                        else
                        {
                            if (forward is not null || backward is not null)
                                Structural("H-0200-0034", keyword, "init must come before forward and backward");
                            init = block;
                        }
                        break;
                    }
                    case TokenKind.KdForward:
                    {
                        var block = ParseForward();
                        if (forward is not null) Structural("H-0200-0033", keyword, $"duplicate forward in model '{NameText(name)}'");
                        else
                        {
                            if (backward is not null) Structural("H-0200-0034", keyword, "forward must come before backward");
                            forward = block;
                        }
                        break;
                    }
                    case TokenKind.KdBackward:
                    {
                        var block = ParseBackward();
                        if (backward is not null) Structural("H-0200-0033", keyword, $"duplicate backward in model '{NameText(name)}'");
                        else backward = block;
                        break;
                    }
                    case TokenKind.KdIndent:
                        ErrorAtCurrent("H-0200-0016", "unexpected indent");
                        SkipBlock();
                        break;
                    default:
                        if (IsControlFlow(Kind)) { ControlFlow(); break; }
                        ErrorAtCurrent("H-0200-0016", $"expected 'init', 'forward' or 'backward', got {Describe(Current)}");
                        SkipLine();
                        break;
                }
            }
            Accept(TokenKind.KdDedent);

            var n = NameText(name);
            if (init is null) Structural("H-0200-0002", name.Span, $"model '{n}' has no init operation");
            if (forward is null) Structural("H-0200-0003", name.Span, $"model '{n}' has no forward operation");
            if (backward is null) Structural("H-0200-0004", name.Span, $"model '{n}' has no backward operation");
            return new ModelDecl(name, init, forward, backward, SpanFrom(start));
        }

        /// <summary><c>init '(' (NAME (':' ('int'|'float'))?),* ')' ':' block</c>.</summary>
        private InitBlock ParseInit()
        {
            int start = Advance().Start;
            var ps = ImmutableArray.CreateBuilder<ScalarParam>();
            if (Expect(TokenKind.KdLParen, "'(' after init") && !Accept(TokenKind.KdRParen))
            {
                do
                {
                    int pStart = Current.Start;
                    var pName = ExpectName("parameter name");
                    var type = ScalarTypeName.None;
                    if (Accept(TokenKind.KdColon))
                    {
                        if (Accept(TokenKind.KdIntType)) type = ScalarTypeName.Int;
                        else if (Accept(TokenKind.KdFloatType)) type = ScalarTypeName.Float;
                        else ErrorAtCurrent("H-0200-0006", $"expected 'int' or 'float', got {Describe(Current)}");
                    }
                    if (!pName.IsMissing) ps.Add(new ScalarParam(pName, type, SpanFrom(pStart)));
                } while (Accept(TokenKind.KdComma));
                Expect(TokenKind.KdRParen, "')' or ','");
            }
            var stmts = OpenBlock() ? ParseBody(isInit: true) : [];
            return new InitBlock(ps.ToImmutable(), stmts, SpanFrom(start));
        }

        /// <summary><c>forward '(' (NAME (':' type_hint)?),* ')' ':' block</c>.</summary>
        private ForwardBlock ParseForward()
        {
            int start = Advance().Start;
            var ps = ImmutableArray.CreateBuilder<TensorParam>();
            if (Expect(TokenKind.KdLParen, "'(' after forward") && !Accept(TokenKind.KdRParen))
            {
                do
                {
                    int pStart = Current.Start;
                    var pName = ExpectName("parameter name");
                    var hint = Accept(TokenKind.KdColon) ? ParseTypeHint() : null;
                    if (!pName.IsMissing) ps.Add(new TensorParam(pName, hint, SpanFrom(pStart)));
                } while (Accept(TokenKind.KdComma));
                Expect(TokenKind.KdRParen, "')' or ','");
            }
            var stmts = OpenBlock() ? ParseBody(isInit: false) : [];
            return new ForwardBlock(ps.ToImmutable(), stmts, SpanFrom(start));
        }

        /// <summary><c>backward '(' ')' '=' 'default' NEWLINE</c> or <c>backward '(' ')' ':' block</c>.</summary>
        private BackwardBlock ParseBackward()
        {
            int start = Advance().Start;
            Expect(TokenKind.KdLParen, "'(' after backward");
            Expect(TokenKind.KdRParen, "')' — backward takes no parameters");
            if (Accept(TokenKind.KdEquals))
            {
                Expect(TokenKind.KdDefault, "'default'");
                var span = SpanFrom(start);
                EndOfLine();
                return new BackwardBlock(true, [], span);
            }
            var stmts = OpenBlock() ? ParseBody(isInit: false) : [];
            return new BackwardBlock(false, stmts, SpanFrom(start));
        }

        /// <summary><c>'tensor' '[' DTYPE ',' '(' dim (',' dim)* ')' ']'</c>.</summary>
        private TypeHint? ParseTypeHint()
        {
            int start = Current.Start;
            if (!Expect(TokenKind.KdTensor, "type hint 'tensor[...]'", "H-0200-0013")) return null;
            var dtype = TokenKind.KdError;
            var dims = ImmutableArray.CreateBuilder<Dim>();

            if (Expect(TokenKind.KdLBracket, "'[' after tensor", "H-0200-0013"))
            {
                if (IsDtype(Kind)) dtype = Advance().Kind == TokenKind.KdInt8Arg ? TokenKind.KdInt8 : _tokens[_pos - 1].Kind;
                else ErrorAtCurrent("H-0200-0013", $"expected a dtype, got {Describe(Current)}");

                if (Expect(TokenKind.KdComma, "',' after the dtype", "H-0200-0013") &&
                    Expect(TokenKind.KdLParen, "'(' to start the shape", "H-0200-0013"))
                {
                    do
                    {
                        if (At(TokenKind.KdIntegerLiteral)) dims.Add(new IntDim(Advance().Span));
                        else if (AtName) dims.Add(new NameDim(TakeIdentifier()));
                        else { ErrorAtCurrent("H-0200-0013", $"expected a dimension name or size, got {Describe(Current)}"); break; }
                    } while (Accept(TokenKind.KdComma));
                    Expect(TokenKind.KdRParen, "')' to end the shape", "H-0200-0013");
                }
                Expect(TokenKind.KdRBracket, "']'", "H-0200-0013");
            }
            return new TypeHint(dtype, dims.ToImmutable(), SpanFrom(start));
        }

        // ── Blocks and statements ─────────────────────────────────────

        /// <summary>
        /// <c>':' NEWLINE INDENT</c>. Leftover header tokens are reported and skipped so the body can still be parsed.
        /// Returns false when there is no indented body (reported).
        /// </summary>
        private bool OpenBlock()
        {
            if (!Accept(TokenKind.KdColon))
            {
                ErrorAtCurrent("H-0200-0005", $"expected ':' after block header, got {Describe(Current)}");
                SkipToLineEnd();
            }
            if (!At(TokenKind.KdNewLine) && !At(TokenKind.KdEoF) && !At(TokenKind.KdDedent))
            {
                ErrorAtCurrent("H-0200-0016", $"unexpected {Describe(Current)} after ':'");
                SkipToLineEnd();
            }
            Accept(TokenKind.KdNewLine);
            if (Accept(TokenKind.KdIndent)) return true;
            Structural("H-0200-0038", new TextSpan(Current.Start, 0));
            return false;
        }

        private void SkipToLineEnd()
        {
            while (!At(TokenKind.KdNewLine) && !At(TokenKind.KdEoF) && !At(TokenKind.KdDedent) && !At(TokenKind.KdIndent)) Advance();
        }

        /// <summary>Statements up to and including the block's DEDENT.</summary>
        private ImmutableArray<Stmt> ParseBody(bool isInit)
        {
            var stmts = ImmutableArray.CreateBuilder<Stmt>();
            while (!At(TokenKind.KdDedent) && !At(TokenKind.KdEoF))
            {
                Stmt? s = null;
                switch (Kind)
                {
                    case TokenKind.KdNewLine:
                        Advance();
                        continue;
                    case TokenKind.KdIndent:
                        ErrorAtCurrent("H-0200-0016", "unexpected indent");
                        SkipBlock();
                        continue;
                    case TokenKind.KdCompiler or TokenKind.KdPragma:
                        s = ParseDirective();
                        break;
                    case TokenKind.KdSelf when isInit:
                        s = ParseInitStmt();
                        break;
                    case TokenKind.KdReturn when !isInit:
                        s = ParseReturn();
                        break;
                    default:
                        if (IsControlFlow(Kind)) { ControlFlow(); continue; }
                        if (!isInit && AtName && PeekKind(1) == TokenKind.KdEquals) { s = ParseAssign(); break; }
                        ErrorAtCurrent("H-0200-0016", isInit
                            ? $"expected 'self.<name> = ...', got {Describe(Current)}"
                            : $"expected an assignment or return, got {Describe(Current)}");
                        SkipLine();
                        continue;
                }
                if (s is not null) stmts.Add(s);
            }
            Accept(TokenKind.KdDedent);
            return stmts.ToImmutable();
        }

        /// <summary><c>'self' '.' NAME '=' expr NEWLINE</c>.</summary>
        private InitStmt? ParseInitStmt()
        {
            int start = Advance().Start;
            if (!Expect(TokenKind.KdDot, "'.' after self", "H-0200-0009")) { SkipLine(); return null; }
            if (!AtWord)
            {
                ErrorAtCurrent("H-0200-0009", $"expected attribute name after 'self.', got {Describe(Current)}");
                SkipLine();
                return null;
            }
            var target = TakeIdentifier();
            if (!Expect(TokenKind.KdEquals, "'='", "H-0200-0009")) { SkipLine(); return null; }
            var value = ParseExpr();
            var s = new InitStmt(target, value, SpanFrom(start));
            EndOfLine();
            return s;
        }

        /// <summary><c>NAME '=' expr NEWLINE</c>.</summary>
        private AssignStmt ParseAssign()
        {
            int start = Current.Start;
            var target = TakeIdentifier();
            Advance(); // '='
            var value = ParseExpr();
            var s = new AssignStmt(target, value, SpanFrom(start));
            EndOfLine();
            return s;
        }

        /// <summary><c>'return' expr NEWLINE</c>; <c>tuple(...)</c> is an expression.</summary>
        private ReturnStmt ParseReturn()
        {
            int start = Advance().Start;
            var value = ParseExpr();
            var s = new ReturnStmt(value, SpanFrom(start));
            EndOfLine();
            return s;
        }

        // ── Run ───────────────────────────────────────────────────────
        //
        //   run_stmt := 'run' NAME '(' args? ')' ':' NEWLINE INDENT
        //                   'forward' '(' expr (',' expr)* ')' NEWLINE
        //                   ('backward' '(' ')' ('=' 'default')? NEWLINE)?
        //               DEDENT

        private RunDecl? ParseRun()
        {
            int start = Advance().Start;
            var model = ExpectName("model name after run");
            if (model.IsMissing) { SkipLine(); return null; }

            var args = ImmutableArray<Arg>.Empty;
            if (At(TokenKind.KdLParen)) args = ParseArgs();
            else ErrorAtCurrent("H-0200-0014", $"expected '(' after the run model name, got {Describe(Current)}");

            ImmutableArray<Expr>? forwardArgs = null;
            RunBackward? backward = null;
            if (OpenBlock())
            {
                while (!At(TokenKind.KdDedent) && !At(TokenKind.KdEoF))
                {
                    var keyword = Current.Span;
                    if (Accept(TokenKind.KdNewLine)) continue;

                    if (At(TokenKind.KdForward) && PeekKind(1) == TokenKind.KdLParen)
                    {
                        Advance();
                        var values = ImmutableArray.CreateBuilder<Expr>();
                        foreach (var a in ParseArgs())
                        {
                            if (a.Name is not null) Error("H-0200-0014", a.Span, "run forward(...) takes positional arguments only");
                            values.Add(a.Value);
                        }
                        if (forwardArgs is not null) Structural("H-0200-0014", keyword, "duplicate forward(...) in run");
                        else if (backward is not null) Structural("H-0200-0014", keyword, "forward(...) must come before backward() in run");
                        forwardArgs ??= values.ToImmutable();
                        EndOfLine();
                    }
                    else if (At(TokenKind.KdBackward))
                    {
                        int bStart = Advance().Start;
                        Expect(TokenKind.KdLParen, "'(' after backward", "H-0200-0014");
                        Expect(TokenKind.KdRParen, "')'", "H-0200-0014");
                        bool isDefault = false;
                        if (Accept(TokenKind.KdEquals)) isDefault = Expect(TokenKind.KdDefault, "'default'", "H-0200-0014");
                        var b = new RunBackward(isDefault, SpanFrom(bStart));
                        if (backward is not null) Structural("H-0200-0014", keyword, "duplicate backward() in run");
                        backward ??= b;
                        EndOfLine();
                    }
                    else if (At(TokenKind.KdIndent))
                    {
                        ErrorAtCurrent("H-0200-0016", "unexpected indent");
                        SkipBlock();
                    }
                    else
                    {
                        ErrorAtCurrent("H-0200-0014", $"expected forward(...) or backward() in run, got {Describe(Current)}");
                        SkipLine();
                    }
                }
                Accept(TokenKind.KdDedent);
            }

            if (forwardArgs is null) Structural("H-0200-0014", model.Span, "run needs a forward(...) line");
            return new RunDecl(model, args, forwardArgs ?? [], backward, SpanFrom(start));
        }

        // ── Not yet specified ─────────────────────────────────────────

        private static bool IsControlFlow(TokenKind kind) => kind >= TokenKind.KdLoopBegin && kind <= TokenKind.KdSwitchEnd;

        /// <summary>HCX keywords have no grammar yet: report and skip the line, with any block hanging off it.</summary>
        private void ControlFlow()
        {
            ErrorAtCurrent("H-0200-0032", $"'{_src.AsSpan(Current.Start, Current.Length)}': control flow syntax is not yet specified");
            SkipLine();
        }

        private static bool IsDtype(TokenKind kind) =>
            kind is >= TokenKind.KdFloat16 and <= TokenKind.KdInt64
                 or TokenKind.KdInt8Arg
                 or TokenKind.KdBool or TokenKind.KdUInt8 or TokenKind.KdFloat8E4M3 or TokenKind.KdFloat8E5M2;

        private string NameText(Identifier id) => id.IsMissing ? "<missing>" : _names[id.Name];
    }
}
