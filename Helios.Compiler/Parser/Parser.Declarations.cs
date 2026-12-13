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

        /// <summary>
        /// <c>('#compiler' | '#pragma') WORD ('(' (arg (',' arg)*)? ')')? NEWLINE</c>, where an arg is one token or
        /// <c>INT ':' INT</c>. Only this shape is checked here; the resolver validates words and arguments.
        /// </summary>
        private DirectiveStmt ParseDirective()
        {
            int first = _pos;
            var kind = Kind;
            int start = Advance().Start;

            var word = new DirectiveWord(TokenKind.KdName, new TextSpan(Current.Start, 0));
            bool hasArgs = false;
            var args = ImmutableArray.CreateBuilder<DirectiveArg>();
            if (AtWord)
            {
                var w = Advance();
                word = new DirectiveWord(w.Kind, w.Span);
                if (Accept(TokenKind.KdLParen))
                {
                    hasArgs = true;
                    if (!Accept(TokenKind.KdRParen))
                    {
                        do
                        {
                            if (!AtDirectiveArg)
                            {
                                ErrorAtCurrent("H-0200-0006", $"expected a directive argument, got {Describe(Current)}");
                                break;
                            }
                            var a = Advance();
                            TextSpan? second = null;
                            if (Accept(TokenKind.KdColon))
                            {
                                if (At(TokenKind.KdIntegerLiteral)) second = Advance().Span;
                                else ErrorAtCurrent("H-0200-0006", $"expected an integer after ':', got {Describe(Current)}");
                            }
                            args.Add(new DirectiveArg(a.Kind, a.Span, second));
                        } while (Accept(TokenKind.KdComma));
                        Expect(TokenKind.KdRParen, "')' or ','");
                    }
                }
            }
            else ErrorAtCurrent("H-0200-0006", $"expected a directive name, got {Describe(Current)}");

            if (!AtLineEnd)
            {
                ErrorAtCurrent("H-0200-0016", $"unexpected {Describe(Current)} in directive");
                SkipToLineEnd();
            }
            var d = new DirectiveStmt(kind, word, hasArgs, args.ToImmutable(), first, _pos - first, SpanFrom(start));
            EndOfLine();
            return d;
        }

        private bool AtDirectiveArg => At(TokenKind.KdIntegerLiteral) || At(TokenKind.KdFloatingLiteral) || AtWord;

        private bool AtLineEnd => Kind is TokenKind.KdNewLine or TokenKind.KdEoF or TokenKind.KdDedent or TokenKind.KdIndent;

        /// <summary>True when the current token is a plain name spelled <paramref name="word"/> (a contextual keyword).</summary>
        private bool AtContextual(string word) =>
            At(TokenKind.KdName) && _src.AsSpan(Current.Start, Current.Length).SequenceEqual(word);

        /// <summary><c>include STRING NEWLINE</c>. The path's shape (<c>.hds</c>, characters) is checked when the project is loaded.</summary>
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

        /// <summary>
        /// <c>backward '(' ')' '=' 'default' NEWLINE</c>, <c>backward '(' ')' '=' 'optimize_default' '(' INT ')' NEWLINE</c>
        /// or <c>backward '(' ')' ':' block</c>. <c>optimize_default</c> is a contextual keyword.
        /// </summary>
        private BackwardBlock ParseBackward()
        {
            int start = Advance().Start;
            Expect(TokenKind.KdLParen, "'(' after backward");
            Expect(TokenKind.KdRParen, "')' — backward takes no parameters");
            if (Accept(TokenKind.KdEquals))
            {
                var mode = BackwardMode.Default;
                TextSpan? level = null;
                if (AtContextual("optimize_default"))
                {
                    Advance();
                    mode = BackwardMode.OptimizeDefault;
                    if (Expect(TokenKind.KdLParen, "'(' after optimize_default"))
                    {
                        if (At(TokenKind.KdIntegerLiteral)) level = Advance().Span;
                        else ErrorAtCurrent("H-0200-0006", $"expected an optimization level, got {Describe(Current)}");
                        Expect(TokenKind.KdRParen, "')'");
                    }
                }
                else Expect(TokenKind.KdDefault, "'default' or 'optimize_default(N)'");
                var span = SpanFrom(start);
                EndOfLine();
                return new BackwardBlock(mode, level, [], span);
            }
            var stmts = OpenBlock() ? ParseBody(isInit: false) : [];
            return new BackwardBlock(BackwardMode.Custom, null, stmts, SpanFrom(start));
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
                if (IsDtype(Kind)) dtype = Advance().Kind;
                else ErrorAtCurrent("H-0200-0013", $"expected a dtype, got {Describe(Current)}");

                if (Expect(TokenKind.KdComma, "',' after the dtype", "H-0200-0013") &&
                    Expect(TokenKind.KdLParen, "'(' to start the shape", "H-0200-0013"))
                {
                    do
                    {
                        if (At(TokenKind.KdIntegerLiteral)) dims.Add(new IntDim(Advance().Span));
                        else if (AtName) dims.Add(new NameDim(TakeIdentifier()));
                        else if (At(TokenKind.KdSelf))
                        {
                            int dStart = Advance().Start;
                            if (!Expect(TokenKind.KdDot, "'.' after self", "H-0200-0013")) break;
                            if (!AtWord) { ErrorAtCurrent("H-0200-0013", $"expected a scalar name after 'self.', got {Describe(Current)}"); break; }
                            dims.Add(new SelfDim(TakeIdentifier(), SpanFrom(dStart)));
                        }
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
                        if (!isInit && AtName && PeekKind(1) is TokenKind.KdEquals or TokenKind.KdComma) { s = ParseAssign(); break; }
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

        /// <summary><c>'self' '.' NAME (':' type_hint)? '=' expr NEWLINE</c>.</summary>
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
            TypeHint? annotation = null;
            if (Accept(TokenKind.KdColon))
            {
                annotation = ParseTypeHint();
                if (annotation is null) { SkipLine(); return null; }
            }
            if (!Expect(TokenKind.KdEquals, "'='", "H-0200-0009")) { SkipLine(); return null; }
            var value = ParseExpr();
            var s = new InitStmt(target, annotation, value, SpanFrom(start));
            EndOfLine();
            return s;
        }

        /// <summary><c>NAME (',' NAME)* '=' expr NEWLINE</c>.</summary>
        private AssignStmt? ParseAssign()
        {
            int start = Current.Start;
            var targets = ImmutableArray.CreateBuilder<Identifier>();
            targets.Add(TakeIdentifier());
            while (Accept(TokenKind.KdComma))
            {
                if (!AtName)
                {
                    ErrorAtCurrent("H-0200-0016", $"expected a name after ',' in an assignment, got {Describe(Current)}");
                    SkipLine();
                    return null;
                }
                targets.Add(TakeIdentifier());
            }
            if (!Expect(TokenKind.KdEquals, "'='", "H-0200-0016")) { SkipLine(); return null; }
            var value = ParseExpr();
            var s = new AssignStmt(targets.ToImmutable(), value, SpanFrom(start));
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
        //   run_stmt := 'run' NAME '(' args? ')' ('where' NAME '=' (INT | '?') (',' ...)*)? ':' NEWLINE INDENT
        //                   'forward' '(' expr (',' expr)* ')' NEWLINE
        //                   ('backward' '(' ')' ('=' 'default')? NEWLINE)?
        //               DEDENT
        //
        // 'where' is a contextual keyword.

        private RunDecl? ParseRun()
        {
            int start = Advance().Start;
            var model = ExpectName("model name after run");
            if (model.IsMissing) { SkipLine(); return null; }

            var args = ImmutableArray<Arg>.Empty;
            if (At(TokenKind.KdLParen)) args = ParseArgs();
            else ErrorAtCurrent("H-0200-0014", $"expected '(' after the run model name, got {Describe(Current)}");

            var where = ImmutableArray.CreateBuilder<DimBinding>();
            if (AtContextual("where"))
            {
                Advance();
                do
                {
                    int bStart = Current.Start;
                    var name = ExpectName("a dimension name after where");
                    if (name.IsMissing) break;
                    if (!Expect(TokenKind.KdEquals, "'=' after the dimension name", "H-0200-0014")) break;
                    TextSpan? value = null;
                    bool symbolic = false;
                    if (At(TokenKind.KdIntegerLiteral)) value = Advance().Span;
                    else if (Accept(TokenKind.KdQuestion)) symbolic = true;
                    else ErrorAtCurrent("H-0200-0014", $"expected a dimension size, got {Describe(Current)}");
                    where.Add(new DimBinding(name, value, symbolic, SpanFrom(bStart)));
                } while (Accept(TokenKind.KdComma));
            }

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
                        Advance(); // '('
                        if (!Accept(TokenKind.KdRParen))
                        {
                            do
                            {
                                if (AtName && PeekKind(1) == TokenKind.KdEquals)
                                {
                                    ErrorAtCurrent("H-0200-0014", "run forward(...) takes input names only, not keyword arguments");
                                    TakeIdentifier();
                                    Advance();
                                }
                                values.Add(ParseExpr());
                                if (At(TokenKind.KdColon))
                                {
                                    ErrorAtCurrent("H-0200-0014",
                                        "run forward(...) arguments are input names; their types come from the model's forward() signature");
                                    // skip the hint; its own brackets may hold commas
                                    int depth = 0;
                                    while (!AtLineEnd && !(depth == 0 && (At(TokenKind.KdComma) || At(TokenKind.KdRParen))))
                                    {
                                        if (Kind is TokenKind.KdLParen or TokenKind.KdLBracket) depth++;
                                        else if (Kind is TokenKind.KdRParen or TokenKind.KdRBracket) depth--;
                                        Advance();
                                    }
                                }
                            } while (Accept(TokenKind.KdComma));
                            Expect(TokenKind.KdRParen, "')' or ','");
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
            return new RunDecl(model, args, where.ToImmutable(), forwardArgs ?? [], backward, SpanFrom(start));
        }

        // ── Reserved ──────────────────────────────────────────────────

        private static bool IsControlFlow(TokenKind kind) => kind >= TokenKind.KdLoopBegin && kind <= TokenKind.KdSwitchEnd;

        /// <summary>HCX keywords are reserved but not supported yet: report and skip the line, with any block hanging off it.</summary>
        private void ControlFlow()
        {
            ErrorAtCurrent("H-0200-0032", $"'{_src.AsSpan(Current.Start, Current.Length)}': HCX control flow is not supported yet");
            SkipLine();
        }

        private static bool IsDtype(TokenKind kind) =>
            kind is >= TokenKind.KdFloat16 and <= TokenKind.KdInt64
                 or TokenKind.KdBool or TokenKind.KdUInt8 or TokenKind.KdFloat8E4M3 or TokenKind.KdFloat8E5M2;

        private string NameText(Identifier id) => id.IsMissing ? "<missing>" : _names[id.Name];
    }
}
