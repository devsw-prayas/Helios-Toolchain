using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Parser
{
    /// <summary>
    /// Recursive-descent parser for HDS statements and a Pratt-style parser for expressions, over the token buffer of
    /// one file. Like the lexer it never throws for bad input: it reports <c>H-0200</c> codes, at most one per line,
    /// resynchronises at the next line or block end, and fills the gaps with <c>ErrorExpr</c> or missing blocks.
    /// </summary>
    public sealed partial class Parser
    {
        private readonly TokenBuffer _tokens;
        private readonly string _src;
        private readonly SourceFileId _file;
        private readonly NameTable _names;
        private readonly DiagnosticBag _diags;

        private int _pos;

        // Set once an error is reported on the current line; cleared when the parser moves past a line end.
        private bool _lineHasError;

        private Parser(SourceText text, SourceFileId file, TokenBuffer tokens, NameTable names, DiagnosticBag diags)
        {
            _tokens = tokens;
            _src = text.Text;
            _file = file;
            _names = names;
            _diags = diags;
        }

        // ── Token access ──────────────────────────────────────────────

        private ref readonly Token Current => ref _tokens.At(_pos);

        private TokenKind Kind => _tokens.At(_pos).Kind;

        private TokenKind PeekKind(int ahead) => _tokens.At(_pos + ahead).Kind;

        private bool At(TokenKind kind) => Kind == kind;

        /// <summary>Consumes the current token and returns it. EOF is never consumed.</summary>
        private Token Advance()
        {
            var t = _tokens.At(_pos);
            if (t.Kind != TokenKind.KdEoF) _pos++;
            if (t.Kind == TokenKind.KdNewLine) _lineHasError = false;
            return t;
        }

        private bool Accept(TokenKind kind)
        {
            if (Kind != kind) return false;
            Advance();
            return true;
        }

        /// <summary>Consumes <paramref name="kind"/> or reports "expected <paramref name="what"/>, got ...".</summary>
        private bool Expect(TokenKind kind, string what, string code = "H-0200-0006")
        {
            if (Accept(kind)) return true;
            ErrorAtCurrent(code, $"expected {what}, got {Describe(Current)}");
            return false;
        }

        /// <summary>End offset of the last consumed non-structural token, for building node spans.</summary>
        private int PrevEnd
        {
            get
            {
                int i = _pos - 1;
                while (i >= 0 && _tokens[i].Kind is TokenKind.KdNewLine or TokenKind.KdIndent or TokenKind.KdDedent) i--;
                return i < 0 ? 0 : _tokens[i].End;
            }
        }

        private TextSpan SpanFrom(int start) => TextSpan.FromBounds(start, Math.Max(start, PrevEnd));

        // ── Names ─────────────────────────────────────────────────────

        /// <summary>
        /// Directive words (<c>norm</c>, <c>value</c>, <c>seed</c>, <c>f16</c>, ...) are keywords only inside directives.
        /// Everywhere a name is expected they are accepted as plain names.
        /// </summary>
        private static bool IsSoftKeyword(TokenKind kind) => kind >= TokenKind.KdOptimize && kind <= TokenKind.KdHash;

        private bool AtName => Kind == TokenKind.KdName || IsSoftKeyword(Kind);

        /// <summary>Any identifier-shaped token, keywords included: what may follow a '.'.</summary>
        private bool AtWord
        {
            get
            {
                ref readonly var t = ref Current;
                return t.Kind is not (TokenKind.KdCompiler or TokenKind.KdPragma or TokenKind.KdError)
                    && t.Length > 0 && IsWordStart(_src[t.Start]);
            }
        }

        private static bool IsWordStart(char c) => (uint)((c | 0x20) - 'a') <= 'z' - 'a' || c == '_';

        private Identifier TakeIdentifier()
        {
            var t = Advance();
            var id = t.Kind == TokenKind.KdName ? t.Name : _names.Intern(_src.AsSpan(t.Start, t.Length));
            return new Identifier(id, t.Span);
        }

        /// <summary>Consumes a name, or reports and returns a missing identifier without consuming anything.</summary>
        private Identifier ExpectName(string what)
        {
            if (AtName) return TakeIdentifier();
            ErrorAtCurrent("H-0200-0006", $"expected {what}, got {Describe(Current)}");
            return new Identifier(NameId.None, new TextSpan(Current.Start, 0));
        }

        // ── Diagnostics and recovery ──────────────────────────────────

        private void Error(string code, TextSpan span, string? message = null)
        {
            if (_lineHasError) return;
            _lineHasError = true;
            _diags.Report(code, new SourceLocation(_file, span), message);
        }

        private void ErrorAtCurrent(string code, string? message = null)
        {
            // The lexer already reported this token; don't stack a parser error on top.
            if (Current.Kind == TokenKind.KdError) { _lineHasError = true; return; }
            Error(code, Current.Span, message);
        }

        /// <summary>
        /// Reports a structural error that belongs to an already-finished construct (duplicate block, wrong order, ...).
        /// Not subject to the one-per-line limit, and does not affect it.
        /// </summary>
        private void Structural(string code, TextSpan span, string? message = null) =>
            _diags.Report(code, new SourceLocation(_file, span), message);

        private string Describe(in Token t) => t.Kind switch
        {
            TokenKind.KdNewLine => "end of line",
            TokenKind.KdIndent => "indent",
            TokenKind.KdDedent => "end of block",
            TokenKind.KdEoF => "end of file",
            _ => $"'{_src.AsSpan(t.Start, t.Length)}'",
        };

        /// <summary>
        /// Skips the rest of the current line, including its NEWLINE and any indented block hanging off it, stopping
        /// before a DEDENT or EOF. Clears the per-line error flag.
        /// </summary>
        private void SkipLine()
        {
            while (true)
            {
                switch (Kind)
                {
                    case TokenKind.KdEoF:
                    case TokenKind.KdDedent:
                        _lineHasError = false;
                        return;
                    case TokenKind.KdIndent:
                        SkipBlock();
                        break;
                    case TokenKind.KdNewLine:
                        Advance();
                        if (At(TokenKind.KdIndent)) SkipBlock();
                        _lineHasError = false;
                        return;
                    default:
                        Advance();
                        break;
                }
            }
        }

        /// <summary>Skips a balanced INDENT ... DEDENT run starting at the current INDENT.</summary>
        private void SkipBlock()
        {
            int depth = 0;
            do
            {
                if (Kind == TokenKind.KdIndent) depth++;
                else if (Kind == TokenKind.KdDedent) depth--;
                else if (Kind == TokenKind.KdEoF) return;
                Advance();
            } while (depth > 0);
        }

        /// <summary>Ends a statement: consumes the NEWLINE, or reports leftover tokens and skips the rest of the line.</summary>
        private void EndOfLine()
        {
            if (Accept(TokenKind.KdNewLine)) return;
            if (At(TokenKind.KdEoF) || At(TokenKind.KdDedent)) return;
            ErrorAtCurrent("H-0200-0016", $"unexpected {Describe(Current)} at end of statement");
            SkipLine();
        }
    }
}
