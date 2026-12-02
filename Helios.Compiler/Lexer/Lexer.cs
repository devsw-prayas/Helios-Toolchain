using Helios.Compiler.Diagnostics;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Text;

namespace Helios.Compiler.Lexer
{
    /// <summary>
    /// Turns one HDS source file into a <see cref="TokenBuffer"/>. Never throws for bad input: problems are reported
    /// to the <see cref="DiagnosticBag"/> as <c>H-0100</c> codes and lexing continues. The stream always ends in
    /// <see cref="TokenKind.KdEoF"/>, and INDENT/DEDENT tokens are always balanced.
    /// <para>Offside rule: spaces indent (a tab is reported and counted as 4 spaces). Blank and comment-only lines
    /// produce nothing. Inside <c>( )</c> and <c>[ ]</c> line breaks and indentation are ignored.</para>
    /// </summary>
    public sealed partial class Lexer
    {
        private const int TabWidth = 4;

        private readonly string _src;
        private readonly SourceFileId _file;
        private readonly NameTable _names;
        private readonly DiagnosticBag _diags;
        private readonly TokenBuffer _tokens;

        private int _pos;
        private bool _lineHasTokens;

        // Indent stack. A "virtual" level was pushed during error recovery without an INDENT, so popping it emits no DEDENT.
        private readonly List<int> _indents = [0];
        private readonly List<bool> _virtual = [false];

        // Positions of the open brackets, innermost last.
        private readonly List<int> _brackets = [];

        private Lexer(SourceText text, SourceFileId file, NameTable names, DiagnosticBag diags)
        {
            _src = text.Text;
            _file = file;
            _names = names;
            _diags = diags;
            _tokens = new TokenBuffer(Math.Max(16, _src.Length / 4));
        }

        public static TokenBuffer Lex(SourceText text, SourceFileId file, NameTable names, DiagnosticBag diags)
        {
            var lexer = new Lexer(text, file, names, diags);
            lexer.Run();
            return lexer._tokens;
        }

        private void Run()
        {
            bool atLineStart = true;
            while (true)
            {
                if (atLineStart)
                {
                    atLineStart = false;
                    if (_brackets.Count == 0 && !BeginLine()) break;
                }
                if (_pos >= _src.Length) break;

                char c = _src[_pos];
                switch (c)
                {
                    case ' ' or '\t' or '\f':
                        _pos++;
                        break;
                    case '\r' or '\n':
                        int n = LineBreakLength(_pos);
                        if (_brackets.Count == 0 && _lineHasTokens)
                        {
                            _tokens.Add(TokenKind.KdNewLine, _pos, n);
                            _lineHasTokens = false;
                        }
                        _pos += n;
                        atLineStart = true;
                        break;
                    case '#':
                        ScanHash();
                        break;
                    case '"':
                        ScanString();
                        break;
                    case >= '0' and <= '9':
                        ScanNumber();
                        break;
                    case '.' when _pos + 1 < _src.Length && IsDigit(_src[_pos + 1]):
                        ScanNumber();
                        break;
                    case '(' or '[':
                        _brackets.Add(_pos);
                        Emit(c == '(' ? TokenKind.KdLParen : TokenKind.KdLBracket, _pos, 1);
                        break;
                    case ')' or ']':
                        CloseBracket(c);
                        break;
                    case '*':
                        if (_pos + 1 < _src.Length && _src[_pos + 1] == '*') Emit(TokenKind.KdStarStar, _pos, 2);
                        else Emit(TokenKind.KdStar, _pos, 1);
                        break;
                    case '=': Emit(TokenKind.KdEquals, _pos, 1); break;
                    case '+': Emit(TokenKind.KdPlus, _pos, 1); break;
                    case '-': Emit(TokenKind.KdMinus, _pos, 1); break;
                    case '/':
                        if (_pos + 1 < _src.Length && _src[_pos + 1] == '/') Emit(TokenKind.KdSlashSlash, _pos, 2);
                        else Emit(TokenKind.KdSlash, _pos, 1);
                        break;
                    case '@': Emit(TokenKind.KdMatmul, _pos, 1); break;
                    case '.': Emit(TokenKind.KdDot, _pos, 1); break;
                    case ',': Emit(TokenKind.KdComma, _pos, 1); break;
                    case ':': Emit(TokenKind.KdColon, _pos, 1); break;
                    case '|': Emit(TokenKind.KdPipe, _pos, 1); break;
                    case '?': Emit(TokenKind.KdQuestion, _pos, 1); break;
                    default:
                        if (IsNameStart(c)) ScanName();
                        else BadCharacter();
                        break;
                }
            }
            Finish();
        }

        // ── Offside rule ──────────────────────────────────────────────

        /// <summary>
        /// Skips blank and comment-only lines, then applies the indentation of the next real line.
        /// Returns false at end of file.
        /// </summary>
        private bool BeginLine()
        {
            while (true)
            {
                int col = 0, tabAt = -1;
                while (_pos < _src.Length)
                {
                    char c = _src[_pos];
                    if (c == ' ' || c == '\f') col++;
                    else if (c == '\t') { if (tabAt < 0) tabAt = _pos; col += TabWidth; }
                    else break;
                    _pos++;
                }

                if (_pos >= _src.Length) return false;

                char first = _src[_pos];
                if (first == '\r' || first == '\n')
                {
                    _pos += LineBreakLength(_pos);
                    continue;
                }
                if (first == '#' && !IsDirectiveAt(_pos))
                {
                    SkipToLineEnd();
                    continue;
                }

                if (tabAt >= 0) Report("H-0100-0008", tabAt, 1);
                Indent(col, _pos);
                return true;
            }
        }

        private void Indent(int col, int at)
        {
            int top = _indents[^1];
            if (col > top)
            {
                if (_tokens.Count == 0)
                {
                    // The first line of a file has nothing to be nested under.
                    Report("H-0100-0005", at, 0, "unexpected indent");
                    Push(col, isVirtual: true);
                    return;
                }
                Push(col, isVirtual: false);
                _tokens.Add(TokenKind.KdIndent, at, 0);
                return;
            }

            while (col < _indents[^1])
            {
                if (_indents[^2] >= col)
                {
                    Pop(at);
                    continue;
                }
                // Dedented to a column between two levels, which no enclosing block uses. Report it and re-anchor the
                // inner block at this column, so the line stays in the block it was meant for and later lines at
                // the same column don't report again.
                Report("H-0100-0006", at, 0);
                _indents[^1] = col;
            }
        }

        private void Push(int col, bool isVirtual)
        {
            _indents.Add(col);
            _virtual.Add(isVirtual);
        }

        private void Pop(int at)
        {
            if (!_virtual[^1]) _tokens.Add(TokenKind.KdDedent, at, 0);
            _indents.RemoveAt(_indents.Count - 1);
            _virtual.RemoveAt(_virtual.Count - 1);
        }

        private void Finish()
        {
            int end = _src.Length;
            if (_lineHasTokens) _tokens.Add(TokenKind.KdNewLine, end, 0);
            foreach (var open in _brackets) Report("H-0100-0010", open, 1);
            _brackets.Clear();
            while (_indents.Count > 1) Pop(end);
            _tokens.Add(TokenKind.KdEoF, end, 0);
        }

        // ── Tokens ────────────────────────────────────────────────────

        private void Emit(TokenKind kind, int start, int length, NameId name = default)
        {
            _tokens.Add(new Token(kind, start, length, name));
            _lineHasTokens = true;
            _pos = start + length;
        }

        private void ScanName()
        {
            int start = _pos;
            int p = _pos + 1;
            while (p < _src.Length && IsNameChar(_src[p])) p++;

            var word = _src.AsSpan(start, p - start);
            var kind = KeywordTable.Lookup(word);
            Emit(kind, start, p - start, kind == TokenKind.KdName ? _names.Intern(word) : default);
        }

        /// <summary>A string is <c>"..."</c> on one line, with no escapes. The token span includes the quotes.</summary>
        private void ScanString()
        {
            int start = _pos;
            int p = _pos + 1;
            while (p < _src.Length && _src[p] != '"' && _src[p] != '\n' && _src[p] != '\r') p++;

            if (p < _src.Length && _src[p] == '"')
            {
                Emit(TokenKind.KdStringLiteral, start, p + 1 - start);
                return;
            }
            Report("H-0100-0002", start, p - start);
            Emit(TokenKind.KdError, start, p - start);
        }

        private void CloseBracket(char c)
        {
            var kind = c == ')' ? TokenKind.KdRParen : TokenKind.KdRBracket;
            if (_brackets.Count == 0)
            {
                Report("H-0100-0009", _pos, 1, $"unmatched closing bracket '{c}'");
            }
            else
            {
                int open = _brackets[^1];
                _brackets.RemoveAt(_brackets.Count - 1);
                char expected = _src[open] == '(' ? ')' : ']';
                if (c != expected)
                    Report("H-0100-0011", _pos, 1, $"'{c}' does not match '{_src[open]}' (expected '{expected}')");
            }
            Emit(kind, _pos, 1);
        }

        private void BadCharacter()
        {
            char c = _src[_pos];
            bool pair = char.IsHighSurrogate(c) && _pos + 1 < _src.Length && char.IsLowSurrogate(_src[_pos + 1]);
            int len = pair ? 2 : 1;
            string shown =
                pair ? $"U+{char.ConvertToUtf32(c, _src[_pos + 1]):X4}" :
                c < ' ' || c == '\x7F' || char.IsSurrogate(c) || char.IsWhiteSpace(c) ? $"U+{(int)c:X4}" :
                $"'{c}'";
            Report("H-0100-0001", _pos, len, $"unexpected character {shown}");
            Emit(TokenKind.KdError, _pos, len);
        }

        // ── Comments and directives ───────────────────────────────────

        /// <summary>
        /// <c>#compiler</c> and <c>#pragma</c>, with the word directly after <c>#</c> and not followed by a name
        /// character, are directive tokens (span includes the <c>#</c>); the rest of the line lexes normally.
        /// Any other <c>#</c> starts a comment to the end of the line.
        /// </summary>
        private void ScanHash()
        {
            var kind = DirectiveAt(_pos, out int length);
            if (kind == TokenKind.KdError) SkipToLineEnd();
            else Emit(kind, _pos, length);
        }

        private bool IsDirectiveAt(int pos) => DirectiveAt(pos, out _) != TokenKind.KdError;

        private TokenKind DirectiveAt(int pos, out int length)
        {
            length = 0;
            int p = pos + 1;
            int end = p;
            while (end < _src.Length && IsNameChar(_src[end])) end++;

            var word = _src.AsSpan(p, end - p);
            var kind = word.SequenceEqual("compiler") ? TokenKind.KdCompiler
                     : word.SequenceEqual("pragma") ? TokenKind.KdPragma
                     : TokenKind.KdError;
            if (kind != TokenKind.KdError) length = end - pos;
            return kind;
        }

        private void SkipToLineEnd()
        {
            while (_pos < _src.Length && _src[_pos] != '\n' && _src[_pos] != '\r') _pos++;
        }

        // ── Helpers ───────────────────────────────────────────────────

        private int LineBreakLength(int pos) =>
            _src[pos] == '\r' && pos + 1 < _src.Length && _src[pos + 1] == '\n' ? 2 : 1;

        private void Report(string code, int start, int length, string? message = null) =>
            _diags.Report(code, new SourceLocation(_file, new TextSpan(start, length)), message);

        private static bool IsDigit(char c) => (uint)(c - '0') <= 9;
        private static bool IsNameStart(char c) => (uint)((c | 0x20) - 'a') <= 'z' - 'a' || c == '_';
        private static bool IsNameChar(char c) => IsNameStart(c) || IsDigit(c);
    }
}
