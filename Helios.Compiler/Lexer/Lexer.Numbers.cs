using Helios.Compiler.Registry;

namespace Helios.Compiler.Lexer
{
    public sealed partial class Lexer
    {
        // ── Numbers ───────────────────────────────────────────────────
        //
        //   INT    := [0-9]+
        //           | '0' [xX] HEX+
        //   FLOAT  := [0-9]+ '.' [0-9]* EXP?
        //           | '.' [0-9]+ EXP?
        //           | [0-9]+ EXP
        //           | '0' [xX] HEX* ('.' HEX*)? PEXP      ; C99 hex float, at least one HEX digit
        //   EXP    := [eE] [+-]? [0-9]+
        //   PEXP   := [pP] [+-]? [0-9]+                    ; required for hex floats
        //
        // A number immediately followed by a name character (12abc, 1.5f) is one invalid literal. Values are not
        // parsed here; later stages read them from the token span.

        private void ScanNumber()
        {
            int start = _pos;
            if (_src[start] == '0' && start + 1 < _src.Length && (_src[start + 1] | 0x20) == 'x')
            {
                ScanHexNumber(start);
                return;
            }

            int p = SkipDigits(start);
            var kind = TokenKind.KdIntegerLiteral;
            if (p < _src.Length && _src[p] == '.')
            {
                kind = TokenKind.KdFloatingLiteral;
                p = SkipDigits(p + 1);
            }

            if (p < _src.Length && (_src[p] | 0x20) == 'e')
            {
                if (!TryExponent(p, out p))
                {
                    InvalidNumber(start, p, "exponent has no digits");
                    return;
                }
                kind = TokenKind.KdFloatingLiteral;
            }

            EndNumber(start, p, kind);
        }

        private void ScanHexNumber(int start)
        {
            int p = start + 2;
            int digitsStart = p;
            p = SkipHexDigits(p);
            int digits = p - digitsStart;

            bool hasDot = p < _src.Length && _src[p] == '.';
            if (hasDot)
            {
                int fracStart = p + 1;
                p = SkipHexDigits(fracStart);
                digits += p - fracStart;
            }

            if (digits == 0)
            {
                InvalidNumber(start, p, "hex literal has no digits");
                return;
            }

            if (p < _src.Length && (_src[p] | 0x20) == 'p')
            {
                if (!TryExponent(p, out p))
                {
                    InvalidNumber(start, p, "exponent has no digits");
                    return;
                }
                EndNumber(start, p, TokenKind.KdFloatingLiteral);
                return;
            }

            if (hasDot)
            {
                p = SkipNameChars(p);
                Report("H-0100-0012", start, p - start);
                Emit(TokenKind.KdError, start, p - start);
                return;
            }

            EndNumber(start, p, TokenKind.KdIntegerLiteral);
        }

        /// <summary>
        /// Reads <c>[eEpP] [+-]? [0-9]+</c> starting at the marker. On failure <paramref name="end"/> is just past the
        /// marker and sign, so the bad literal covers what was read.
        /// </summary>
        private bool TryExponent(int marker, out int end)
        {
            int p = marker + 1;
            if (p < _src.Length && (_src[p] == '+' || _src[p] == '-')) p++;
            int digits = SkipDigits(p);
            end = digits;
            return digits > p;
        }

        private void EndNumber(int start, int p, TokenKind kind)
        {
            if (p < _src.Length && IsNameChar(_src[p]))
            {
                InvalidNumber(start, p, null);
                return;
            }
            Emit(kind, start, p - start);
        }

        private void InvalidNumber(int start, int p, string? why)
        {
            p = SkipNameChars(p);
            var text = _src.AsSpan(start, p - start);
            Report("H-0100-0004", start, p - start,
                   why is null ? $"invalid number literal '{text}'" : $"invalid number literal '{text}': {why}");
            Emit(TokenKind.KdError, start, p - start);
        }

        private int SkipDigits(int p)
        {
            while (p < _src.Length && IsDigit(_src[p])) p++;
            return p;
        }

        private int SkipHexDigits(int p)
        {
            while (p < _src.Length && IsHexDigit(_src[p])) p++;
            return p;
        }

        private int SkipNameChars(int p)
        {
            while (p < _src.Length && IsNameChar(_src[p])) p++;
            return p;
        }

        private static bool IsHexDigit(char c) => IsDigit(c) || (uint)((c | 0x20) - 'a') <= 'f' - 'a';
    }
}
