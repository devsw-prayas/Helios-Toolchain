using System.Globalization;

namespace Helios.Compiler.Fir
{
    /// <summary>
    /// Values of number literals, read from the source text of tokens the lexer has already validated: decimal and
    /// <c>0x</c> integers, decimal and scientific floats, and C99 hex floats (<c>0x1.8p3</c>).
    /// </summary>
    public static class Literals
    {
        /// <summary>False when the integer does not fit in an i64.</summary>
        public static bool TryInt(ReadOnlySpan<char> text, out long value)
        {
            value = 0;
            if (text.Length > 2 && text[0] == '0' && (text[1] | 0x20) == 'x')
            {
                if (!ulong.TryParse(text[2..], NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var u) || u > long.MaxValue)
                    return false;
                value = (long)u;
                return true;
            }
            return long.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value);
        }

        /// <summary>False when the float overflows to infinity.</summary>
        public static bool TryFloat(ReadOnlySpan<char> text, out double value)
        {
            if (text.Length > 2 && text[0] == '0' && (text[1] | 0x20) == 'x') value = HexFloat(text[2..]);
            else value = double.Parse(text, NumberStyles.Float, CultureInfo.InvariantCulture);
            return !double.IsInfinity(value);
        }

        // <hex>* ('.' <hex>*)? [pP] [+-]? <dec>+
        private static double HexFloat(ReadOnlySpan<char> s)
        {
            ulong mantissa = 0;
            int exponent = 0;
            int i = 0;
            bool afterDot = false;
            for (; i < s.Length && (s[i] | 0x20) != 'p'; i++)
            {
                if (s[i] == '.') { afterDot = true; continue; }
                int digit = HexDigit(s[i]);
                if (mantissa >> 60 == 0)
                {
                    mantissa = (mantissa << 4) | (uint)digit;
                    if (afterDot) exponent -= 4;
                }
                else if (!afterDot) exponent += 4; // digits past 64 bits only scale an integer part
            }
            int p = int.Parse(s[(i + 1)..], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
            return Math.ScaleB(mantissa, (int)Math.Clamp((long)exponent + p, int.MinValue / 2, int.MaxValue / 2));
        }

        private static int HexDigit(char c) => c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10;
    }
}
