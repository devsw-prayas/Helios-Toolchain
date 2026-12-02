using System.Globalization;
using Helios.Compiler.Syntax.Ast;

namespace Helios.Compiler.Fir
{
    /// <summary>A compile-time scalar: an i64 or an f64.</summary>
    public readonly record struct ScalarValue
    {
        private ScalarValue(bool isInt, long i, double f)
        {
            IsInt = isInt;
            Int = i;
            Float = f;
        }

        public bool IsInt { get; }
        public long Int { get; }
        public double Float { get; }

        public static ScalarValue OfInt(long v) => new(true, v, 0);
        public static ScalarValue OfFloat(double v) => new(false, 0, v);

        /// <summary>The value as an f64, converting an int.</summary>
        public double AsFloat => IsInt ? Int : Float;

        /// <summary>An int prints plainly; a float always shows it is one (<c>1.0</c>, <c>1E-05</c>).</summary>
        public override string ToString()
        {
            if (IsInt) return Int.ToString(CultureInfo.InvariantCulture);
            var s = Float.ToString("R", CultureInfo.InvariantCulture);
            return s.AsSpan().IndexOfAny(".EN") >= 0 || s.Contains("Infinity") ? s : s + ".0";
        }
    }

    /// <summary>Why a fold failed. Each maps to one scalar-folder diagnostic.</summary>
    public enum FoldError : byte { None, DivideByZero, Overflow, InexactDivision, Domain }

    /// <summary>
    /// Scalar arithmetic with the language's rules: int op int stays int (checked for overflow), anything with a float
    /// is float, <c>/</c> on two ints must divide exactly, <c>//</c> floors, and <c>**</c> on two ints needs a
    /// non-negative exponent to stay int.
    /// </summary>
    public static class ScalarMath
    {
        public static FoldError Binary(BinaryOp op, ScalarValue a, ScalarValue b, out ScalarValue result)
        {
            result = default;
            if (a.IsInt && b.IsInt) return IntBinary(op, a.Int, b.Int, out result);

            double x = a.AsFloat, y = b.AsFloat;
            double r;
            switch (op)
            {
                case BinaryOp.Add: r = x + y; break;
                case BinaryOp.Sub: r = x - y; break;
                case BinaryOp.Mul: r = x * y; break;
                case BinaryOp.Div:
                    if (y == 0) return FoldError.DivideByZero;
                    r = x / y;
                    break;
                case BinaryOp.FloorDiv:
                    if (y == 0) return FoldError.DivideByZero;
                    r = Math.Floor(x / y);
                    break;
                case BinaryOp.Pow:
                    r = Math.Pow(x, y);
                    if (double.IsNaN(r)) return FoldError.Domain;
                    break;
                default:
                    return FoldError.Domain; // '@' has no scalar meaning
            }
            if (double.IsInfinity(r) || double.IsNaN(r)) return FoldError.Overflow;
            result = ScalarValue.OfFloat(r);
            return FoldError.None;
        }

        private static FoldError IntBinary(BinaryOp op, long x, long y, out ScalarValue result)
        {
            result = default;
            try
            {
                long r;
                switch (op)
                {
                    case BinaryOp.Add: r = checked(x + y); break;
                    case BinaryOp.Sub: r = checked(x - y); break;
                    case BinaryOp.Mul: r = checked(x * y); break;
                    case BinaryOp.Div:
                        if (y == 0) return FoldError.DivideByZero;
                        if (x % y != 0) return FoldError.InexactDivision;
                        r = checked(x / y);
                        break;
                    case BinaryOp.FloorDiv:
                        if (y == 0) return FoldError.DivideByZero;
                        r = checked(x / y);
                        if ((x % y != 0) && ((x < 0) != (y < 0))) r--;
                        break;
                    case BinaryOp.Pow:
                        if (y < 0)
                        {
                            if (x == 0) return FoldError.DivideByZero;
                            result = ScalarValue.OfFloat(Math.Pow(x, y));
                            return FoldError.None;
                        }
                        if (x is 0 or 1) { r = y == 0 ? 1 : x; break; }
                        if (x == -1) { r = (y & 1) == 0 ? 1 : -1; break; }
                        // |x| >= 2 overflows within 63 steps, so this loop is short
                        r = 1;
                        for (long i = 0; i < y; i++) r = checked(r * x);
                        break;
                    default:
                        return FoldError.Domain;
                }
                result = ScalarValue.OfInt(r);
                return FoldError.None;
            }
            catch (OverflowException)
            {
                return FoldError.Overflow;
            }
        }

        public static FoldError Negate(ScalarValue a, out ScalarValue result)
        {
            result = default;
            if (!a.IsInt)
            {
                result = ScalarValue.OfFloat(-a.Float);
                return FoldError.None;
            }
            if (a.Int == long.MinValue) return FoldError.Overflow;
            result = ScalarValue.OfInt(-a.Int);
            return FoldError.None;
        }

        /// <summary>
        /// <c>sqrt</c>, <c>log</c>, <c>exp</c> give a float; <c>abs</c> keeps the operand's kind; <c>floor</c> and
        /// <c>ceil</c> give an int.
        /// </summary>
        public static FoldError Call(ScalarFunc f, ScalarValue a, out ScalarValue result)
        {
            result = default;
            double x = a.AsFloat;
            switch (f)
            {
                case ScalarFunc.Abs:
                    if (a.IsInt)
                    {
                        if (a.Int == long.MinValue) return FoldError.Overflow;
                        result = ScalarValue.OfInt(Math.Abs(a.Int));
                        return FoldError.None;
                    }
                    result = ScalarValue.OfFloat(Math.Abs(x));
                    return FoldError.None;
                case ScalarFunc.Floor or ScalarFunc.Ceil:
                {
                    if (a.IsInt) { result = a; return FoldError.None; }
                    double r = f == ScalarFunc.Floor ? Math.Floor(x) : Math.Ceiling(x);
                    if (double.IsNaN(r) || r < long.MinValue || r >= 9.2233720368547758E18) return FoldError.Overflow;
                    result = ScalarValue.OfInt((long)r);
                    return FoldError.None;
                }
                case ScalarFunc.Sqrt:
                    if (x < 0) return FoldError.Domain;
                    result = ScalarValue.OfFloat(Math.Sqrt(x));
                    return FoldError.None;
                case ScalarFunc.Log:
                    if (x <= 0) return FoldError.Domain;
                    result = ScalarValue.OfFloat(Math.Log(x));
                    return FoldError.None;
                case ScalarFunc.Exp:
                {
                    double r = Math.Exp(x);
                    if (double.IsInfinity(r)) return FoldError.Overflow;
                    result = ScalarValue.OfFloat(r);
                    return FoldError.None;
                }
                default:
                    return FoldError.Domain;
            }
        }

        /// <summary>The code reported for a fold error.</summary>
        public static string Code(FoldError e) => e switch
        {
            FoldError.DivideByZero => "H-0400-0001",
            FoldError.Overflow => "H-0400-0002",
            FoldError.InexactDivision => "H-0400-0006",
            FoldError.Domain => "H-0400-0007",
            _ => throw new ArgumentOutOfRangeException(nameof(e)),
        };
    }

    /// <summary>The compile-time scalar functions.</summary>
    public enum ScalarFunc : byte { Sqrt, Log, Exp, Abs, Floor, Ceil }
}
