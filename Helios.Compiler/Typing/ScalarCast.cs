using Helios.Compiler.Fir;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Typing
{
    /// <summary>
    /// The rules for a compile-time scalar used as a tensor operand: it becomes a rank-0 constant of the tensor's
    /// dtype, and the tensor is never promoted. An int goes into any dtype it fits; a float goes only into a float
    /// dtype, where losing precision is fine but overflowing to infinity is not.
    /// </summary>
    public static class ScalarCast
    {
        /// <summary>Null when <paramref name="v"/> can be stored as <paramref name="d"/>, else why not.</summary>
        public static string? Check(ScalarValue v, Dtype d)
        {
            if (DtypeClassRegistry.IsFloat(d))
            {
                double x = v.AsFloat;
                if (double.IsNaN(x) || Math.Abs(x) <= MaxFinite(d)) return null;
                return $"{v} overflows {DtypeRegistry.Name(d)}, whose largest value is {MaxFinite(d):R}";
            }
            if (!v.IsInt) return $"the float {v} cannot become a {DtypeRegistry.Name(d)} tensor; use an int value or a float tensor";

            var (min, max) = IntRange(d);
            if (v.Int >= min && v.Int <= max) return null;
            return $"{v} is out of range for {DtypeRegistry.Name(d)} ({min} to {max})";
        }

        private static double MaxFinite(Dtype d) => d switch
        {
            Dtype.Float16 => 65504,
            Dtype.BFloat16 => 3.3895313892515355e38,
            Dtype.Float8E4M3 => 448,
            Dtype.Float8E5M2 => 57344,
            Dtype.Float32 or Dtype.Tf32 => float.MaxValue,
            _ => double.MaxValue,
        };

        private static (long Min, long Max) IntRange(Dtype d) => d switch
        {
            Dtype.Bool => (0, 1),
            Dtype.UInt8 => (byte.MinValue, byte.MaxValue),
            Dtype.Int8 => (sbyte.MinValue, sbyte.MaxValue),
            Dtype.Int16 => (short.MinValue, short.MaxValue),
            Dtype.Int32 => (int.MinValue, int.MaxValue),
            _ => (long.MinValue, long.MaxValue),
        };
    }
}
