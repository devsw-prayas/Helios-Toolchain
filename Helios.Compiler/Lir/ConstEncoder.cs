using System.Buffers.Binary;
using Helios.Compiler.Fir;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Lir
{
    /// <summary>Encodes a compile-time scalar as one little-endian tensor element. Floats round to nearest, ties to even.</summary>
    public static class ConstEncoder
    {
        /// <summary>Writes <paramref name="v"/> to <paramref name="dst"/> and returns the bytes written.</summary>
        public static int Write(ScalarValue v, Dtype dtype, Span<byte> dst)
        {
            switch (dtype)
            {
                case Dtype.Float64: BinaryPrimitives.WriteDoubleLittleEndian(dst, v.AsFloat); return 8;
                case Dtype.Float32 or Dtype.Tf32: BinaryPrimitives.WriteSingleLittleEndian(dst, (float)v.AsFloat); return 4;
                case Dtype.Float16: BinaryPrimitives.WriteHalfLittleEndian(dst, (Half)v.AsFloat); return 2;
                case Dtype.BFloat16: BinaryPrimitives.WriteUInt16LittleEndian(dst, (ushort)Small(v.AsFloat, 8, 7, 0x7FC0, 0x7F80)); return 2;
                case Dtype.Float8E4M3: dst[0] = (byte)Small(v.AsFloat, 4, 3, 0x7F, 0x7F); return 1;
                case Dtype.Float8E5M2: dst[0] = (byte)Small(v.AsFloat, 5, 2, 0x7E, 0x7C); return 1;
            }

            long i = v.IsInt ? v.Int : throw new ArgumentException($"{v} is not an int, so it has no {dtype} encoding");
            switch (dtype)
            {
                case Dtype.Int64: BinaryPrimitives.WriteInt64LittleEndian(dst, i); return 8;
                case Dtype.Int32: BinaryPrimitives.WriteInt32LittleEndian(dst, checked((int)i)); return 4;
                case Dtype.Int16: BinaryPrimitives.WriteInt16LittleEndian(dst, checked((short)i)); return 2;
                case Dtype.Int8: dst[0] = (byte)checked((sbyte)i); return 1;
                case Dtype.UInt8: dst[0] = checked((byte)i); return 1;
                case Dtype.Bool: dst[0] = i != 0 ? (byte)1 : (byte)0; return 1;
                default: throw new ArgumentOutOfRangeException(nameof(dtype), dtype, null);
            }
        }

        /// <summary>
        /// The bits of a float format with a sign, <paramref name="exponentBits"/> and <paramref name="mantissaBits"/>.
        /// <paramref name="nan"/> and <paramref name="infinity"/> are its encodings without the sign; a format without
        /// infinity passes NaN for both.
        /// </summary>
        private static int Small(double v, int exponentBits, int mantissaBits, int nan, int infinity)
        {
            int sign = double.IsNegative(v) ? 1 << (exponentBits + mantissaBits) : 0;
            if (double.IsNaN(v)) return nan;
            double a = Math.Abs(v);
            if (a == 0) return sign;
            if (double.IsInfinity(a)) return sign | infinity;

            int bias = (1 << (exponentBits - 1)) - 1;
            int e = Math.Max(Math.ILogB(a), 1 - bias);
            // the mantissa with its hidden bit, an integer; a carry out of it moves into the exponent by itself
            long m = (long)Math.Round(Math.ScaleB(a, mantissaBits - e), MidpointRounding.ToEven);
            long bits = ((long)(e + bias - 1) << mantissaBits) + m;
            return sign | (int)Math.Min(bits, infinity);
        }
    }
}
