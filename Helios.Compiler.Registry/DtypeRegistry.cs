using System.Collections.Frozen;

namespace Helios.Compiler.Registry
{
    /// <summary>Tensor element types. The byte value is the dtype id written to the .hlx image.</summary>
    public enum Dtype : byte
    {
        Float32 = 0x00,
        Float16 = 0x01,
        BFloat16 = 0x02,
        Float64 = 0x03,
        Int8 = 0x04,
        Int16 = 0x05,
        Int32 = 0x06,
        Int64 = 0x07,
        Tf32 = 0x08,
        Bool = 0x09,
        UInt8 = 0x0a,
        Float8E4M3 = 0x0b,
        Float8E5M2 = 0x0c,
    }

    public static class DtypeRegistry
    {
        public static readonly FrozenDictionary<string, byte> DTypeRegistry;

        static DtypeRegistry()
        {
            DTypeRegistry = new Dictionary<string, byte>
            {
                ["float32"] = 0x00,
                ["float16"] = 0x01,
                ["bfloat16"] = 0x02,
                ["float64"] = 0x03,
                ["int8"] = 0x04,
                ["int16"] = 0x05,
                ["int32"] = 0x06,
                ["int64"] = 0x07,
                ["tf32"] = 0x08,
                ["bool"] = 0x09,
                ["uint8"] = 0x0a,
                ["float8_e4m3"] = 0x0b,
                ["float8_e5m2"] = 0x0c
            }.ToFrozenDictionary(StringComparer.Ordinal);
        }

        /// <summary>
        /// The dtype a keyword token names. Covers the type-hint keywords (<c>float32</c>, <c>bool</c>, ...) and the
        /// short precision spellings used in directives (<c>f16</c>, <c>bf16</c>, <c>f32</c>, <c>f64</c>). False for
        /// every other kind, including <c>int4</c>, which has no dtype.
        /// </summary>
        public static bool TryFromToken(TokenKind kind, out Dtype dtype)
        {
            switch (kind)
            {
                case TokenKind.KdFloat32: case TokenKind.KdF32: dtype = Dtype.Float32; return true;
                case TokenKind.KdFloat16: case TokenKind.KdF16: dtype = Dtype.Float16; return true;
                case TokenKind.KdBFloat16: case TokenKind.KdBf16: dtype = Dtype.BFloat16; return true;
                case TokenKind.KdFloat64: case TokenKind.KdF64: dtype = Dtype.Float64; return true;
                case TokenKind.KdInt8: dtype = Dtype.Int8; return true;
                case TokenKind.KdInt16: dtype = Dtype.Int16; return true;
                case TokenKind.KdInt32: dtype = Dtype.Int32; return true;
                case TokenKind.KdInt64: dtype = Dtype.Int64; return true;
                case TokenKind.KdTf32: dtype = Dtype.Tf32; return true;
                case TokenKind.KdBool: dtype = Dtype.Bool; return true;
                case TokenKind.KdUInt8: dtype = Dtype.UInt8; return true;
                case TokenKind.KdFloat8E4M3: dtype = Dtype.Float8E4M3; return true;
                case TokenKind.KdFloat8E5M2: dtype = Dtype.Float8E5M2; return true;
                default: dtype = default; return false;
            }
        }

        /// <summary>The source spelling of a dtype, e.g. <see cref="Dtype.Float32"/> → "float32".</summary>
        public static string Name(Dtype dtype) => dtype switch
        {
            Dtype.Float32 => "float32",
            Dtype.Float16 => "float16",
            Dtype.BFloat16 => "bfloat16",
            Dtype.Float64 => "float64",
            Dtype.Int8 => "int8",
            Dtype.Int16 => "int16",
            Dtype.Int32 => "int32",
            Dtype.Int64 => "int64",
            Dtype.Tf32 => "tf32",
            Dtype.Bool => "bool",
            Dtype.UInt8 => "uint8",
            Dtype.Float8E4M3 => "float8_e4m3",
            Dtype.Float8E5M2 => "float8_e5m2",
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "unknown dtype"),
        };
    }
}