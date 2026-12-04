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
    }
}