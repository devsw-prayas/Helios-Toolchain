namespace Helios.Compiler.Hlx
{
    /// <summary>Element sizes for the dtype ids in DtypeRegistry.</summary>
    public static class DtypeInfo
    {
        // index = dtype id: float32 float16 bfloat16 float64 int8 int16 int32 int64 tf32 bool uint8 float8_e4m3 float8_e5m2
        private static ReadOnlySpan<byte> Sizes => [4, 2, 2, 8, 1, 2, 4, 8, 4, 1, 1, 1, 1];

        public static bool IsKnown(byte dtype) => dtype < Sizes.Length;

        public static int SizeOf(byte dtype) =>
            dtype < Sizes.Length ? Sizes[dtype] : throw new ArgumentOutOfRangeException(nameof(dtype), $"unknown dtype id 0x{dtype:X2}");
    }
}
