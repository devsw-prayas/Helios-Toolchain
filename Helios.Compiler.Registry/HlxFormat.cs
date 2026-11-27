namespace Helios.Compiler.Registry
{
    /// <summary>File-level constants of the .hlx binary format. These appear once, in the header.</summary>
    public static class HlxFormat
    {
        /// <summary>"IOTA" as a little-endian u32.</summary>
        public const uint Magic = 0x494F5441u;

        public const byte Major = 2;
        public const byte Minor = 1;
    }
}
