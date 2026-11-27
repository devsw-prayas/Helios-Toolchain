using System.Runtime.InteropServices;

namespace Helios.Compiler.Hlx
{
    /// <summary>Section kinds, in the order the writer lays them out.</summary>
    public enum SectionKind : uint
    {
        StrTab = 1,
        DimPool = 2,
        Tensors = 3,
        Attrs = 4,
        Consts = 5,
        Operands = 6,
        Code = 7,
    }

    public enum TensorRole : byte
    {
        Input = 0,
        Param = 1,
        Const = 2,
        Temp = 3,
        Output = 4,
        Grad = 5,
    }

    public static class HlxLayout
    {
        /// <summary>Sentinel for "none" in alias_of, attr_off and const_off.</summary>
        public const uint None = 0xFFFFFFFFu;

        public const int Alignment = 8;
        public const int HeaderSize = 32;
        public const int SectionEntrySize = 24;
        public const int TensorEntrySize = 24;
        public const int InstSize = 16;
        public const int SectionCount = 7;

        /// <summary>The section table always starts right after the header.</summary>
        public const int SectionTableOffset = HeaderSize;

        public static int Align(int n) => (n + (Alignment - 1)) & ~(Alignment - 1);
        public static long Align(long n) => (n + (Alignment - 1)) & ~(long)(Alignment - 1);
    }

    /// <summary>File header (32 B). Every multi-byte field is little-endian on disk.</summary>
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct HlxHeader
    {
        public uint Magic;
        public byte Major;
        public byte Minor;
        public ushort Flags;
        public uint SectionCount;
        public uint Reserved;
        public ulong SectionTableOff;
        public ulong FileSize;
    }

    /// <summary>One section table row (24 B). Offset is absolute. Size is unpadded bytes.</summary>
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct SectionEntry
    {
        public uint Kind;
        public uint Count;
        public ulong Offset;
        public ulong Size;
    }

    /// <summary>
    /// One tensor (24 B). The SSA id is the index in TENSORS.
    /// NameStr is a byte offset into STRTAB. DimsOff is an element index into DIMPOOL.
    /// ConstOff is a byte offset into CONSTS.
    /// </summary>
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct TensorEntry
    {
        public uint NameStr;
        public byte Dtype;
        public byte Rank;
        public byte Layout;
        public byte Role;
        public uint DimsOff;
        public uint ConstOff;
        public uint ConstSize;
        public uint AliasOf;
    }

    /// <summary>
    /// One instruction (16 B). OperandOff is an element index into OPERANDS; outputs come first, then inputs.
    /// AttrOff is a byte offset into ATTRS.
    /// </summary>
    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct Inst
    {
        public uint Opcode;
        public uint OperandOff;
        public ushort NIn;
        public byte NOut;
        public byte Flags;
        public uint AttrOff;
    }
}
