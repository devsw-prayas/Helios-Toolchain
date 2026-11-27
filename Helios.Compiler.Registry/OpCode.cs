namespace Helios.Compiler.Registry
{
    /// <summary>
    /// 4-byte opcode: <c>subset:8 &lt;&lt; 24 | opId:8 &lt;&lt; 16 | variant:8 &lt;&lt; 8 | reserved:8</c>.
    /// The magic number and version live once in the file header (<see cref="HlxFormat"/>), never per opcode.
    /// </summary>
    public readonly struct OpCode(byte subset, byte opId, byte variant = 0) : IEquatable<OpCode>
    {
        private readonly uint _v = ((uint)subset << 24) | ((uint)opId << 16) | ((uint)variant << 8);

        public uint Value => _v;
        public byte Subset => (byte)(_v >> 24);
        public byte OpId => (byte)(_v >> 16);
        public byte Variant => (byte)(_v >> 8);
        public byte Reserved => (byte)_v;

        public bool Equals(OpCode other) => _v == other._v;
        public override bool Equals(object? obj) => obj is OpCode other && Equals(other);
        public override int GetHashCode() => (int)_v;

        public static bool operator ==(OpCode left, OpCode right) => left._v == right._v;
        public static bool operator !=(OpCode left, OpCode right) => left._v != right._v;

        public override string ToString() => $"0x{_v:X8}";
    }
}
