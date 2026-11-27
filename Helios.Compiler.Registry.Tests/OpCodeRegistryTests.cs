namespace Helios.Compiler.Registry.Tests
{
    public class OpCodeRegistryTests
    {
        [Fact]
        public void NoDuplicateSubsetOpId()
        {
            var dups = OpCodeRegistry.OpcodeRegistry
                .GroupBy(kv => (kv.Value.Subset, kv.Value.OpId))
                .Where(g => g.Count() > 1)
                .Select(g => $"({g.Key.Subset:X2},{g.Key.OpId:X2}): {string.Join(", ", g.Select(kv => kv.Key))}")
                .ToList();

            Assert.True(dups.Count == 0, "Duplicate (subset, opId): " + string.Join("; ", dups));
        }

        [Fact]
        public void ReservedByteIsZero()
        {
            var bad = OpCodeRegistry.OpcodeRegistry
                .Where(kv => kv.Value.Reserved != 0)
                .Select(kv => kv.Key)
                .ToList();

            Assert.Empty(bad);
        }

        [Fact]
        public void NoOpcodeInReservedSubsetRange()
        {
            var bad = OpCodeRegistry.OpcodeRegistry
                .Where(kv => kv.Value.Subset >= 0x30)
                .Select(kv => kv.Key)
                .ToList();

            Assert.Empty(bad);
        }

        [Fact]
        public void OpCodeRoundTripsFields()
        {
            var op = new OpCode(0x15, 0x02, 0x07);

            Assert.Equal(0x15020700u, op.Value);
            Assert.Equal(0x15, op.Subset);
            Assert.Equal(0x02, op.OpId);
            Assert.Equal(0x07, op.Variant);
            Assert.Equal(0x00, op.Reserved);
            Assert.Equal("0x15020700", op.ToString());
        }

        [Theory]
        [InlineData("not", 0x08, 0x03)]
        [InlineData("fuse_begin", 0x13, 0x03)]
        [InlineData("fuse_wrap", 0x13, 0x04)]
        public void FormerCollisionsMovedToFreeIds(string name, byte subset, byte opId)
        {
            var op = OpCodeRegistry.OpcodeRegistry[name];

            Assert.Equal(subset, op.Subset);
            Assert.Equal(opId, op.OpId);
        }
    }
}
