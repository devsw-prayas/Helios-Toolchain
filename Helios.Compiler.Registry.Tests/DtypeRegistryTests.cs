namespace Helios.Compiler.Registry.Tests
{
    public class DtypeRegistryTests
    {
        [Fact]
        public void DtypeIdsAreUnique()
        {
            var dups = DtypeRegistry.DTypeRegistry
                .GroupBy(kv => kv.Value)
                .Where(g => g.Count() > 1)
                .Select(g => $"{g.Key:X2}: {string.Join(", ", g.Select(kv => kv.Key))}")
                .ToList();

            Assert.True(dups.Count == 0, "Duplicate dtype ids: " + string.Join("; ", dups));
        }

        [Theory]
        [InlineData("float16", 0x01)]
        [InlineData("bool", 0x09)]
        [InlineData("uint8", 0x0a)]
        [InlineData("float8_e4m3", 0x0b)]
        [InlineData("float8_e5m2", 0x0c)]
        public void DtypeHasExpectedId(string name, byte id)
        {
            Assert.Equal(id, DtypeRegistry.DTypeRegistry[name]);
        }

        [Fact]
        public void Float6TypoIsGone()
        {
            Assert.False(DtypeRegistry.DTypeRegistry.ContainsKey("float6"));
        }
    }
}
