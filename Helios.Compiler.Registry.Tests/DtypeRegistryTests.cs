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

        [Fact]
        public void EveryDtypeKeywordMapsToItsNamedDtype()
        {
            foreach (var (name, id) in DtypeRegistry.DTypeRegistry)
            {
                var kind = KeywordRegistry.TokenRegistry[name];
                Assert.True(DtypeRegistry.TryFromToken(kind, out var d), $"{name} ({kind}) has no dtype");
                Assert.Equal(id, (byte)d);
            }
        }

        [Fact]
        public void NameRoundTripsEveryDtype()
        {
            foreach (var d in Enum.GetValues<Dtype>())
                Assert.Equal((byte)d, DtypeRegistry.DTypeRegistry[DtypeRegistry.Name(d)]);
            Assert.Equal(DtypeRegistry.DTypeRegistry.Count, Enum.GetValues<Dtype>().Length);
        }

        [Theory]
        [InlineData(TokenKind.KdF16, Dtype.Float16)]
        [InlineData(TokenKind.KdBf16, Dtype.BFloat16)]
        [InlineData(TokenKind.KdF32, Dtype.Float32)]
        [InlineData(TokenKind.KdF64, Dtype.Float64)]
        public void ShortPrecisionSpellingsMap(TokenKind kind, Dtype expected)
        {
            Assert.True(DtypeRegistry.TryFromToken(kind, out var d));
            Assert.Equal(expected, d);
        }

        [Theory]
        [InlineData(TokenKind.KdInt4Arg)]
        [InlineData(TokenKind.KdInt8Arg)]
        [InlineData(TokenKind.KdTensor)]
        [InlineData(TokenKind.KdIntType)]
        [InlineData(TokenKind.KdError)]
        public void NonDtypeKindsDoNotMap(TokenKind kind) => Assert.False(DtypeRegistry.TryFromToken(kind, out _));
    }
}
