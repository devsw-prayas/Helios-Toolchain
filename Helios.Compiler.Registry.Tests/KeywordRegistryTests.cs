namespace Helios.Compiler.Registry.Tests
{
    public class KeywordRegistryTests
    {
        [Theory]
        [InlineData("int", TokenKind.KdIntType)]
        [InlineData("float", TokenKind.KdFloatType)]
        [InlineData("bool", TokenKind.KdBool)]
        [InlineData("uint8", TokenKind.KdUInt8)]
        [InlineData("float8_e4m3", TokenKind.KdFloat8E4M3)]
        [InlineData("float8_e5m2", TokenKind.KdFloat8E5M2)]
        [InlineData("hash", TokenKind.KdHash)]
        [InlineData("int8", TokenKind.KdInt8Arg)]
        public void KeywordMapsToKind(string word, TokenKind kind) =>
            Assert.Equal(kind, KeywordRegistry.TokenRegistry[word]);

        [Fact]
        public void LookupIsCaseSensitive() => Assert.False(KeywordRegistry.TokenRegistry.ContainsKey("Model"));

        [Fact]
        public void EveryKeywordIsAValidNameAndKindsAreUnique()
        {
            var seen = new HashSet<TokenKind>();
            foreach (var (word, kind) in KeywordRegistry.TokenRegistry)
            {
                Assert.Matches("^[a-zA-Z_][a-zA-Z0-9_]*$", word);
                Assert.True(seen.Add(kind), $"{kind} mapped twice");
            }
        }

        [Fact]
        public void OriginalKindValuesAreStable()
        {
            // TokenKind is append-only: these values must never move.
            Assert.Equal(0, (int)TokenKind.KdNewLine);
            Assert.Equal(4, (int)TokenKind.KdName);
            Assert.True(TokenKind.KdStarStar > TokenKind.KdError);
            Assert.True(TokenKind.KdFloat8E5M2 > TokenKind.KdStarStar);
        }
    }
}
