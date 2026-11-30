using Helios.Compiler.Registry;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Tests.Parser;

namespace Helios.Compiler.Tests.Lexer
{
    /// <summary>
    /// Every dtype in <see cref="DtypeRegistry"/> must lex as its own dtype keyword kind, parse in a type hint and print
    /// back under the same name. Guards against a dtype word being claimed by another keyword (int8 once lexed as the
    /// quantize argument kind, so <see cref="TokenKind.KdInt8"/> was never emitted).
    /// </summary>
    public class DtypeTokenTests
    {
        private static readonly TokenKind[] DtypeKinds =
        [
            TokenKind.KdFloat16, TokenKind.KdBFloat16, TokenKind.KdFloat32, TokenKind.KdFloat64, TokenKind.KdTf32,
            TokenKind.KdInt8, TokenKind.KdInt16, TokenKind.KdInt32, TokenKind.KdInt64,
            TokenKind.KdBool, TokenKind.KdUInt8, TokenKind.KdFloat8E4M3, TokenKind.KdFloat8E5M2,
        ];

        public static TheoryData<string> Dtypes()
        {
            var data = new TheoryData<string>();
            foreach (var name in DtypeRegistry.DTypeRegistry.Keys.Order(StringComparer.Ordinal)) data.Add(name);
            return data;
        }

        [Theory]
        [MemberData(nameof(Dtypes))]
        public void DtypeLexesAsItsDtypeKind(string dtype)
        {
            var r = LexHelper.Lex(dtype + "\n");
            Assert.Equal("", r.Codes);
            var kind = r.Tokens.AsSpan()[0].Kind;
            Assert.Contains(kind, DtypeKinds);
            Assert.Equal(dtype, AstPrinter.DtypeText(kind));
        }

        [Theory]
        [MemberData(nameof(Dtypes))]
        public void DtypeParsesInATypeHint(string dtype)
        {
            var r = ParseHelper.Unit(
                $"model M:\n    init():\n        self.s = 1\n    forward(x: tensor[{dtype}, (4, 8)]):\n        return x\n    backward() = default\n");
            Assert.Equal("", r.Codes);
            Assert.Contains($"(x (tensor {dtype} 4 8))", r.Printed);
        }

        [Fact]
        public void DtypeKindsAndRegistryNamesAreOneToOne()
        {
            var lexed = new HashSet<TokenKind>();
            foreach (var name in DtypeRegistry.DTypeRegistry.Keys)
                Assert.True(lexed.Add(LexHelper.Lex(name + "\n").Tokens.AsSpan()[0].Kind), $"{name} shares a kind");
            Assert.Equal(DtypeKinds.Order(), lexed.Order());
        }

        [Fact]
        public void Int8ArgKindIsNeverEmitted()
        {
            foreach (var (_, kind) in KeywordRegistry.TokenRegistry)
                Assert.NotEqual(TokenKind.KdInt8Arg, kind);
        }
    }
}
