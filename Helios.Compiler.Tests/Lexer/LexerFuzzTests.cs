using System.Text;
using static Helios.Compiler.Tests.Lexer.LexHelper;

namespace Helios.Compiler.Tests.Lexer
{
    public class LexerFuzzTests
    {
        // Weighted towards characters that matter to the lexer so the interesting paths get hit often.
        private const string Alphabet = "    \t\n\n\r#\"()[]=+-*/@.,:|_0123456789xXeEpPabcfz$!\\\u00e9\u0001\uD800";

        [Fact]
        public void RandomCharactersNeverThrowAndStayWellFormed()
        {
            var rng = new Random(20261127);
            var sb = new StringBuilder();
            for (int i = 0; i < 3000; i++)
            {
                sb.Clear();
                int len = rng.Next(0, 200);
                for (int j = 0; j < len; j++) sb.Append(Alphabet[rng.Next(Alphabet.Length)]);
                Check(sb.ToString());
            }
        }

        [Fact]
        public void RandomBytesNeverThrowAndStayWellFormed()
        {
            var rng = new Random(7);
            for (int i = 0; i < 1000; i++)
            {
                var bytes = new byte[rng.Next(0, 300)];
                rng.NextBytes(bytes);
                Check(Encoding.UTF8.GetString(bytes));
                Check(Encoding.Latin1.GetString(bytes));
            }
        }

        [Fact]
        public void MutatedFullExampleStaysWellFormed()
        {
            const string seed = "model A:\n    init(n: int):\n        self.w = param()\n    forward(x: tensor[float32, (b, 512)]):\n        return x @ self.w\n    backward() = default\n";
            var rng = new Random(42);
            for (int i = 0; i < 2000; i++)
            {
                var chars = seed.ToCharArray();
                for (int k = rng.Next(1, 6); k > 0; k--) chars[rng.Next(chars.Length)] = Alphabet[rng.Next(Alphabet.Length)];
                Check(new string(chars));
            }
        }

        private static void Check(string source)
        {
            var r = Lex(source);
            AssertWellFormed(r.Tokens);
            foreach (var t in r.Tokens.AsSpan())
                Assert.True(t.End <= source.Length);
        }
    }
}
