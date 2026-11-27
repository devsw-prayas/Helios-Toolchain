using static Helios.Compiler.Tests.Lexer.LexHelper;

namespace Helios.Compiler.Tests.Lexer
{
    /// <summary>Golden token dumps; see <see cref="LexResult.Dump"/> for the format.</summary>
    public class LexerGoldenTests
    {
        private static void Golden(string source, [System.Runtime.CompilerServices.CallerMemberName] string test = "")
        {
            // Raw string literals take the line endings of this file's checkout; pin them so offsets are stable.
            var r = Lex(source.Replace("\r\n", "\n"));
            AssertWellFormed(r.Tokens);
            Snapshot.Match(r.Dump(), test: test);
        }

        [Fact]
        public void FullExample() => Golden(TestSources.FullExample);

        [Fact]
        public void EveryOperator() => Golden("= + - * ** / @ . , : | ( ) [ ]\n");

        [Fact]
        public void Literals() => Golden("""
            a = 512
            b = 0x1F
            c = 1.0
            d = .5
            e = 1e-5
            f = 3.0E+2
            g = 0x1.8p3
            h = "layers/ffn.hds"

            """);

        [Fact]
        public void DeepNesting() => Golden("""
            a:
              b:
                c:
                  d:
                    e
                  f
            g:
                h

            """);

        [Fact]
        public void BracketJoining() => Golden("""
            model M:
                forward(x: tensor[float32,
                                  (batch,
                                   seq)]):
                    y = f(x,
                # comment inside brackets
                          g(x))
                    return y

            """);

        [Fact]
        public void Directives() => Golden("""
            #compiler optimize(3)
            #compiler mix_prec(f16, f32)   # trailing comment
            # compiler is a comment
            model M:
                forward(x):
                    #pragma loop_depth(16)
                    return x

            """);

        [Fact]
        public void ErrorCases() => Golden(
            "  a = 1\n" +                   // indented first line
            "b:\n" +
            "\tc = 2\n" +                    // tab in indentation
            "        d = $\n" +              // deeper indent, bad character
            "      e = 1e+\n" +              // inconsistent dedent, empty exponent
            "f = 0x1.8 + 12abc\n" +          // hex float without p, name glued to number
            "g = \"unterminated\n" +         // unterminated string
            "h = (a]) )\n" +                 // mismatched, then unmatched closer
            "i = f(a,\n" +                   // unclosed bracket at EOF
            "  b\n");
    }
}
