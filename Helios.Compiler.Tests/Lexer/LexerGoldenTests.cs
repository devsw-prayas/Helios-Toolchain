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

        /// <summary>The Full Example from hds_grammar.md, verbatim.</summary>
        [Fact]
        public void FullExample() => Golden("""
            include "layers/norm.hds"

            model Attention:
                init(heads: int, d_model: int):
                    self.w_q    = param()
                    self.w_k    = param()
                    self.w_v    = param()
                    self.w_o    = param()
                    self.scale  = 1.0 / sqrt(d_model)
                    self.norm   = LayerNorm()

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    q       = matmul(x, self.w_q)
                    k       = matmul(x, self.w_k)
                    v       = matmul(x, self.w_v)
                    scores  = matmul(q, transpose(k))
                    scores  = mul(scores, self.scale)
                    scores  = softmax(scores)
                    out     = matmul(scores, v)
                    out     = matmul(out, self.w_o)
                    out     = self.norm.forward(out)
                    return out

                backward() = default


            model FFN:
                init(d_model: int, d_ff: int):
                    self.w1 = param()
                    self.w2 = param()
                    self.b1 = param()
                    self.b2 = param()

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    x = matmul(x, self.w1) + self.b1
                    x = gelu(x)
                    x = matmul(x, self.w2) + self.b2
                    return x

                backward() = default


            model TransformerBlock:
                init(d_model: int, heads: int, d_ff: int):
                    self.attn   = Attention(heads=heads, d_model=d_model)
                    self.ffn    = FFN(d_model=d_model, d_ff=d_ff)
                    self.norm1  = LayerNorm()
                    self.norm2  = LayerNorm()

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    residual    = x
                    x           = self.attn.forward(x)
                    x           = x + residual
                    x           = self.norm1.forward(x)
                    residual    = x
                    x           = self.ffn.forward(x)
                    x           = x + residual
                    x           = self.norm2.forward(x)
                    return x

                backward() = default


            run TransformerBlock(d_model=512, heads=8, d_ff=2048):
                forward(tokens)
                backward() = default

            """);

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
