namespace Helios.Compiler.Tests
{
    internal static class TestSources
    {
        /// <summary>A three-model transformer (Attention, FFN, TransformerBlock) with a run, with LF line endings.</summary>
        public static readonly string FullExample = """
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

            """.Replace("\r\n", "\n");
    }
}
