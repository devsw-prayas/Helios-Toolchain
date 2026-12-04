using Helios.Compiler.Registry;
using Helios.Compiler.Typing;
using D = Helios.Compiler.Registry.Dtype;

namespace Helios.Compiler.Tests.Typing
{
    public class DtypeInferenceTests
    {
        private const string Mismatch = "H-0600-0001";
        private const string Invalid = "H-0600-0006";

        private static TypeCheckError? Run(string opName, Dtype[] inputs, out List<Dtype> outs, out Dtype? acc,
            Dtype?[]? hints = null, int? outputCount = null, (string, AttrValue)[]? attrs = null)
        {
            var op = OpSchemaRegistry.Schemas[opName];
            outs = [];
            return DtypeInference.Infer(op, inputs, ShapeTestHelper.Attrs(op, attrs ?? []), hints ?? [],
                outputCount ?? op.Outputs.Length, outs, out acc);
        }

        private static string Out(string opName, Dtype[] inputs, Dtype? hint = null, int? outputCount = null,
            (string, AttrValue)[]? attrs = null)
        {
            var e = Run(opName, inputs, out var outs, out var acc, hint is null ? null : [hint], outputCount, attrs);
            Assert.True(e is null, $"{opName}: unexpected error {e}");
            var s = string.Join(" ", outs.Select(DtypeInference.Name));
            return acc is { } a ? $"{s} (acc {DtypeInference.Name(a)})" : s;
        }

        private static TypeCheckError Fails(string code, string opName, Dtype[] inputs, Dtype? hint = null)
        {
            var e = Run(opName, inputs, out var outs, out var acc, hint is null ? null : [hint]);
            Assert.NotNull(e);
            Assert.True(code == e.Code, $"{opName}: expected {code}, got {e}");
            Assert.Empty(outs);
            Assert.Null(acc);
            return e;
        }

        [Fact]
        public void MmaPicksTheRowDefaultAndRecordsAccumulate()
        {
            Assert.Equal("float16 (acc float32)", Out("matmul", [D.Float16, D.Float16]));
            Assert.Equal("float32 (acc float32)", Out("matmul", [D.Float16, D.Float16], hint: D.Float32));
            Assert.Equal("bfloat16 (acc float32)", Out("matmul", [D.Float8E4M3, D.Float8E5M2]));
            Assert.Equal("int32 (acc int32)", Out("hfx2.quantized_matmul", [D.Int8, D.UInt8, D.Float32, D.Float32]));
            Assert.Equal("float32 (acc float32)", Out("conv2d", [D.Tf32, D.Tf32]));
        }

        [Fact]
        public void MmaRejectsMixedOrUnsupportedOperands()
        {
            var e = Fails(Invalid, "matmul", [D.Float16, D.Float32]);
            Assert.Equal(1, e.Input);
            Assert.Contains("float16 x float32", e.Message);
            Fails(Invalid, "matmul", [D.Int32, D.Int32]);
            e = Fails(Invalid, "matmul", [D.BFloat16, D.BFloat16], hint: D.Float16);
            Assert.Contains("bfloat16, float32", e.Message);
        }

        [Fact]
        public void BiasDecidesTheOutputWhenAllowed()
        {
            Assert.Equal("float32 (acc float32)", Out("hfx2.linear", [D.Float16, D.Float16, D.Float32]));
            Assert.Equal("float16 (acc float32)", Out("hfx2.linear", [D.Float16, D.Float16, D.Float16]));
            var e = Fails(Mismatch, "hfx2.linear", [D.Float16, D.Float16, D.BFloat16]);
            Assert.Equal(2, e.Input);
            Fails(Mismatch, "hfx2.linear", [D.Float16, D.Float16, D.Float32], hint: D.Float16);
        }

        [Fact]
        public void AttentionOperandsShareADtype()
        {
            Assert.Equal("bfloat16 (acc float32)", Out("hfx3.flash_attn", [D.BFloat16, D.BFloat16, D.BFloat16]));
            var e = Fails(Mismatch, "hfx3.flash_attn", [D.BFloat16, D.BFloat16, D.Float16]);
            Assert.Equal(2, e.Input);
            Assert.Equal("float16 (acc float32)", Out("hfx3.masked_scaled_dot_attn", [D.Float16, D.Float16, D.Float16, D.Bool]));
            Assert.Equal("float16 (acc float32)", Out("hfx3.masked_scaled_dot_attn", [D.Float16, D.Float16, D.Float16, D.Float16]));
            Fails(Mismatch, "hfx3.masked_scaled_dot_attn", [D.Float16, D.Float16, D.Float16, D.Float32]);
        }

        [Fact]
        public void Reductions()
        {
            Assert.Equal("float16 (acc float32)", Out("reduce_sum", [D.Float16]));
            Assert.Equal("int64 (acc int64)", Out("reduce_sum", [D.Int8]));
            Assert.Equal("float32 (acc float32)", Out("layernorm", [D.BFloat16, D.Float32, D.Float32], hint: D.Float32));
            Fails(Invalid, "softmax", [D.Int32]);
            Assert.Equal("float32 (acc float32)", Out("layernorm", [D.BFloat16, D.Float32]));
            Fails(Mismatch, "layernorm", [D.BFloat16, D.Float16]);
        }

        [Fact]
        public void LossesReturnFloat32()
        {
            Assert.Equal("float32 (acc float32)", Out("hfx2.mse_loss", [D.BFloat16, D.BFloat16]));
            Assert.Equal("float32 (acc float32)", Out("hfx2.cross_entropy", [D.Float16, D.Int64]));
            var e = Fails(Invalid, "hfx2.cross_entropy", [D.Float16, D.Float16]);
            Assert.Equal(1, e.Input);
            Fails(Invalid, "hfx2.mse_loss", [D.Float64, D.Float64]);
        }

        [Fact]
        public void ElementwiseFamilies()
        {
            Assert.Equal("int32", Out("add", [D.Int32, D.Int32]));
            Fails(Mismatch, "add", [D.Int32, D.Int64]);
            Fails(Invalid, "add", [D.Bool, D.Bool]);
            Assert.Equal("bfloat16", Out("gelu", [D.BFloat16]));
            Fails(Invalid, "exp", [D.Int32]);
            Assert.Equal("float16", Out("hfx1.scale_add", [D.Float16, D.Float32, D.Float16]));
            Fails(Invalid, "hfx1.scale_add", [D.Float16, D.Int32, D.Float16]);
        }

        [Fact]
        public void CompareLogicalAndIndex()
        {
            Assert.Equal("bool", Out("lt", [D.Float16, D.Float16]));
            Assert.Equal("bool", Out("and", [D.Bool, D.Bool]));
            Fails(Invalid, "and", [D.Int8, D.Int8]);
            Assert.Equal("int64", Out("argmax", [D.Float16]));
            Assert.Equal("int64", Out("shape", [D.Bool]));
            Fails(Invalid, "numel", [D.Float16], hint: D.Int32);
            Assert.Equal("bool", Out("hadx.check_overflow", [D.Float16]));
        }

        [Fact]
        public void GatherAndIndexRoles()
        {
            Assert.Equal("float16", Out("gather", [D.Float16, D.Int64]));
            Assert.Equal("bool", Out("index_select", [D.Bool, D.Int32]));
            var e = Fails(Invalid, "gather", [D.Float16, D.Float32]);
            Assert.Equal(1, e.Input);
            Assert.Contains("int32 or int64", e.Message);
            Assert.Equal("bfloat16", Out("hfx3.learned_embed", [D.Int32, D.BFloat16]));
            Assert.Equal("float32", Out("hfx3.tok_pos_embed", [D.Int64, D.Int64, D.Float32, D.Float32]));
            Fails(Invalid, "hfx3.learned_embed", [D.Float32, D.Float32]);
        }

        [Fact]
        public void ShapeOnlyAndWhere()
        {
            Assert.Equal("bool", Out("reshape", [D.Bool]));
            Assert.Equal("int8", Out("where", [D.Bool, D.Int8, D.Int8]));
            Fails(Invalid, "where", [D.Int8, D.Int8, D.Int8]);
            Fails(Mismatch, "concat", [D.Float16, D.Float16, D.Float32]);
            Assert.Equal("float16 float16 float16", Out("split", [D.Float16], outputCount: 3));
        }

        [Fact]
        public void TopKReturnsValuesAndInt64Indices()
        {
            Assert.Equal("float16 int64", Out("topk", [D.Float16]));
            var e = Run("topk", [D.Float16], out _, out _, [null, D.Int32]);
            Assert.NotNull(e);
            Assert.Equal(Invalid, e.Code);
        }

        [Fact]
        public void OptimizersKeepTheParamDtype()
        {
            Assert.Equal("float32 float32 float32", Out("hadx.adam_step", [D.Float32, D.Float32, D.Float32, D.Float32, D.Float32, D.Int64]));
            Fails(Mismatch, "hadx.adam_step", [D.Float32, D.BFloat16, D.Float32, D.Float32, D.Float32, D.Int64]);
            Fails(Invalid, "hadx.adam_step", [D.Float32, D.Float32, D.Float32, D.Float32, D.Int32, D.Int64]);
            Assert.Equal("bfloat16", Out("hadx.grad", [D.Float32, D.BFloat16]));
        }

        [Fact]
        public void QuantizeAndDequantize()
        {
            Assert.Equal("int8", Out("hfx2.quantize_linear", [D.Float32, D.Float32, D.Int8]));
            Assert.Equal("uint8", Out("hfx2.quantize_linear", [D.Float16, D.Float32, D.UInt8], hint: D.UInt8));
            Assert.Equal("float32", Out("hfx2.dequantize_linear", [D.Int8, D.Float32, D.Int8]));
            Fails(Invalid, "hfx2.quantize_linear", [D.Float32, D.Float32, D.Float32]);
            Fails(Invalid, "hfx2.dequantize_linear", [D.Float32, D.Float32, D.Int8]);
        }

        [Fact]
        public void FromAttrUsesTheDtypeAttributeOrTheHint()
        {
            Assert.Equal("int8", Out("cast", [D.Float32], attrs: [("dtype", AttrValue.Dtype((byte)D.Int8))]));
            var e = Run("cast", [D.Float32], out _, out _, [D.Float16], attrs: [("dtype", AttrValue.Dtype((byte)D.Int8))]);
            Assert.Equal(Invalid, e?.Code);
            Assert.Equal("float32", Out("random_normal", []));
            Assert.Equal("bfloat16", Out("random_uniform", [], hint: D.BFloat16));
            Fails(Invalid, "random_uniform", [], hint: D.Int32);
            Assert.Equal("float16", Out("hfx3.sinusoidal_embed", [D.Int64], hint: D.Float16));
        }

        [Fact]
        public void MarkersOnlyCheckTheirRoles()
        {
            Assert.Equal("", Out("assert", [D.Bool]));
            Fails(Invalid, "assert", [D.Int32]);
            Assert.Equal("", Out("hcx.switch_begin", [D.Int32]));
            Assert.Equal("", Out("debug_op", [D.Float8E4M3]));
        }

        [Fact]
        public void DeclaredDtypesHaveNoInference()
        {
            var op = OpSchemaRegistry.Schemas["input"];
            Assert.Throws<InvalidOperationException>(() =>
                DtypeInference.Infer(op, [], OpAttrs.Defaults(op), [], 1, [], out _));
        }

        [Fact]
        public void NeverThrowsOnAnyOp()
        {
            var r = new Random(20261204);
            var all = Enum.GetValues<Dtype>();
            var outs = new List<Dtype>();
            foreach (var op in OpSchemaRegistry.Schemas.Values.OrderBy(s => s.Name, StringComparer.Ordinal))
            {
                if (op.Dtype == DtypeClass.Declared) continue;
                for (int iter = 0; iter < 200; iter++)
                {
                    int max = op.MaxInputs == OpSchema.Variadic ? op.Inputs.Length + 2 : op.MaxInputs;
                    var inputs = new Dtype[r.Next(op.MinInputs, max + 1)];
                    for (int i = 0; i < inputs.Length; i++) inputs[i] = all[r.Next(all.Length)];
                    Dtype?[] hints = r.Next(3) == 0 ? [all[r.Next(all.Length)]] : [];
                    var values = new AttrValue?[op.Attrs.Length];
                    for (int i = 0; i < values.Length; i++)
                        if (op.Attrs[i].Type == AttrType.Dtype) values[i] = AttrValue.Dtype((byte)all[r.Next(all.Length)]);
                    int count = op.Outputs.Length;

                    var e = DtypeInference.Infer(op, inputs, new OpAttrs(op, values), hints, count, outs, out _);
                    if (e is null) Assert.Equal(count, outs.Count);
                    else
                    {
                        Assert.Empty(outs);
                        Assert.InRange(e.Input, -1, inputs.Length - 1);
                    }
                }
            }
        }
    }
}
