using System.Collections.Frozen;

namespace Helios.Compiler.Registry
{
    public static class OpCodeRegistry
    {
        public static readonly FrozenDictionary<string, OpCode> OpcodeRegistry;

        static OpCodeRegistry()
        {
            OpcodeRegistry = new Dictionary<string, OpCode>(StringComparer.Ordinal)
            {
                // ── Subset 00 — Memory / IO ───────────────────────────────────
                ["input"] = new(0x00, 0x00),
                ["param"] = new(0x00, 0x01),
                ["const"] = new(0x00, 0x02),
                ["load"] = new(0x00, 0x03),
                ["store"] = new(0x00, 0x04),

                // ── Subset 01 — Tensor Ops ────────────────────────────────────
                ["identity"] = new(0x01, 0x00),
                ["cast"] = new(0x01, 0x01),
                ["clone"] = new(0x01, 0x02),

                // ── Subset 02 — Shape / Transform ─────────────────────────────
                ["reshape"] = new(0x02, 0x00),
                ["flatten"] = new(0x02, 0x01),
                ["expand"] = new(0x02, 0x02),
                ["expand_as"] = new(0x02, 0x03),
                ["squeeze"] = new(0x02, 0x04),
                ["unsqueeze"] = new(0x02, 0x05),
                ["transpose"] = new(0x02, 0x06),
                ["permute"] = new(0x02, 0x07),
                ["concat"] = new(0x02, 0x08),
                ["split"] = new(0x02, 0x09),
                ["chunk"] = new(0x02, 0x0a),
                ["pad"] = new(0x02, 0x0b),
                ["slice"] = new(0x02, 0x0c),
                ["narrow"] = new(0x02, 0x0d),
                ["roll"] = new(0x02, 0x0e),
                ["repeat"] = new(0x02, 0x0f),
                ["tile"] = new(0x02, 0x10),
                ["stack"] = new(0x02, 0x11),
                ["unstack"] = new(0x02, 0x12),

                // ── Subset 03 — Tensor Info ───────────────────────────────────
                ["shape"] = new(0x03, 0x00),
                ["size"] = new(0x03, 0x01),
                ["rank"] = new(0x03, 0x02),
                ["stride"] = new(0x03, 0x03),
                ["numel"] = new(0x03, 0x04),

                // ── Subset 04 — Arithmetic ────────────────────────────────────
                ["add"] = new(0x04, 0x00),
                ["sub"] = new(0x04, 0x01),
                ["mul"] = new(0x04, 0x02),
                ["div"] = new(0x04, 0x03),
                ["mod"] = new(0x04, 0x04),
                ["neg"] = new(0x04, 0x05),
                ["abs"] = new(0x04, 0x06),
                ["sign"] = new(0x04, 0x07),
                ["floor"] = new(0x04, 0x08),
                ["ceil"] = new(0x04, 0x09),
                ["round"] = new(0x04, 0x0a),
                ["clamp"] = new(0x04, 0x0b),

                // ── Subset 05 — Math ──────────────────────────────────────────
                ["exp"] = new(0x05, 0x00),
                ["log"] = new(0x05, 0x01),
                ["log2"] = new(0x05, 0x02),
                ["log10"] = new(0x05, 0x03),
                ["pow"] = new(0x05, 0x04),
                ["sqrt"] = new(0x05, 0x05),
                ["rsqrt"] = new(0x05, 0x06),
                ["sin"] = new(0x05, 0x07),
                ["cos"] = new(0x05, 0x08),
                ["tan"] = new(0x05, 0x09),
                ["asin"] = new(0x05, 0x0a),
                ["acos"] = new(0x05, 0x0b),
                ["atan"] = new(0x05, 0x0c),
                ["sinh"] = new(0x05, 0x0d),
                ["cosh"] = new(0x05, 0x0e),
                ["tanh"] = new(0x05, 0x0f),
                ["erf"] = new(0x05, 0x10),

                // ── Subset 06 — Activation ────────────────────────────────────
                ["relu"] = new(0x06, 0x00),
                ["relu6"] = new(0x06, 0x01),
                ["leaky_relu"] = new(0x06, 0x02),
                ["elu"] = new(0x06, 0x03),
                ["selu"] = new(0x06, 0x04),
                ["sigmoid"] = new(0x06, 0x05),
                ["gelu"] = new(0x06, 0x06),
                ["swish"] = new(0x06, 0x07),
                ["softplus"] = new(0x06, 0x08),
                ["softsign"] = new(0x06, 0x09),
                ["hardsigmoid"] = new(0x06, 0x0a),
                ["hardswish"] = new(0x06, 0x0b),

                // ── Subset 07 — Comparison ────────────────────────────────────
                ["eq"] = new(0x07, 0x00),
                ["ne"] = new(0x07, 0x01),
                ["lt"] = new(0x07, 0x02),
                ["le"] = new(0x07, 0x03),
                ["gt"] = new(0x07, 0x04),
                ["ge"] = new(0x07, 0x05),

                // ── Subset 08 — Logical ───────────────────────────────────────
                ["and"] = new(0x08, 0x00),
                ["or"] = new(0x08, 0x01),
                ["xor"] = new(0x08, 0x02),
                ["not"] = new(0x08, 0x03),

                // ── Subset 09 — Reduction ─────────────────────────────────────
                ["reduce_sum"] = new(0x09, 0x00),
                ["reduce_mean"] = new(0x09, 0x01),
                ["reduce_max"] = new(0x09, 0x02),
                ["reduce_min"] = new(0x09, 0x03),
                ["reduce_prod"] = new(0x09, 0x04),
                ["reduce_l1"] = new(0x09, 0x05),
                ["reduce_l2"] = new(0x09, 0x06),
                ["argmax"] = new(0x09, 0x07),
                ["argmin"] = new(0x09, 0x08),

                // ── Subset 0a — Linear Algebra ────────────────────────────────
                ["dot"] = new(0x0a, 0x00),
                ["matmul"] = new(0x0a, 0x01),
                ["batch_matmul"] = new(0x0a, 0x02),
                ["outer"] = new(0x0a, 0x03),
                ["diag"] = new(0x0a, 0x04),
                ["trace"] = new(0x0a, 0x05),

                // ── Subset 0b — Convolution ───────────────────────────────────
                ["conv1d"] = new(0x0b, 0x00),
                ["conv2d"] = new(0x0b, 0x01),
                ["conv3d"] = new(0x0b, 0x02),
                ["conv_t1d"] = new(0x0b, 0x03),
                ["conv_t2d"] = new(0x0b, 0x04),
                ["conv_t3d"] = new(0x0b, 0x05),

                // ── Subset 0c — Pooling ───────────────────────────────────────
                ["maxpool1d"] = new(0x0c, 0x00),
                ["maxpool2d"] = new(0x0c, 0x01),
                ["maxpool3d"] = new(0x0c, 0x02),
                ["avgpool1d"] = new(0x0c, 0x03),
                ["avgpool2d"] = new(0x0c, 0x04),
                ["avgpool3d"] = new(0x0c, 0x05),
                ["gmaxpool"] = new(0x0c, 0x06),
                ["gavgpool"] = new(0x0c, 0x07),

                // ── Subset 0d — Normalization ─────────────────────────────────
                ["batchnorm"] = new(0x0d, 0x00),
                ["layernorm"] = new(0x0d, 0x01),
                ["groupnorm"] = new(0x0d, 0x02),
                ["instancenorm"] = new(0x0d, 0x03),
                ["rmsnorm"] = new(0x0d, 0x04),

                // ── Subset 0e — Indexing ──────────────────────────────────────
                ["gather"] = new(0x0e, 0x00),
                ["scatter"] = new(0x0e, 0x01),
                ["index_select"] = new(0x0e, 0x02),
                ["take"] = new(0x0e, 0x03),
                ["put"] = new(0x0e, 0x04),
                ["where"] = new(0x0e, 0x05),

                // ── Subset 0f — Sorting ───────────────────────────────────────
                ["topk"] = new(0x0f, 0x00),
                ["sort"] = new(0x0f, 0x01),
                ["argsort"] = new(0x0f, 0x02),
                ["select"] = new(0x0f, 0x03),

                // ── Subset 10 — Probability ───────────────────────────────────
                ["softmax"] = new(0x10, 0x00),
                ["log_softmax"] = new(0x10, 0x01),

                // ── Subset 11 — Masking ───────────────────────────────────────
                ["masked_fill"] = new(0x11, 0x00),
                ["masked_select"] = new(0x11, 0x01),

                // ── Subset 12 — Random ────────────────────────────────────────
                ["random_uniform"] = new(0x12, 0x00),
                ["random_normal"] = new(0x12, 0x01),
                ["dropout"] = new(0x12, 0x02),

                // ── Subset 13 — Control ───────────────────────────────────────
                ["noop"] = new(0x13, 0x00),
                ["assert"] = new(0x13, 0x01),
                ["debug_op"] = new(0x13, 0x02),  // "debug" is a reserved directive keyword
                ["fuse_begin"] = new(0x13, 0x03),
                ["fuse_wrap"] = new(0x13, 0x04),

                // ── Subset 14 — HFX-I Local Fusion ───────────────────────────
                ["hfx1.add_relu"] = new(0x14, 0x00),
                ["hfx1.add_gelu"] = new(0x14, 0x01),
                ["hfx1.add_silu"] = new(0x14, 0x02),
                ["hfx1.add_sigmoid"] = new(0x14, 0x03),
                ["hfx1.add_tanh"] = new(0x14, 0x04),
                ["hfx1.mul_add"] = new(0x14, 0x05),
                ["hfx1.mul_relu"] = new(0x14, 0x06),
                ["hfx1.mul_sigmoid"] = new(0x14, 0x07),
                ["hfx1.mul_tanh"] = new(0x14, 0x08),
                ["hfx1.mul_gelu"] = new(0x14, 0x09),
                ["hfx1.scale_add"] = new(0x14, 0x0a),
                ["hfx1.scale_relu"] = new(0x14, 0x0b),
                ["hfx1.scale_add_relu"] = new(0x14, 0x0c),
                ["hfx1.scale_add_gelu"] = new(0x14, 0x0d),
                ["hfx1.scale_add_silu"] = new(0x14, 0x0e),
                ["hfx1.sigmoid_mul"] = new(0x14, 0x0f),
                ["hfx1.relu_mul"] = new(0x14, 0x10),
                ["hfx1.silu_mul"] = new(0x14, 0x11),
                ["hfx1.tanh_mul"] = new(0x14, 0x12),
                ["hfx1.gelu_mul"] = new(0x14, 0x13),
                ["hfx1.exp_mul"] = new(0x14, 0x14),
                ["hfx1.neg_add"] = new(0x14, 0x15),
                ["hfx1.abs_add"] = new(0x14, 0x16),
                ["hfx1.clamp_add"] = new(0x14, 0x17),
                ["hfx1.add_add"] = new(0x14, 0x18),
                ["hfx1.mul_mul"] = new(0x14, 0x19),
                ["hfx1.sub_relu"] = new(0x14, 0x1a),
                ["hfx1.sub_abs"] = new(0x14, 0x1b),
                ["hfx1.rsqrt_mul"] = new(0x14, 0x1c),
                ["hfx1.log_sum"] = new(0x14, 0x1d),
                ["hfx1.exp_add"] = new(0x14, 0x1e),

                // ── Subset 15 — HFX-II Kernel Fusion ─────────────────────────
                // Linear
                ["hfx2.linear"] = new(0x15, 0x00),
                ["hfx2.linear_relu"] = new(0x15, 0x01),
                ["hfx2.linear_gelu"] = new(0x15, 0x02),
                ["hfx2.linear_silu"] = new(0x15, 0x03),
                ["hfx2.linear_tanh"] = new(0x15, 0x04),
                ["hfx2.linear_sigmoid"] = new(0x15, 0x05),
                ["hfx2.linear_dropout"] = new(0x15, 0x06),
                ["hfx2.linear_layernorm"] = new(0x15, 0x07),
                ["hfx2.linear_rmsnorm"] = new(0x15, 0x08),
                ["hfx2.bilinear"] = new(0x15, 0x09),
                // Matmul
                ["hfx2.matmul_add"] = new(0x15, 0x0a),
                ["hfx2.matmul_add_relu"] = new(0x15, 0x0b),
                ["hfx2.matmul_add_gelu"] = new(0x15, 0x0c),
                ["hfx2.matmul_add_silu"] = new(0x15, 0x0d),
                ["hfx2.matmul_add_tanh"] = new(0x15, 0x0e),
                ["hfx2.matmul_scale"] = new(0x15, 0x0f),
                ["hfx2.matmul_scale_add"] = new(0x15, 0x10),
                ["hfx2.matmul_softmax"] = new(0x15, 0x11),
                ["hfx2.matmul_scale_softmax"] = new(0x15, 0x12),
                ["hfx2.batch_matmul_add"] = new(0x15, 0x13),
                ["hfx2.batch_matmul_softmax"] = new(0x15, 0x14),
                // Conv
                ["hfx2.conv2d_bias"] = new(0x15, 0x15),
                ["hfx2.conv2d_relu"] = new(0x15, 0x16),
                ["hfx2.conv2d_gelu"] = new(0x15, 0x17),
                ["hfx2.conv2d_silu"] = new(0x15, 0x18),
                ["hfx2.conv2d_bias_relu"] = new(0x15, 0x19),
                ["hfx2.conv2d_bn"] = new(0x15, 0x1a),
                ["hfx2.conv2d_bn_relu"] = new(0x15, 0x1b),
                ["hfx2.conv2d_bn_leaky_relu"] = new(0x15, 0x1c),
                ["hfx2.conv2d_bn_silu"] = new(0x15, 0x1d),
                ["hfx2.conv2d_add"] = new(0x15, 0x1e),
                ["hfx2.conv2d_add_relu"] = new(0x15, 0x1f),
                ["hfx2.conv1d_relu"] = new(0x15, 0x20),
                ["hfx2.conv1d_gelu"] = new(0x15, 0x21),
                ["hfx2.conv1d_bn"] = new(0x15, 0x22),
                ["hfx2.conv1d_bn_relu"] = new(0x15, 0x23),
                ["hfx2.depthwise_conv2d_bn"] = new(0x15, 0x24),
                ["hfx2.depthwise_conv2d_bn_relu"] = new(0x15, 0x25),
                ["hfx2.separable_conv2d"] = new(0x15, 0x26),
                // Norm + Linear
                ["hfx2.layernorm_linear"] = new(0x15, 0x27),
                ["hfx2.layernorm_linear_relu"] = new(0x15, 0x28),
                ["hfx2.rmsnorm_linear"] = new(0x15, 0x29),
                ["hfx2.rmsnorm_linear_relu"] = new(0x15, 0x2a),
                ["hfx2.batchnorm_relu"] = new(0x15, 0x2b),
                ["hfx2.groupnorm_relu"] = new(0x15, 0x2c),
                // Residual
                ["hfx2.add_layernorm"] = new(0x15, 0x2d),
                ["hfx2.add_rmsnorm"] = new(0x15, 0x2e),
                ["hfx2.add_relu"] = new(0x15, 0x2f),
                ["hfx2.add_dropout"] = new(0x15, 0x30),
                ["hfx2.norm_add"] = new(0x15, 0x31),
                ["hfx2.norm_add_linear"] = new(0x15, 0x32),
                // Pooling
                ["hfx2.conv2d_maxpool"] = new(0x15, 0x33),
                ["hfx2.conv2d_avgpool"] = new(0x15, 0x34),
                ["hfx2.conv2d_bn_relu_maxpool"] = new(0x15, 0x35),
                ["hfx2.conv2d_bn_relu_avgpool"] = new(0x15, 0x36),
                // Elementwise Chains
                ["hfx2.exp_sum"] = new(0x15, 0x37),
                ["hfx2.log_sum_exp"] = new(0x15, 0x38),
                ["hfx2.sum_square"] = new(0x15, 0x39),
                ["hfx2.mean_square"] = new(0x15, 0x3a),
                ["hfx2.rms"] = new(0x15, 0x3b),
                ["hfx2.l2_norm"] = new(0x15, 0x3c),
                ["hfx2.l1_norm"] = new(0x15, 0x3d),
                ["hfx2.mul_add_relu"] = new(0x15, 0x3e),
                // Gated Activations
                ["hfx2.geglu"] = new(0x15, 0x3f),
                ["hfx2.swiglu"] = new(0x15, 0x40),
                ["hfx2.reglu"] = new(0x15, 0x41),
                ["hfx2.geglu_linear"] = new(0x15, 0x42),
                ["hfx2.swiglu_linear"] = new(0x15, 0x43),
                ["hfx2.reglu_linear"] = new(0x15, 0x44),
                // Loss
                ["hfx2.softmax_cross_entropy"] = new(0x15, 0x45),
                ["hfx2.log_softmax_nll"] = new(0x15, 0x46),
                ["hfx2.cross_entropy"] = new(0x15, 0x47),
                ["hfx2.binary_cross_entropy"] = new(0x15, 0x48),
                ["hfx2.mse_loss"] = new(0x15, 0x49),
                ["hfx2.mae_loss"] = new(0x15, 0x4a),
                ["hfx2.huber_loss"] = new(0x15, 0x4b),
                ["hfx2.kl_divergence"] = new(0x15, 0x4c),
                ["hfx2.focal_loss"] = new(0x15, 0x4d),
                // Quantization
                ["hfx2.quantize_linear"] = new(0x15, 0x4e),
                ["hfx2.dequantize_linear"] = new(0x15, 0x4f),
                ["hfx2.quantized_matmul"] = new(0x15, 0x50),
                ["hfx2.quantized_conv2d"] = new(0x15, 0x51),
                ["hfx2.int8_linear"] = new(0x15, 0x52),
                ["hfx2.int4_linear"] = new(0x15, 0x53),

                // ── Subset 16 — HFX-III Block Fusion ─────────────────────────
                // Attention
                ["hfx3.scaled_dot_product_attn"] = new(0x16, 0x00),
                ["hfx3.masked_scaled_dot_attn"] = new(0x16, 0x01),
                ["hfx3.causal_self_attn"] = new(0x16, 0x02),
                ["hfx3.flash_attn"] = new(0x16, 0x03),
                ["hfx3.flash_attn_causal"] = new(0x16, 0x04),
                ["hfx3.flash_attn_masked"] = new(0x16, 0x05),
                ["hfx3.cross_attn"] = new(0x16, 0x06),
                ["hfx3.multi_head_attn"] = new(0x16, 0x07),
                ["hfx3.grouped_query_attn"] = new(0x16, 0x08),
                ["hfx3.multi_query_attn"] = new(0x16, 0x09),
                ["hfx3.rotary_attn"] = new(0x16, 0x0a),
                ["hfx3.alibi_attn"] = new(0x16, 0x0b),
                ["hfx3.sliding_window_attn"] = new(0x16, 0x0c),
                // Positional Encoding
                ["hfx3.rotary_embed"] = new(0x16, 0x0d),
                ["hfx3.alibi_bias"] = new(0x16, 0x0e),
                ["hfx3.sinusoidal_embed"] = new(0x16, 0x0f),
                ["hfx3.learned_embed"] = new(0x16, 0x10),
                ["hfx3.rope_apply"] = new(0x16, 0x11),
                // Embedding
                ["hfx3.tok_pos_embed"] = new(0x16, 0x12),
                ["hfx3.embed_add_layernorm"] = new(0x16, 0x13),
                ["hfx3.embed_dropout"] = new(0x16, 0x14),
                ["hfx3.embed_layernorm"] = new(0x16, 0x15),
                // FFN Blocks
                ["hfx3.ffn_relu"] = new(0x16, 0x16),
                ["hfx3.ffn_gelu"] = new(0x16, 0x17),
                ["hfx3.ffn_swiglu"] = new(0x16, 0x18),
                ["hfx3.ffn_geglu"] = new(0x16, 0x19),
                ["hfx3.pre_norm_ffn"] = new(0x16, 0x1a),
                ["hfx3.post_norm_ffn"] = new(0x16, 0x1b),
                ["hfx3.ffn_dropout"] = new(0x16, 0x1c),
                // Transformer Blocks
                ["hfx3.transformer_block"] = new(0x16, 0x1d),
                ["hfx3.pre_norm_attn_block"] = new(0x16, 0x1e),
                ["hfx3.post_norm_attn_block"] = new(0x16, 0x1f),
                ["hfx3.encoder_block"] = new(0x16, 0x20),
                ["hfx3.decoder_block"] = new(0x16, 0x21),
                // Residual Blocks
                ["hfx3.residual_block"] = new(0x16, 0x22),
                ["hfx3.pre_norm_residual"] = new(0x16, 0x23),
                ["hfx3.post_norm_residual"] = new(0x16, 0x24),

                // ── Subset 17 — HCX Control Flow ──────────────────────────────
                ["hcx.loop_begin"] = new(0x17, 0x00),
                ["hcx.loop_out"] = new(0x17, 0x01),
                ["hcx.while_begin"] = new(0x17, 0x02),
                ["hcx.while_out"] = new(0x17, 0x03),
                ["hcx.if_begin"] = new(0x17, 0x04),
                ["hcx.if_else"] = new(0x17, 0x05),
                ["hcx.if_end"] = new(0x17, 0x06),
                ["hcx.switch_begin"] = new(0x17, 0x07),
                ["hcx.switch_case"] = new(0x17, 0x08),
                ["hcx.switch_end"] = new(0x17, 0x09),

                // ── Subset 20 — HADX Gradient Flow ───────────────────────────
                ["hadx.detach"] = new(0x20, 0x00),
                ["hadx.checkpoint"] = new(0x20, 0x01),
                ["hadx.zero_grad"] = new(0x20, 0x02),
                ["hadx.accumulate"] = new(0x20, 0x03),
                ["hadx.stop_grad"] = new(0x20, 0x04),
                ["hadx.enable_grad"] = new(0x20, 0x05),
                ["hadx.grad_barrier"] = new(0x20, 0x06),

                // ── Subset 21 — HADX First Order Derivatives ─────────────────
                ["hadx.grad"] = new(0x21, 0x00),
                ["hadx.vjp"] = new(0x21, 0x01),
                ["hadx.jvp"] = new(0x21, 0x02),
                ["hadx.grad_accum"] = new(0x21, 0x03),
                ["hadx.partial"] = new(0x21, 0x04),

                // ── Subset 22 — HADX Second Order Derivatives ────────────────
                ["hadx.hessian"] = new(0x22, 0x00),
                ["hadx.jacobian"] = new(0x22, 0x01),
                ["hadx.hvp"] = new(0x22, 0x02),
                ["hadx.hessian_diag"] = new(0x22, 0x03),
                ["hadx.fisher"] = new(0x22, 0x04),

                // ── Subset 23 — HADX Gradient Transforms ─────────────────────
                ["hadx.clip_by_value"] = new(0x23, 0x00),
                ["hadx.clip_by_norm"] = new(0x23, 0x01),
                ["hadx.clip_by_global_norm"] = new(0x23, 0x02),
                ["hadx.grad_normalize"] = new(0x23, 0x03),
                ["hadx.grad_scale"] = new(0x23, 0x04),
                ["hadx.grad_reverse"] = new(0x23, 0x05),

                // ── Subset 24 — HADX Loss Scaling ─────────────────────────────
                ["hadx.loss_scale"] = new(0x24, 0x00),
                ["hadx.loss_unscale"] = new(0x24, 0x01),
                ["hadx.check_overflow"] = new(0x24, 0x02),
                ["hadx.update_scale"] = new(0x24, 0x03),
                ["hadx.dynamic_scale"] = new(0x24, 0x04),

                // ── Subset 25 — HADX Optimizers ───────────────────────────────
                ["hadx.sgd_step"] = new(0x25, 0x00),
                ["hadx.sgd_momentum"] = new(0x25, 0x01),
                ["hadx.sgd_nesterov"] = new(0x25, 0x02),
                ["hadx.adam_step"] = new(0x25, 0x03),
                ["hadx.adamw_step"] = new(0x25, 0x04),
                ["hadx.adam_amsgrad"] = new(0x25, 0x05),
                ["hadx.rmsprop_step"] = new(0x25, 0x06),
                ["hadx.rmsprop_mom"] = new(0x25, 0x07),
                ["hadx.adagrad_step"] = new(0x25, 0x08),
                ["hadx.adagrad_clip"] = new(0x25, 0x09),
            }.ToFrozenDictionary(StringComparer.Ordinal);
        }
    }
}