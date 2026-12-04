using static Helios.Compiler.Tests.Typing.ShapeTestHelper;

namespace Helios.Compiler.Tests.Typing
{
    public class NnShapeRuleTests
    {
        [Fact]
        public void Conv2d()
        {
            Assert.Equal("[8, 16, 30, 30]", Out("conv2d", [[8, 3, 32, 32], [16, 3, 3, 3]]));
            Assert.Equal("[8, 16, 16, 16]", Out("conv2d", [[8, 3, 32, 32], [16, 3, 3, 3]], L("stride", 2, 2), L("padding", 1, 1)));
            Assert.Equal("[8, 16, 28, 28]", Out("conv2d", [[8, 3, 32, 32], [16, 3, 3, 3]], L("dilation", 2, 2)));
            Assert.Equal("[8, 16, 30, 30]", Out("conv2d", [[8, 4, 32, 32], [16, 2, 3, 3]], I("groups", 2)));
            Assert.Equal("[2, 6, 98]", Out("conv1d", [[2, 4, 100], [6, 4, 3], [6]]));
        }

        [Fact]
        public void ConvErrors()
        {
            Fails(ShapeMismatch, "conv2d", [[8, 3, 32, 32], [16, 4, 3, 3]]);
            Fails(RankMismatch, "conv2d", [[8, 32, 32], [16, 3, 3, 3]]);
            Fails(InvalidShape, "conv2d", [[8, 3, 2, 2], [16, 3, 3, 3]]);
            Fails(InvalidAttr, "conv2d", [[8, 3, 32, 32], [16, 3, 3, 3]], L("stride", 1));
            Fails(InvalidAttr, "conv2d", [[8, 3, 32, 32], [16, 3, 3, 3]], L("stride", 0, 1));
            Fails(InvalidShape, "conv2d", [[8, 3, 32, 32], [16, 1, 3, 3]], I("groups", 2));
        }

        [Fact]
        public void TransposedConv()
        {
            Assert.Equal("[1, 8, 16, 16]", Out("conv_t2d", [[1, 16, 8, 8], [16, 8, 2, 2]], L("stride", 2, 2)));
            Assert.Equal("[1, 8, 16, 16]", Out("conv_t2d", [[1, 16, 8, 8], [16, 8, 3, 3]], L("stride", 2, 2), L("padding", 1, 1), L("output_padding", 1, 1)));
            Fails(ShapeMismatch, "conv_t2d", [[1, 16, 8, 8], [8, 8, 2, 2]]);
            Fails(InvalidAttr, "conv_t2d", [[1, 16, 8, 8], [16, 8, 2, 2]], L("output_padding", 1, 1));
        }

        [Fact]
        public void DepthwiseAndSeparableConv()
        {
            Assert.Equal("[1, 32, 14, 14]", Out("hfx2.depthwise_conv2d_bn", [[1, 32, 16, 16], [32, 1, 3, 3], [32], [32]]));
            Assert.Equal("[1, 64, 14, 14]", Out("hfx2.separable_conv2d", [[1, 32, 16, 16], [32, 1, 3, 3], [64, 32, 1, 1]]));
            Fails(ShapeMismatch, "hfx2.separable_conv2d", [[1, 32, 16, 16], [32, 1, 3, 3], [64, 16, 1, 1]]);
            Fails(ShapeMismatch, "hfx2.separable_conv2d", [[1, 32, 16, 16], [32, 1, 3, 3], [64, 32, 3, 3]]);
        }

        [Fact]
        public void Pooling()
        {
            Assert.Equal("[1, 3, 16, 16]", Out("maxpool2d", [[1, 3, 32, 32]], L("kernel_size", 2, 2)));
            Assert.Equal("[1, 3, 16, 16]", Out("avgpool2d", [[1, 3, 32, 32]], L("kernel_size", 3, 3), L("stride", 2, 2), L("padding", 1, 1)));
            Assert.Equal("[1, 3, 2]", Out("maxpool1d", [[1, 3, 5]], L("kernel_size", 2)));
            Assert.Equal("[1, 3, 3]", Out("maxpool1d", [[1, 3, 5]], L("kernel_size", 2), B("ceil_mode", true)));
            Assert.Equal("[1, 3, 4]", Out("maxpool1d", [[1, 3, 6]], L("kernel_size", 2), L("padding", 1), B("ceil_mode", true)));
            // ceil would give 4, but the 4th window would start in the right padding, so it is dropped
            Assert.Equal("[1, 3, 3]", Out("maxpool1d", [[1, 3, 5]], L("kernel_size", 2), L("padding", 1), B("ceil_mode", true)));
            Fails(InvalidAttr, "maxpool2d", [[1, 3, 32, 32]], L("kernel_size", 2, 2), L("padding", 2, 2));
            Fails(RankMismatch, "maxpool2d", [[3, 32, 32]], L("kernel_size", 2, 2));
            Fails(InvalidShape, "maxpool1d", [[1, 3, 2]], L("kernel_size", 3));
        }

        [Fact]
        public void ConvPool()
        {
            Assert.Equal("[1, 16, 15, 15]", Out("hfx2.conv2d_maxpool", [[1, 3, 32, 32], [16, 3, 3, 3]], L("pool_kernel", 2, 2)));
            Assert.Equal("[1, 16, 10, 10]", Out("hfx2.conv2d_bn_relu_avgpool", [[1, 3, 32, 32], [16, 3, 3, 3], [16], [16]], L("pool_kernel", 3, 3)));
            Fails(InvalidAttr, "hfx2.conv2d_maxpool", [[1, 3, 32, 32], [16, 3, 3, 3]], L("pool_kernel", 2));
        }

        [Fact]
        public void LinearFamilies()
        {
            Assert.Equal("[8, 10, 32]", Out("hfx2.linear", [[8, 10, 64], [32, 64], [32]]));
            Assert.Equal("[8, 32]", Out("hfx2.layernorm_linear", [[8, 64], [64], [32, 64]]));
            Assert.Equal("[8, 32]", Out("hfx2.norm_add_linear", [[8, 64], [8, 64], [64], [32, 64]]));
            var e = Fails(ShapeMismatch, "hfx2.linear", [[8, 64], [32, 48], [32]]);
            Assert.Equal(1, e.Input);
            e = Fails(ShapeMismatch, "hfx2.linear", [[8, 64], [32, 64], [16]]);
            Assert.Equal(2, e.Input);
        }

        [Fact]
        public void GatedLinear()
        {
            Assert.Equal("[8, 128]", Out("hfx2.swiglu", [[8, 64], [256, 64]]));
            Assert.Equal("[8, 128]", Out("hfx2.geglu_linear", [[8, 64], [256, 64], [256]]));
            Fails(InvalidShape, "hfx2.reglu", [[8, 64], [255, 64]]);
            Fails(ShapeMismatch, "hfx2.swiglu_linear", [[8, 64], [256, 64], [128]]);
        }

        [Fact]
        public void Bilinear()
        {
            Assert.Equal("[8, 7]", Out("hfx2.bilinear", [[8, 3], [8, 5], [7, 3, 5]]));
            Fails(ShapeMismatch, "hfx2.bilinear", [[8, 3], [4, 5], [7, 3, 5]]);
            Fails(ShapeMismatch, "hfx2.bilinear", [[8, 3], [8, 5], [7, 5, 3]]);
        }

        [Fact]
        public void Attention()
        {
            Assert.Equal("[2, 8, 10, 32]", Out("hfx3.scaled_dot_product_attn", [[2, 8, 10, 64], [2, 8, 20, 64], [2, 8, 20, 32]]));
            Assert.Equal("[2, 8, 10, 64]", Out("hfx3.grouped_query_attn", [[2, 8, 10, 64], [2, 2, 10, 64], [2, 2, 10, 64]]));
            Assert.Equal("[2, 10, 64]", Out("hfx3.cross_attn", [[2, 10, 64], [2, 20, 64]]));
            Fails(ShapeMismatch, "hfx3.flash_attn", [[2, 8, 10, 64], [2, 8, 10, 32], [2, 8, 10, 64]]);
            Fails(ShapeMismatch, "hfx3.flash_attn", [[2, 8, 10, 64], [2, 8, 10, 64], [2, 8, 12, 64]]);
            Fails(ShapeMismatch, "hfx3.grouped_query_attn", [[2, 8, 10, 64], [2, 3, 10, 64], [2, 3, 10, 64]]);
            Fails(ShapeMismatch, "hfx3.flash_attn", [[2, 8, 10, 64], [4, 8, 10, 64], [4, 8, 10, 64]]);
        }

        [Fact]
        public void Losses()
        {
            Assert.Equal("[]", Out("hfx2.mse_loss", [[8, 4], [8, 4]]));
            Assert.Equal("[8, 4]", Out("hfx2.huber_loss", [[8, 4], [8, 4]], I("reduction", 0)));
            Fails(ShapeMismatch, "hfx2.mae_loss", [[8, 4], [8, 1]]);
            Fails(InvalidAttr, "hfx2.mse_loss", [[8, 4], [8, 4]], I("reduction", 3));

            Assert.Equal("[]", Out("hfx2.cross_entropy", [[8, 10], [8]]));
            Assert.Equal("[8, 5]", Out("hfx2.softmax_cross_entropy", [[8, 10, 5], [8, 5]], I("reduction", 0)));
            var e = Fails(ShapeMismatch, "hfx2.cross_entropy", [[8, 10], [8, 10]]);
            Assert.Contains("[8]", e.Message);
            Fails(RankMismatch, "hfx2.log_softmax_nll", [[10], []]);
        }

        [Fact]
        public void Embeddings()
        {
            Assert.Equal("[4, 16, 128]", Out("hfx3.sinusoidal_embed", [[4, 16]], I("dim", 128)));
            Fails(InvalidAttr, "hfx3.sinusoidal_embed", [[4, 16]], I("dim", 0));
            Assert.Equal("[4, 16, 64]", Out("hfx3.learned_embed", [[4, 16], [1000, 64]]));
            Fails(RankMismatch, "hfx3.embed_dropout", [[4, 16], [1000]]);
            Assert.Equal("[4, 16, 64]", Out("hfx3.tok_pos_embed", [[4, 16], [16], [1000, 64], [512, 64]]));
            Fails(ShapeMismatch, "hfx3.tok_pos_embed", [[4, 16], [4, 16], [1000, 64], [512, 32]]);
            Fails(ShapeMismatch, "hfx3.embed_add_layernorm", [[4, 16], [4, 17], [1000, 64], [512, 64], [64]]);
        }
    }
}
