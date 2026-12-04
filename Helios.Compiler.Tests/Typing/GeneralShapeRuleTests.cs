using Helios.Compiler.Registry;
using Helios.Compiler.Typing;
using static Helios.Compiler.Tests.Typing.ShapeTestHelper;

namespace Helios.Compiler.Tests.Typing
{
    public class GeneralShapeRuleTests
    {
        [Fact]
        public void SameAsInputAndMatchInputs()
        {
            Assert.Equal("[2, 3]", Out("relu", [[2, 3]]));
            Assert.Equal("[4]", Out("take", [[2, 3], [4]]));
            Assert.Equal("[8, 4] [8, 4] [8, 4]", Outs("hadx.adam_step", [[8, 4], [8, 4], [8, 4], [8, 4], [], []]));
        }

        [Theory]
        [InlineData(new long[] { 2, 3 }, new long[] { 3 }, "[2, 3]")]
        [InlineData(new long[] { 4, 1, 5 }, new long[] { 3, 1 }, "[4, 3, 5]")]
        [InlineData(new long[] { }, new long[] { 7 }, "[7]")]
        public void BroadcastFollowsNumpy(long[] a, long[] b, string expected) => Assert.Equal(expected, Out("add", [a, b]));

        [Fact]
        public void BroadcastRejectsIncompatibleDims()
        {
            var e = Fails(ShapeMismatch, "add", [[2, 3], [4]]);
            Assert.Equal(1, e.Input);
            Fails(ShapeMismatch, "where", [[2, 3], [2, 3], [5, 3]]);
        }

        [Fact]
        public void MatMulShapes()
        {
            Assert.Equal("[2, 5]", Out("matmul", [[2, 3], [3, 5]]));
            Assert.Equal("[8, 2, 5]", Out("batch_matmul", [[8, 2, 3], [1, 3, 5]]));
            Assert.Equal("[3, 5]", Out("matmul", [[2, 3], [2, 5]], B("transpose_a", true)));
            Assert.Equal("[2, 5]", Out("matmul", [[2, 3], [5, 3]], B("transpose_b", true)));
            Assert.Equal("[2, 5]", Out("hfx2.matmul_add", [[2, 3], [3, 5], [5]]));
        }

        [Fact]
        public void MatMulErrors()
        {
            Fails(ShapeMismatch, "matmul", [[2, 3], [4, 5]]);
            Fails(RankMismatch, "matmul", [[3], [3, 5]]);
            Fails(ShapeMismatch, "batch_matmul", [[8, 2, 3], [7, 3, 5]]);
        }

        [Fact]
        public void TransposeSwapsTwoDims()
        {
            Assert.Equal("[2, 4, 3]", Out("transpose", [[2, 3, 4]]));
            Assert.Equal("[4, 3, 2]", Out("transpose", [[2, 3, 4]], I("dim0", 0), I("dim1", 2)));
            Fails(AxisOutOfRange, "transpose", [[2, 3]], I("dim0", 2));
        }

        [Fact]
        public void ReshapeKeepsNumelAndInfersOneDim()
        {
            Assert.Equal("[6, 4]", Out("reshape", [[2, 3, 4]], L("shape", 6, 4)));
            Assert.Equal("[2, 12]", Out("reshape", [[2, 3, 4]], L("shape", 2, -1)));
            Fails(InvalidShape, "reshape", [[2, 3, 4]], L("shape", 5, 5));
            Fails(InvalidShape, "reshape", [[2, 3, 4]], L("shape", 5, -1));
            Fails(InvalidAttr, "reshape", [[2, 3, 4]], L("shape", -1, -1));
            Fails(InvalidAttr, "reshape", [[2, 3, 4]], L("shape", 0, 24));
        }

        [Fact]
        public void RandomOpsTakeTheShapeAttribute()
        {
            Assert.Equal("[3, 4]", Out("random_normal", [], L("shape", 3, 4)));
            Fails(InvalidAttr, "random_uniform", [], L("shape", 3, -1));
        }

        [Fact]
        public void ExpandBroadcastsToTheTarget()
        {
            Assert.Equal("[5, 3, 4]", Out("expand", [[3, 1]], L("shape", 5, -1, 4)));
            Assert.Equal("[3, 4]", Out("expand", [[3, 4]], L("shape", 3, 4)));
            Fails(InvalidShape, "expand", [[3, 2]], L("shape", 3, 4));
            Fails(InvalidAttr, "expand", [[3, 2]], L("shape", 2));
            Fails(InvalidAttr, "expand", [[3]], L("shape", -1, 3));
        }

        [Fact]
        public void ReduceOverAxes()
        {
            Assert.Equal("[]", Out("reduce_sum", [[2, 3, 4]]));
            Assert.Equal("[2, 4]", Out("reduce_mean", [[2, 3, 4]], L("axes", 1)));
            Assert.Equal("[2, 1, 1]", Out("reduce_max", [[2, 3, 4]], L("axes", -1, 1), B("keepdims", true)));
            Fails(AxisOutOfRange, "reduce_sum", [[2, 3]], L("axes", 2));
            Fails(InvalidAttr, "reduce_sum", [[2, 3]], L("axes", 1, -1));
        }

        [Fact]
        public void OpsWithoutOutputsInferNothing()
        {
            Assert.Equal("", Outs("assert", [[]]));
            Assert.Equal("", Outs("hcx.if_begin", [[]]));
        }

        [Fact]
        public void DeclaredShapesHaveNoInference()
        {
            var op = OpSchemaRegistry.Schemas["param"];
            Assert.Throws<InvalidOperationException>(() => ShapeInference.Infer(op, [], OpAttrs.Defaults(op), []));
        }

        [Fact]
        public void OverflowIsAnErrorNotACrash()
        {
            var e = Fails(InvalidShape, "flatten", [[1L << 40, 1L << 40]]);
            Assert.Contains("64 bits", e.Message);
        }

        [Fact]
        public void AutodiffShapes()
        {
            Assert.Equal("[2, 3, 4]", Out("hadx.jacobian", [[2], [3, 4]]));
            Assert.Equal("[3, 4, 3, 4]", Out("hadx.hessian", [[], [3, 4]]));
            Assert.Equal("[5, 5]", Out("hadx.fisher", [[8], [5]]));
            Fails(RankMismatch, "hadx.hessian", [[2], [3]]);
            Assert.Equal("[]", Out("hadx.check_overflow", [[3, 4]]));
            Assert.Equal("[]", Out("hadx.dynamic_scale", [[]]));
        }
    }
}
