using static Helios.Compiler.Tests.Shapes.ShapeTestHelper;

namespace Helios.Compiler.Tests.Shapes
{
    public class LayoutShapeRuleTests
    {
        [Fact]
        public void Flatten()
        {
            Assert.Equal("[24]", Out("flatten", [[2, 3, 4]]));
            Assert.Equal("[2, 12]", Out("flatten", [[2, 3, 4]], I("start_dim", 1)));
            Assert.Equal("[6, 4]", Out("flatten", [[2, 3, 4]], I("end_dim", -2)));
            Assert.Equal("[1]", Out("flatten", [[]]));
            Fails(InvalidAttr, "flatten", [[2, 3, 4]], I("start_dim", 2), I("end_dim", 1));
            Fails(AxisOutOfRange, "flatten", [[2, 3]], I("start_dim", 3));
        }

        [Fact]
        public void SqueezeAndUnsqueeze()
        {
            Assert.Equal("[3]", Out("squeeze", [[1, 3, 1]]));
            Assert.Equal("[3, 1]", Out("squeeze", [[1, 3, 1]], L("axes", 0)));
            var e = Fails(InvalidShape, "squeeze", [[1, 3]], L("axes", 1));
            Assert.Equal(0, e.Input);
            Fails(InvalidAttr, "squeeze", [[1, 3]], L("axes", 0, -2));

            Assert.Equal("[1, 2, 3]", Out("unsqueeze", [[2, 3]], I("axis", 0)));
            Assert.Equal("[2, 3, 1]", Out("unsqueeze", [[2, 3]], I("axis", 2)));
            Assert.Equal("[2, 3, 1]", Out("unsqueeze", [[2, 3]], I("axis", -1)));
            Assert.Equal("[1, 2, 3]", Out("unsqueeze", [[2, 3]], I("axis", -3)));
            Fails(AxisOutOfRange, "unsqueeze", [[2, 3]], I("axis", 3));
        }

        [Fact]
        public void Permute()
        {
            Assert.Equal("[4, 2, 3]", Out("permute", [[2, 3, 4]], L("perm", 2, 0, 1)));
            Assert.Equal("[4, 2, 3]", Out("permute", [[2, 3, 4]], L("perm", -1, 0, 1)));
            Fails(InvalidAttr, "permute", [[2, 3, 4]], L("perm", 0, 0, 1));
            Fails(InvalidAttr, "permute", [[2, 3, 4]], L("perm", 0, 1));
        }

        [Fact]
        public void ConcatAndStack()
        {
            Assert.Equal("[2, 9]", Out("concat", [[2, 3], [2, 5], [2, 1]], I("axis", 1)));
            var e = Fails(ShapeMismatch, "concat", [[2, 3], [4, 5]], I("axis", 1));
            Assert.Equal(1, e.Input);
            Fails(RankMismatch, "concat", [[2, 3], [2]]);

            Assert.Equal("[3, 2, 4]", Out("stack", [[2, 4], [2, 4], [2, 4]]));
            Assert.Equal("[2, 4, 2]", Out("stack", [[2, 4], [2, 4]], I("axis", -1)));
            Fails(ShapeMismatch, "stack", [[2, 4], [2, 5]]);
        }

        [Fact]
        public void SplitChunkUnstack()
        {
            Assert.Equal("[2, 3] [2, 5]", Outs("split", [[2, 8]], L("sizes", 3, 5), I("axis", 1)));
            Fails(InvalidShape, "split", [[2, 8]], L("sizes", 3, 4), I("axis", 1));
            Fails(InvalidAttr, "split", [[2, 8]], L("sizes", 8, 0), I("axis", 1));

            Assert.Equal("[2, 4] [2, 4]", Outs("chunk", [[2, 8]], I("chunks", 2), I("axis", 1)));
            var e = Fails(InvalidShape, "chunk", [[2, 10]], I("chunks", 3), I("axis", 1));
            Assert.Contains("divide evenly", e.Message);
            Fails(InvalidAttr, "chunk", [[2, 10]], I("chunks", 0));

            Assert.Equal("[4] [4] [4]", Outs("unstack", [[3, 4]]));
        }

        [Fact]
        public void Pad()
        {
            Assert.Equal("[5, 7]", Out("pad", [[2, 3]], L("pads", 1, 2, 0, 4)));
            Assert.Equal("[1, 3]", Out("pad", [[2, 3]], L("pads", -1, 0, 0, 0)));
            Fails(InvalidAttr, "pad", [[2, 3]], L("pads", 1, 1));
            Fails(InvalidShape, "pad", [[2, 3]], L("pads", 2, 0, 0, 0), I("mode", 1));
            Fails(InvalidAttr, "pad", [[2, 3]], L("pads", -1, 0, 0, 0), I("mode", 2));
            Fails(InvalidAttr, "pad", [[2, 3]], L("pads", 0, 0, 0, 0), I("mode", 3));
            Fails(InvalidShape, "pad", [[2, 3]], L("pads", -2, 0, 0, 0));
        }

        [Fact]
        public void Slice()
        {
            Assert.Equal("[3, 4]", Out("slice", [[10, 4]], L("starts", 2), L("ends", 5)));
            Assert.Equal("[10, 2]", Out("slice", [[10, 4]], L("starts", 0), L("ends", 4), L("axes", 1), L("steps", 2)));
            Assert.Equal("[2, 4]", Out("slice", [[10, 4]], L("starts", -2), L("ends", long.MaxValue)));
            Assert.Equal("[10, 4]", Out("slice", [[10, 4]], L("starts", -1), L("ends", long.MinValue), L("steps", -1)));
            Assert.Equal("[4, 4]", Out("slice", [[10, 4]], L("starts", 9), L("ends", 1), L("steps", -2)));
            Fails(InvalidShape, "slice", [[10, 4]], L("starts", 5), L("ends", 5));
            Fails(InvalidAttr, "slice", [[10, 4]], L("starts", 0), L("ends", 5), L("steps", 0));
            Fails(InvalidAttr, "slice", [[10, 4]], L("starts", 0, 0), L("ends", 5));
            Fails(InvalidAttr, "slice", [[10, 4]], L("starts", 0, 0), L("ends", 5, 2), L("axes", 0, 0));
        }

        [Fact]
        public void Narrow()
        {
            Assert.Equal("[2, 3]", Out("narrow", [[2, 8]], I("axis", 1), I("start", 5), I("length", 3)));
            Assert.Equal("[2, 2]", Out("narrow", [[2, 8]], I("axis", 1), I("start", -2), I("length", 2)));
            Fails(InvalidShape, "narrow", [[2, 8]], I("axis", 1), I("start", 6), I("length", 3));
            Fails(InvalidAttr, "narrow", [[2, 8]], I("axis", 1), I("start", 8), I("length", 1));
            Fails(InvalidAttr, "narrow", [[2, 8]], I("axis", 1), I("start", 0), I("length", 0));
        }

        [Fact]
        public void TileAndRepeatFollowNumpyTile()
        {
            Assert.Equal("[4, 9]", Out("tile", [[2, 3]], L("reps", 2, 3)));
            Assert.Equal("[2, 6]", Out("tile", [[2, 3]], L("reps", 2)));
            Assert.Equal("[5, 2, 3]", Out("repeat", [[2, 3]], L("repeats", 5, 1, 1)));
            Fails(InvalidAttr, "tile", [[2, 3]], L("reps", 0));
        }
    }
}
