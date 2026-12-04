using static Helios.Compiler.Tests.Shapes.ShapeTestHelper;

namespace Helios.Compiler.Tests.Shapes
{
    public class IndexingShapeRuleTests
    {
        [Fact]
        public void MetadataOps()
        {
            Assert.Equal("[3]", Out("shape", [[2, 3, 4]]));
            Assert.Equal("[3]", Out("stride", [[2, 3, 4]]));
            Fails(RankMismatch, "shape", [[]]);
            Assert.Equal("[]", Out("size", [[2, 3]], I("axis", -1)));
            Fails(AxisOutOfRange, "size", [[2, 3]], I("axis", 2));
            Assert.Equal("[]", Out("rank", [[2, 3]]));
            Assert.Equal("[]", Out("numel", [[2, 3]]));
        }

        [Fact]
        public void ArgReductions()
        {
            Assert.Equal("[2]", Out("argmax", [[2, 5]]));
            Assert.Equal("[1, 5]", Out("argmin", [[2, 5]], I("axis", 0), B("keepdims", true)));
            Fails(AxisOutOfRange, "argmax", [[2, 5]], I("axis", 2));
        }

        [Fact]
        public void LinearAlgebra()
        {
            Assert.Equal("[]", Out("dot", [[4], [4]]));
            Fails(ShapeMismatch, "dot", [[4], [5]]);
            Fails(RankMismatch, "dot", [[4, 1], [4]]);
            Assert.Equal("[4, 5]", Out("outer", [[4], [5]]));
            Assert.Equal("[]", Out("trace", [[3, 3]]));
            Fails(RankMismatch, "trace", [[3]]);
        }

        [Theory]
        [InlineData(new long[] { 3 }, 0, "[3, 3]")]
        [InlineData(new long[] { 3 }, -2, "[5, 5]")]
        [InlineData(new long[] { 3, 5 }, 0, "[3]")]
        [InlineData(new long[] { 3, 5 }, 3, "[2]")]
        [InlineData(new long[] { 3, 5 }, -1, "[2]")]
        [InlineData(new long[] { 5, 3 }, -1, "[3]")]
        public void Diag(long[] input, long offset, string expected) => Assert.Equal(expected, Out("diag", [input], I("offset", offset)));

        [Fact]
        public void DiagErrors()
        {
            Fails(InvalidShape, "diag", [[3, 5]], I("offset", 5));
            Fails(RankMismatch, "diag", [[2, 3, 4]]);
        }

        [Fact]
        public void GlobalPool()
        {
            Assert.Equal("[8, 16, 1, 1]", Out("gavgpool", [[8, 16, 7, 7]]));
            Assert.Equal("[8, 16, 1]", Out("gmaxpool", [[8, 16, 9]]));
            Fails(RankMismatch, "gmaxpool", [[8, 16]]);
        }

        [Fact]
        public void GatherFamilies()
        {
            Assert.Equal("[4, 2]", Out("gather", [[4, 3], [4, 2]], I("axis", 1)));
            Assert.Equal("[9, 3]", Out("gather", [[4, 3], [9, 3]]));
            Fails(RankMismatch, "gather", [[4, 3], [4]]);
            Fails(ShapeMismatch, "gather", [[4, 3], [5, 2]], I("axis", 1));

            Assert.Equal("[4, 7]", Out("index_select", [[4, 3], [7]], I("axis", 1)));
            Fails(RankMismatch, "index_select", [[4, 3], [7, 1]]);

            Assert.Equal("[3]", Out("select", [[4, 3], []]));
            Fails(RankMismatch, "select", [[4, 3], [1]]);
        }

        [Fact]
        public void TopKHasTwoOutputs()
        {
            Assert.Equal("[2, 3] [2, 3]", Outs("topk", [[2, 10]], I("k", 3)));
            Fails(InvalidAttr, "topk", [[2, 10]], I("k", 11));
            Fails(InvalidAttr, "topk", [[2, 10]], I("k", 0));
        }

        [Fact]
        public void MaskedSelectIsDataDependent()
        {
            var e = Fails(DataDependent, "masked_select", [[2, 3], [2, 3]]);
            Assert.Contains("masked_select", e.Message);
            Assert.True(Helios.Compiler.Registry.DiagnosticRegistry.Notes.ContainsKey(DataDependent));
        }
    }
}
