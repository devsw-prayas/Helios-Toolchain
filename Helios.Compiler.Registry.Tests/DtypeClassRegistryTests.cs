namespace Helios.Compiler.Registry.Tests
{
    public class DtypeClassRegistryTests
    {
        [Fact]
        public void DtypeEnumMatchesTheDtypeIds()
        {
            Assert.Equal(DtypeRegistry.DTypeRegistry.Count, Enum.GetValues<Dtype>().Length);
            var byId = DtypeRegistry.DTypeRegistry.ToDictionary(kv => kv.Value, kv => kv.Key);
            foreach (var d in Enum.GetValues<Dtype>())
                Assert.True(byId.ContainsKey((byte)d), $"{d} has no id in DtypeRegistry");
        }

        [Fact]
        public void EveryClassThatReadsInputsHasRows()
        {
            foreach (var c in Enum.GetValues<DtypeClass>())
            {
                if (c is DtypeClass.None or DtypeClass.Declared or DtypeClass.FromAttr) continue;
                Assert.True(DtypeClassRegistry.Rows.ContainsKey(c), $"{c} has no rows");
                foreach (var row in DtypeClassRegistry.Rows[c])
                    Assert.NotEmpty(row.Outputs);
            }
        }

        [Theory]
        [InlineData(Dtype.Float16, Dtype.Float16, Dtype.Float32, Dtype.Float16)]
        [InlineData(Dtype.BFloat16, Dtype.BFloat16, Dtype.Float32, Dtype.BFloat16)]
        [InlineData(Dtype.Tf32, Dtype.Tf32, Dtype.Float32, Dtype.Float32)]
        [InlineData(Dtype.Float8E4M3, Dtype.Float8E5M2, Dtype.Float32, Dtype.BFloat16)]
        [InlineData(Dtype.UInt8, Dtype.Int8, Dtype.Int32, Dtype.Int32)]
        [InlineData(Dtype.Float64, Dtype.Float64, Dtype.Float64, Dtype.Float64)]
        public void MmaRows(Dtype a, Dtype b, Dtype acc, Dtype defaultOut)
        {
            Assert.True(DtypeClassRegistry.TryFind(DtypeClass.Mma, a, b, out var row));
            Assert.Equal(acc, row.Accumulate);
            Assert.Equal(defaultOut, row.Outputs[0]);
        }

        [Theory]
        [InlineData(Dtype.Float16, Dtype.Float32)]
        [InlineData(Dtype.Float32, Dtype.Float16)]
        [InlineData(Dtype.Int32, Dtype.Int32)]
        [InlineData(Dtype.Bool, Dtype.Bool)]
        [InlineData(Dtype.Int8, Dtype.Float16)]
        public void MmaRejectsUnsupportedPairs(Dtype a, Dtype b) => Assert.False(DtypeClassRegistry.TryFind(DtypeClass.Mma, a, b, out _));

        [Fact]
        public void ReductionsAccumulateWide()
        {
            Assert.True(DtypeClassRegistry.TryFind(DtypeClass.Reduce, Dtype.Int8, Dtype.Int8, out var r));
            Assert.Equal(Dtype.Int64, r.Accumulate);
            Assert.False(DtypeClassRegistry.TryFind(DtypeClass.ReduceFloat, Dtype.Int8, Dtype.Int8, out _));
            Assert.True(DtypeClassRegistry.TryFind(DtypeClass.ReduceFloat, Dtype.BFloat16, Dtype.BFloat16, out r));
            Assert.Equal([Dtype.BFloat16, Dtype.Float32], r.Outputs);
            Assert.False(DtypeClassRegistry.TryFind(DtypeClass.Loss, Dtype.Float64, Dtype.Float64, out _));
        }

        [Fact]
        public void BoolOnlyWhereItMakesSense()
        {
            Assert.False(DtypeClassRegistry.TryFind(DtypeClass.Elementwise, Dtype.Bool, Dtype.Bool, out _));
            Assert.False(DtypeClassRegistry.TryFind(DtypeClass.ElementwiseFloat, Dtype.Int32, Dtype.Int32, out _));
            Assert.True(DtypeClassRegistry.TryFind(DtypeClass.Logical, Dtype.Bool, Dtype.Bool, out _));
            Assert.False(DtypeClassRegistry.TryFind(DtypeClass.Logical, Dtype.Int8, Dtype.Int8, out _));
            Assert.True(DtypeClassRegistry.TryFind(DtypeClass.ShapeOnly, Dtype.Bool, Dtype.Bool, out _));
        }

        [Fact]
        public void EverySchemaHasOneRolePerInput()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
            {
                Assert.Equal(s.Inputs.Length, s.InputRoles.Length);
                Assert.True((s.Dtype == DtypeClass.None) == (s.Outputs.Length == 0), s.Name);
                Assert.True((s.Dtype == DtypeClass.Declared) == (s.Shape == ShapeRule.Declared), s.Name);
            }
        }

        [Fact]
        public void MmaOpsHaveAnOperandPair()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
                if (s.Dtype == DtypeClass.Mma)
                    Assert.True(s.InputRoles.Count(r => r == DtypeRole.Data) >= 2, s.Name);
        }

        [Theory]
        [InlineData("hfx2.linear", "Data Data Result")]
        [InlineData("where", "Bool Data Data")]
        [InlineData("hadx.grad", "Float Data")]
        [InlineData("hfx2.cross_entropy", "Data Index")]
        [InlineData("hfx3.learned_embed", "Index Data")]
        [InlineData("shape", "Any")]
        [InlineData("hadx.adam_step", "Data Data Data Data Float Any")]
        public void InputRoles(string op, string roles) =>
            Assert.Equal(roles, string.Join(" ", OpSchemaRegistry.Schemas[op].InputRoles));
    }
}
