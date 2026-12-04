using Helios.Tools.SchemaGen;

namespace Helios.Compiler.Registry.Tests
{
    public class OpSchemaRegistryTests
    {
        [Fact]
        public void EverySchemaNamesAKnownOpcode()
        {
            foreach (var (name, schema) in OpSchemaRegistry.Schemas)
            {
                Assert.True(OpCodeRegistry.OpcodeRegistry.TryGetValue(name, out var code), $"{name}: not in OpCodeRegistry");
                Assert.Equal(code, schema.Code);
            }
        }

        [Fact]
        public void EveryOpcodeHasExactlyOneSchema()
        {
            // Duplicate schema names are rejected by SchemaGen and by ToFrozenDictionary, so equal counts plus no missing names means 1:1.
            var missing = OpCodeRegistry.OpcodeRegistry.Keys.Where(k => !OpSchemaRegistry.Schemas.ContainsKey(k)).ToList();
            Assert.True(missing.Count == 0, "Missing schemas: " + string.Join(", ", missing));
            Assert.Equal(OpCodeRegistry.OpcodeRegistry.Count, OpSchemaRegistry.Schemas.Count);
        }

        [Fact]
        public void ApprovedGateSchemasAreNotMarkedForReview()
        {
            string[] approved = ["add", "matmul", "transpose", "reshape", "softmax", "layernorm", "conv2d",
                                 "hfx2.linear_gelu", "hfx3.flash_attn", "hadx.adam_step"];

            Assert.All(approved, n => Assert.False(OpSchemaRegistry.Schemas[n].Review, n));
        }

        [Fact]
        public void AttrKeysAndNamesUniquePerOp()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
            {
                Assert.Equal(s.Attrs.Length, s.Attrs.Select(a => a.Key).Distinct().Count());
                Assert.Equal(s.Attrs.Length, s.Attrs.Select(a => a.Name).Distinct().Count());
            }
        }

        [Fact]
        public void ArityIsConsistent()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
            {
                Assert.InRange(s.MinInputs, 0, s.Inputs.Length);
                if (s.MaxInputs != OpSchema.Variadic) Assert.Equal(s.Inputs.Length, s.MaxInputs);
                Assert.Equal(s.Outputs.Length, s.MinOutputs);
                if (s.MaxOutputs != OpSchema.Variadic) Assert.Equal(s.Outputs.Length, s.MaxOutputs);
                Assert.True(s.Outputs.Length <= byte.MaxValue, $"{s.Name}: n_out must fit in u8");
            }
        }

        [Fact]
        public void EveryOpHasAShapeRule()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
                Assert.True(s.Shape != ShapeRule.Unspecified, $"{s.Name}: no shape rule");
        }

        [Fact]
        public void ShapeRuleNoneMatchesOpsWithoutOutputs()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
                Assert.True((s.Shape == ShapeRule.None) == (s.Outputs.Length == 0), $"{s.Name}: None vs {s.Outputs.Length} outputs");
        }

        [Fact]
        public void DefaultsMatchAttrType()
        {
            foreach (var s in OpSchemaRegistry.Schemas.Values)
                foreach (var a in s.Attrs)
                {
                    if (a.Required) Assert.Null(a.Default);
                    else Assert.Equal(a.Type, Assert.IsType<AttrValue>(a.Default).Type);
                }
        }

        [Fact]
        public void GeneratedRegistryIsUpToDate()
        {
            var root = SchemaGenerator.FindRepoRoot(AppContext.BaseDirectory)!;
            var expected = SchemaGenerator.Generate(SchemaGenerator.DefaultSchemasDir(root));
            var actual = File.ReadAllText(SchemaGenerator.DefaultOutputFile(root));

            Assert.True(expected == actual.Replace("\r\n", "\n"),
                "OpSchemaRegistry.g.cs is stale: run `dotnet run --project tools/SchemaGen`");
        }

        [Fact]
        public void AdamStepOutputsAreNewSsaIds()
        {
            var s = OpSchemaRegistry.Schemas["hadx.adam_step"];

            Assert.Equal(["param_out", "m_out", "v_out"], s.Outputs);
            Assert.Equal(6, s.MinInputs);
        }
    }
}
