namespace Helios.Compiler.Registry.Tests
{
    public class RegistryInitTests
    {
        [Fact]
        public void FusionPatternRegistryInitializes()
        {
            Assert.NotEmpty(FusionPatternRegistry.Patterns);
            Assert.NotEmpty(FusionPatternRegistry.FullExpansions);
        }

        private static string Expanded(string key) => string.Join("; ", FusionPatternRegistry.FullExpansions[key].Select(s =>
            $"{OpCodeRegistry.OpcodeRegistry.First(kv => kv.Value == s.Code).Key}({string.Join(",", s.Operands)})"));

        [Fact]
        public void NestedFusionsAreInlinedWithTheirArguments()
        {
            Assert.Equal("transpose(t0,k); matmul(t1,q,t0); mul(t2,t1,scale); softmax(t3,t2); matmul(dst,t3,v)",
                         Expanded("hfx3.scaled_dot_product_attn"));
            Assert.Equal(Expanded("hfx3.scaled_dot_product_attn"), Expanded("hfx3.flash_attn"));
            Assert.Equal("matmul(t0,input,w1); add(t1,t0,bias1); gelu(t2,t1); matmul(t3,t2,w2); add(dst,t3,bias2)",
                         Expanded("hfx3.ffn_gelu"));
            // ffn_gelu's biases are not passed, so they stay visible as unbound names
            Assert.Contains("add(t2,t1,hfx3.ffn_gelu.bias1)", Expanded("hfx3.pre_norm_ffn"));
        }

        [Fact]
        public void FullExpansionsAreInSsaForm()
        {
            foreach (var (key, steps) in FusionPatternRegistry.FullExpansions)
            {
                var defined = new HashSet<string>();
                foreach (var s in steps)
                {
                    Assert.False(FusionPatternRegistry.Patterns.Values.Any(p => p.Code == s.Code), $"{key} still has a fused step");
                    for (int i = 0; i < FusionPatternRegistry.OutputCount(s); i++)
                        Assert.True(defined.Add(s.Operands[i]), $"{key} defines {s.Operands[i]} twice");
                }
                Assert.Equal("dst", steps[^1].Operands[0]);
            }
        }

        [Fact]
        public void GradRuleRegistryInitializes()
        {
            Assert.NotEmpty(GradRuleRegistry.GradRules);
        }

        [Fact]
        public void FusionPatternOpcodesExistInOpCodeRegistry()
        {
            var known = OpCodeRegistry.OpcodeRegistry.Values.ToHashSet();
            var missing = FusionPatternRegistry.Patterns
                .SelectMany(kv => kv.Value.ExpSteps.Select(s => s.Code).Prepend(kv.Value.Code))
                .Where(c => !known.Contains(c))
                .Distinct()
                .ToList();

            Assert.Empty(missing);
        }
    }
}
