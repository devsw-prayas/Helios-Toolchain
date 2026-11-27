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
