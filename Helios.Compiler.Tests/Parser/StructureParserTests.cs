using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>The syntactic structure rules (plan S2.5) and the not-yet-specified constructs (S2.6).</summary>
    public class StructureParserTests
    {
        private const string Init = "    init():\n        self.w = param()\n";
        private const string Fwd = "    forward(x):\n        return x\n";
        private const string Bwd = "    backward() = default\n";
        private const string Model = "model M:\n" + Init + Fwd + Bwd;

        [Fact]
        public void MissingOperationsAreEachReported()
        {
            var r = Unit("model M:\n" + Fwd);
            Assert.Equal(
                "H-0200-0002 1:7 model 'M' has no init operation\n" +
                "H-0200-0004 1:7 model 'M' has no backward operation\n",
                r.Messages);
            Assert.Contains("(init <missing>)", r.Printed);
            Assert.Contains("(forward (params x)", r.Printed);
        }

        [Fact]
        public void OutOfOrderOperations()
        {
            var r = Unit("model M:\n" + Fwd + Init + Bwd);
            Assert.Equal("H-0200-0034 4:5 init must come before forward and backward\n", r.Messages);
            Assert.NotNull(r.Diagnostics.InOrder()[0].Note);
            Assert.Contains("(init (params)", r.Printed);
        }

        [Fact]
        public void BackwardBeforeForward()
        {
            Assert.Equal("H-0200-0034 5:5 forward must come before backward\n", Unit("model M:\n" + Init + Bwd + Fwd).Messages);
        }

        [Fact]
        public void DuplicateOperation()
        {
            var r = Unit("model M:\n" + Init + Fwd + Fwd + Bwd);
            Assert.Equal("H-0200-0033 6:5 duplicate forward in model 'M'\n", r.Messages);
        }

        [Fact]
        public void NoModelAtAll()
        {
            Assert.Equal("H-0200-0001 2:1 a file must define at least one model\n", Unit("include \"a.hds\"\n").Messages);
        }

        [Fact]
        public void IncludeAfterModel()
        {
            var r = Unit(Model + "include \"a.hds\"\n");
            Assert.Equal("H-0200-0037", r.Codes);
            Assert.NotNull(r.Diagnostics.InOrder()[0].Note);
            Assert.Single(r.Tree!.Includes);
        }

        [Fact]
        public void RunMustBeLast()
        {
            var r = Unit(Model + "run M():\n    forward(x)\nmodel N:\n" + Init + Fwd + Bwd);
            Assert.Equal("H-0200-0036 9:7 model 'N' is declared after run\n", r.Messages);
        }

        [Fact]
        public void DuplicateRun()
        {
            Assert.Equal("H-0200-0035", Unit(Model + "run M():\n    forward(x)\nrun M():\n    forward(y)\n").Codes);
        }

        [Fact]
        public void RunNeedsForward()
        {
            Assert.Equal("H-0200-0014 7:5 run needs a forward(...) line\n", Unit(Model + "run M():\n    backward() = default\n").Messages);
        }

        [Fact]
        public void RunForwardTakesPositionalArguments()
        {
            Assert.Equal("H-0200-0014", Unit(Model + "run M():\n    forward(x=a)\n").Codes);
        }

        [Fact]
        public void StrayControlFlowKeywordSkipsItsLineAndBlock()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        loop_begin(4, x):\n            x = f(x)\n        return x\n" + Bwd);
            Assert.Equal("H-0200-0032 5:9 'loop_begin': control flow syntax is not yet specified\n", r.Messages);
            Assert.Contains("(forward (params x)\n      (return x))", r.Printed);
        }

        [Fact]
        public void TopLevelControlFlowKeyword()
        {
            Assert.Equal("H-0200-0032", Unit("if_begin(x)\n" + Model).Codes);
        }

        [Fact]
        public void ElseIsJustAName()
        {
            // HCX spells it if_else; a bare 'else' is an ordinary name, so this is an unexpected statement.
            Assert.Equal("H-0200-0001", Unit("else\n" + Model).Codes);
        }
    }
}
