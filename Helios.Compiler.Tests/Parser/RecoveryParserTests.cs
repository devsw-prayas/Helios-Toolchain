using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>Error recovery: one error per line, resync at the next line or block end, keep going.</summary>
    public class RecoveryParserTests
    {
        private const string Init = "    init():\n        self.w = param()\n";
        private const string Bwd = "    backward() = default\n";

        [Fact]
        public void BadStatementDoesNotHideTheNextOne()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = = x\n        z = )\n        return z\n" + Bwd);
            Assert.Equal(
                "H-0200-0010 5:13 expected expression, got '='\n" +
                "H-0100-0009 6:13 unmatched closing bracket ')'\n" +
                "H-0200-0010 6:13 expected expression, got ')'\n",
                r.Messages);
            Assert.Contains("(assign y <error>)\n      (assign z <error>)\n      (return z))", r.Printed);
        }

        [Fact]
        public void TupleAssignmentParses()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        a, b = chunk(x, chunks=2)\n        return a\n" + Bwd);
            Assert.Equal("", r.Messages);
            Assert.Contains("(assign (a b) (call chunk x (kw chunks 2)))", r.Printed);
        }

        [Theory]
        [InlineData("        a, = x\n", "H-0200-0016 5:12 expected a name after ',' in an assignment, got '='\n")]
        [InlineData("        a, b x\n", "H-0200-0016 5:14 expected '=', got 'x'\n")]
        [InlineData("        a, 1 = x\n", "H-0200-0016 5:12 expected a name after ',' in an assignment, got '1'\n")]
        public void BadTupleAssignmentDoesNotHideTheNextLine(string line, string messages)
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n" + line + "        return x\n" + Bwd);
            Assert.Equal(messages, r.Messages);
            Assert.Contains("(return x)", r.Printed);
        }

        [Fact]
        public void BadHeaderStillParsesTheBody()
        {
            var r = Unit("model M:\n    init(a: tensor):\n        self.w = param()\n    forward(x) oops:\n        return x\n" + Bwd);
            Assert.Equal(
                "H-0200-0006 2:13 expected 'int' or 'float', got 'tensor'\n" +
                "H-0200-0005 4:16 expected ':' after block header, got 'oops'\n",
                r.Messages);
            Assert.Contains("(set self.w (call param))", r.Printed);
            Assert.Contains("(return x)", r.Printed);
        }

        [Fact]
        public void MissingColonOnModel()
        {
            var r = Unit("model M\n" + Init);
            Assert.Contains("H-0200-0005 1:8 expected ':' after block header, got end of line\n", r.Messages);
        }

        [Fact]
        public void BadIndentation()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = x\n            z = y\n        return y\n" + Bwd);
            Assert.Equal("H-0200-0016 6:13 unexpected indent\n", r.Messages);
            Assert.Contains("(assign y x)\n      (return y))", r.Printed);
        }

        [Fact]
        public void InconsistentDedentKeepsParsing()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = x\n      return y\n" + Bwd);
            Assert.Equal("H-0100-0006", r.Codes);
            Assert.Contains("(backward default)", r.Printed);
        }

        [Fact]
        public void UnclosedParen()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = f(x\n        return y\n" + Bwd);
            // The open bracket joins every following line, so the rest of the file becomes one argument list.
            Assert.Contains("H-0100-0010 5:14 unclosed bracket\n", r.Messages);
            Assert.Contains("(assign y (call f x", r.Printed);
            Assert.NotNull(r.Tree);
        }

        [Fact]
        public void PositionalAfterKwarg()
        {
            var r = Unit("model M:\n    init():\n        self.a = Attention(heads=8, 512)\n    forward(x):\n        return x\n" + Bwd);
            Assert.Equal("H-0200-0031 3:37 positional argument after keyword argument\n", r.Messages);
        }

        [Fact]
        public void NoIndentedBlock()
        {
            var r = Unit("model M:\n    init():\n    forward(x):\n        return x\n" + Bwd);
            Assert.Equal("H-0200-0038 3:5 expected an indented block\n", r.Messages);
            Assert.Contains("(init (params))", r.Printed);
        }

        [Fact]
        public void WrongStatementKindInInit()
        {
            var r = Unit("model M:\n    init():\n        w = param()\n        self.v = param()\n    forward(x):\n        return x\n" + Bwd);
            Assert.Equal("H-0200-0016 3:9 expected 'self.<name> = ...', got 'w'\n", r.Messages);
            Assert.Contains("(set self.v (call param))", r.Printed);
        }

        [Fact]
        public void LexerErrorTokenGetsNoSecondError()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = $\n        return y\n" + Bwd);
            Assert.Equal("H-0100-0001", r.Codes);
        }

        [Fact]
        public void GarbageAtTopLevel()
        {
            var r = Unit("1 + 2\nmodel M:\n" + Init + "    forward(x):\n        return x\n" + Bwd);
            Assert.Equal("H-0200-0001 1:1 expected 'model', 'include' or 'run', got '1'\n", r.Messages);
            Assert.Single(r.Tree!.Models);
        }

        [Fact]
        public void AtMostOneParserErrorPerLine()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = f(, , ) + * / tuple()\n        return y\n" + Bwd);
            Assert.Equal(1, r.Diagnostics.Count);
        }

        [Fact]
        public void UnclosedRunAtEndOfFile()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        return x\n" + Bwd + "run M(\n");
            // Pins today's output: the unclosed '(' joins to EOF, so the run line also yields the EOF block errors.
            Assert.Equal(
                "H-0200-0014 7:5 run needs a forward(...) line\n" +
                "H-0100-0010 7:6 unclosed bracket\n" +
                "H-0200-0010 8:1 expected expression, got end of line\n" +
                "H-0200-0038 8:1 expected an indented block\n",
                r.Messages);
            Assert.Single(r.Tree!.Models);
        }

        [Fact]
        public void ModelCutOffAfterHeader()
        {
            var r = Unit("model M:\n");
            Assert.Equal("H-0200-0038 2:1 expected an indented block\n", r.Messages);
            Assert.Single(r.Tree!.Models);
        }

        [Fact]
        public void SecondModelParsesAfterABrokenFirst()
        {
            var r = Unit("model A:\n    init(a: tensor):\n        self.w = param()\n    forward(x):\n        return x +\n" + Bwd +
                         "model B:\n" + Init + "    forward(x):\n        return x\n" + Bwd);
            Assert.Equal(
                "H-0200-0006 2:13 expected 'int' or 'float', got 'tensor'\n" +
                "H-0200-0010 5:19 expected expression, got end of line\n",
                r.Messages);
            Assert.Equal(2, r.Tree!.Models.Length);
            Assert.Contains("(model B", r.Printed);
        }

        [Fact]
        public void BrokenSubmodelCallArguments()
        {
            var r = Unit("model M:\n" + Init + "    forward(x):\n        y = self.f(x, a=)\n        return y\n" + Bwd);
            Assert.Equal("H-0200-0010 5:25 expected expression, got ')'\n", r.Messages);
            Assert.Contains("(return y)", r.Printed);
        }

        [Theory]
        [InlineData("model M:\n    init():\n        self.w = param(\n")]
        [InlineData("model\n")]
        [InlineData("include\n")]
        [InlineData("run\n")]
        [InlineData("model M:\n    forward(x):\n        return x\n")]
        [InlineData("model M:\n  init():\n      self.w = param()\n    forward(x):\n")]
        public void EveryDiagnosticSpanIsInsideTheSource(string src)
        {
            var r = Unit(src);
            Assert.True(r.Diagnostics.HasErrors);
            foreach (var d in r.Diagnostics.InOrder())
                Assert.InRange(d.Location.Span.End, d.Location.Span.Start, r.Source.Length);
        }
    }
}
