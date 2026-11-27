using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>Golden AST dumps (AstPrinter) followed by the diagnostics, if any.</summary>
    public class ParserGoldenTests
    {
        private static void Golden(string source, [System.Runtime.CompilerServices.CallerMemberName] string test = "")
        {
            var r = Unit(source);
            var dump = r.Printed + (r.Diagnostics.Count == 0 ? "" : "\n" + r.Messages);
            Snapshot.Match(dump, test: test);
        }

        private const string Init = "    init():\n        self.w = param()\n";
        private const string Fwd = "    forward(x):\n        y = x @ self.w\n        return y\n";
        private const string Bwd = "    backward() = default\n";

        [Fact]
        public void FullExample()
        {
            Assert.Equal(0, Unit(TestSources.FullExample).Diagnostics.Count);
            Golden(TestSources.FullExample);
        }

        [Fact] public void MissingForward() => Golden("model M:\n" + Init + Bwd);

        [Fact] public void WrongBlockOrder() => Golden("model M:\n" + Bwd + Fwd + Init);

        [Fact]
        public void BadIndentation() => Golden(
            "model M:\n" + Init +
            "    forward(x):\n" +
            "        y = x\n" +
            "            z = y\n" +   // over-indented
            "      w = y\n" +         // dedent between levels
            "        return w\n" + Bwd);

        [Fact]
        public void UnclosedParen() => Golden("model M:\n" + Init + "    forward(x):\n        y = matmul(x, self.w\n        return y\n" + Bwd);

        [Fact]
        public void PositionalAfterKwarg() => Golden(
            "model M:\n    init(d: int):\n        self.a = Attention(heads=8, d)\n" + Fwd + Bwd);

        [Fact]
        public void StrayControlFlowKeyword() => Golden(
            "model M:\n" + Init +
            "    forward(x):\n" +
            "        while_begin(x):\n" +
            "            x = f(x)\n" +
            "        while_out(x)\n" +
            "        return x\n" + Bwd);
    }
}
