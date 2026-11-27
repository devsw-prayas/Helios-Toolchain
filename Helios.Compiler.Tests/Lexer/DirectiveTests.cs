using static Helios.Compiler.Tests.Lexer.LexHelper;

namespace Helios.Compiler.Tests.Lexer
{
    public class DirectiveTests
    {
        [Fact]
        public void CompilerDirectiveLexesTheRestOfTheLine()
        {
            var r = Lex("#compiler optimize(3)\n");
            Assert.Equal("Compiler Optimize LParen IntegerLiteral RParen NewLine EoF", r.Kinds);
            Assert.Equal("#compiler", r.Text(r.Tokens[0]));
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void PragmaDirective()
        {
            var r = Lex("#pragma loop_depth(16)\n");
            Assert.Equal("Pragma LoopDepth LParen IntegerLiteral RParen NewLine EoF", r.Kinds);
            Assert.Equal("#pragma", r.Text(r.Tokens[0]));
        }

        [Fact]
        public void PragmaInsideABlockFollowsTheOffsideRule()
        {
            var r = Lex("forward(x):\n    #pragma loop_depth(4)\n    y = x\n");
            Assert.Equal(
                "Forward LParen Name RParen Colon NewLine Indent Pragma LoopDepth LParen IntegerLiteral RParen NewLine Name Equals Name NewLine Dedent EoF",
                r.Kinds);
        }

        [Fact]
        public void DirectiveDoesNotEndAtATrailingComment()
        {
            Assert.Equal("Compiler Seed LParen Hash RParen NewLine EoF", Lex("#compiler seed(hash)  # pick one\n").Kinds);
        }

        [Theory]
        [InlineData("# compiler optimize(3)")]
        [InlineData("#  pragma end")]
        [InlineData("#compilers")]
        [InlineData("#pragma_x")]
        [InlineData("#Compiler")]
        [InlineData("#")]
        [InlineData("##pragma")]
        public void AnythingElseIsAComment(string line)
        {
            var r = Lex(line + "\nx\n");
            Assert.Equal("Name NewLine EoF", r.Kinds);
            Assert.Equal(0, r.Diagnostics.Count);
        }

        [Fact]
        public void DirectiveFollowedByPunctuation()
        {
            Assert.Equal("Pragma LParen Name RParen NewLine EoF", Lex("#pragma(x)").Kinds);
        }

        [Fact]
        public void DirectiveAtEndOfFileWithoutNewline()
        {
            var r = Lex("#pragma end");
            Assert.Equal("Pragma End NewLine EoF", r.Kinds);
        }
    }
}
