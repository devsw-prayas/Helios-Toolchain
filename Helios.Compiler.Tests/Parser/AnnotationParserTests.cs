using Helios.Compiler.Registry;
using Helios.Compiler.Syntax.Ast;
using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>Param annotations, <c>//</c>, <c>optimize_default</c>, <c>where</c> bindings and structured directives.</summary>
    public class AnnotationParserTests
    {
        private const string Fwd = "    forward(x):\n        return x\n    backward() = default\n";

        private static ParseResult Clean(string src)
        {
            var r = Unit(src);
            Assert.Equal("", r.Messages);
            return r;
        }

        // ── // ─────────────────────────────────────────────────────

        [Fact]
        public void FloorDivisionBindsLikeDivision()
        {
            var r = Expr("a // b * c + d / e");
            Assert.Equal("", r.Messages);
            Assert.Equal("(+ (* (// a b) c) (/ d e))", r.Printed);
        }

        [Fact]
        public void SlashSlashIsOneToken() =>
            Assert.Equal("Name SlashSlash Name NewLine EoF", Lexer.LexHelper.Lex("a//b").Kinds);

        [Fact]
        public void KeywordsCanNameKeywordArguments()
        {
            var r = Expr("f(init=zeros, default=1)");
            Assert.Equal("", r.Messages);
            Assert.Equal("(call f (kw init zeros) (kw default 1))", r.Printed);
        }

        // ── Param annotations ──────────────────────────────────────

        [Fact]
        public void AnnotatedParam()
        {
            var r = Clean("model M:\n    init(d: int):\n        self.h = d / 2\n        self.w: tensor[float32, (d, self.h)] = param(init=xavier_uniform)\n" + Fwd);
            Assert.Contains("(set self.w (tensor float32 d self.h) (call param (kw init xavier_uniform)))", r.Printed);
        }

        [Fact]
        public void AnnotationIsKeptOnTheStatement()
        {
            var r = Clean("model M:\n    init():\n        self.b: tensor[float16, (8)] = param()\n" + Fwd);
            var s = Assert.IsType<InitStmt>(r.Tree!.Models[0].Init!.Stmts[0]);
            Assert.NotNull(s.Annotation);
            Assert.Equal(TokenKind.KdFloat16, s.Annotation!.Dtype);
        }

        [Fact]
        public void BadAnnotationReportsOnce()
        {
            var r = Unit("model M:\n    init():\n        self.w: float32 = param()\n" + Fwd);
            Assert.Equal("H-0200-0013", r.Codes);
        }

        [Fact]
        public void SelfDimNeedsAName()
        {
            var r = Unit("model M:\n    init():\n        self.w: tensor[float32, (self.)] = param()\n" + Fwd);
            Assert.Equal("H-0200-0013", r.Codes);
        }

        // ── backward modes ─────────────────────────────────────────

        [Fact]
        public void OptimizeDefault()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = optimize_default(3)\n");
            Assert.Contains("(backward optimize_default 3)", r.Printed);
            Assert.Equal(BackwardMode.OptimizeDefault, r.Tree!.Models[0].Backward!.Mode);
        }

        [Fact]
        public void OptimizeDefaultNeedsALevel()
        {
            var r = Unit("model M:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = optimize_default(x)\n");
            Assert.Equal("H-0200-0006", r.Codes);
        }

        [Fact]
        public void UnknownBackwardModeIsAnError()
        {
            var r = Unit("model M:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = automatic\n");
            Assert.Equal("H-0200-0006", r.Codes);
        }

        // ── run ... where ──────────────────────────────────────────

        private const string Model = "model M:\n    init(d: int):\n        self.w = param()\n" + Fwd;

        [Fact]
        public void WhereBindings()
        {
            var r = Clean(Model + "run M(d=4) where batch=8, seq=?:\n    forward(tokens)\n");
            Assert.Contains("(run M (kw d 4) (where batch=8 seq=?)", r.Printed);
            var w = r.Tree!.Run!.Where;
            Assert.Equal(2, w.Length);
            Assert.False(w[0].IsSymbolic);
            Assert.True(w[1].IsSymbolic);
            Assert.Null(w[1].Value);
        }

        [Fact]
        public void WhereIsStillAPlainNameElsewhere()
        {
            var r = Clean("model M:\n    init():\n        self.where = 1\n    forward(where):\n        return where\n    backward() = default\n");
            Assert.Contains("(set self.where 1)", r.Printed);
        }

        [Fact]
        public void WhereNeedsASize()
        {
            var r = Unit(Model + "run M(d=4) where batch=x:\n    forward(tokens)\n");
            Assert.Equal("H-0200-0014", r.Codes);
        }

        [Fact]
        public void TypeHintInRunForwardIsReportedWithAFix()
        {
            var r = Unit(Model + "run M(d=4):\n    forward(tokens: tensor[float32, (4)], mask)\n");
            Assert.Equal("H-0200-0014", r.Codes);
            Assert.Contains("forward() signature", r.Messages);
            Assert.Contains("(forward tokens mask)", r.Printed);
        }

        [Fact]
        public void KeywordArgInRunForward()
        {
            var r = Unit(Model + "run M(d=4):\n    forward(x=tokens)\n");
            Assert.Equal("H-0200-0014", r.Codes);
        }

        // ── Directives ─────────────────────────────────────────────

        private static DirectiveStmt TopDirective(string line) => Clean(line + "\n" + Model).Tree!.Directives[0];

        [Fact]
        public void DirectiveWithArgs()
        {
            var d = TopDirective("#compiler seed(42, replicate)");
            Assert.Equal(TokenKind.KdCompiler, d.Kind);
            Assert.Equal(TokenKind.KdSeed, d.Word.Kind);
            Assert.True(d.HasArgs);
            Assert.Equal([TokenKind.KdIntegerLiteral, TokenKind.KdReplicate], d.Args.Select(a => a.Kind));
        }

        [Fact]
        public void BareDirective()
        {
            var d = TopDirective("#compiler verify");
            Assert.Equal(TokenKind.KdVerify, d.Word.Kind);
            Assert.False(d.HasArgs);
            Assert.Empty(d.Args);
        }

        [Fact]
        public void PairArgument()
        {
            var d = TopDirective("#pragma grow(cache, 1:0, 4:2)");
            Assert.Equal(TokenKind.KdGrow, d.Word.Kind);
            Assert.Equal(3, d.Args.Length);
            Assert.Null(d.Args[0].Second);
            Assert.NotNull(d.Args[1].Second);
        }

        [Fact]
        public void UnknownWordIsKeptForTheResolver()
        {
            var d = TopDirective("#compiler fastmath(on)");
            Assert.Equal(TokenKind.KdName, d.Word.Kind);
            Assert.Equal(TokenKind.KdOn, d.Args[0].Kind);
        }

        [Theory]
        [InlineData("#compiler optimize(2) extra", "H-0200-0016")]
        [InlineData("#compiler", "H-0200-0006")]
        [InlineData("#compiler optimize(+)", "H-0200-0006")]
        [InlineData("#pragma grow(x, 1:y)", "H-0200-0006")]
        public void MalformedDirective(string line, string code)
        {
            var r = Unit(line + "\n" + Model);
            Assert.Equal(code, r.Codes);
            Assert.Single(r.Tree!.Directives);
        }

        [Fact]
        public void PragmaRegionInsideForward()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(x):\n        #pragma optimize(3)\n        y = x\n        #pragma end\n        return y\n    backward() = default\n");
            var stmts = r.Tree!.Models[0].Forward!.Stmts;
            Assert.Equal(TokenKind.KdOptimize, Assert.IsType<DirectiveStmt>(stmts[0]).Word.Kind);
            Assert.Equal(TokenKind.KdEnd, Assert.IsType<DirectiveStmt>(stmts[2]).Word.Kind);
        }
    }
}
