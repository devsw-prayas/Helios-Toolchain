using static Helios.Compiler.Tests.Parser.ParseHelper;

namespace Helios.Compiler.Tests.Parser
{
    public class DeclarationParserTests
    {
        private const string Ops = "    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = default\n";

        private static ParseResult Clean(string src)
        {
            var r = Unit(src);
            Assert.Equal("", r.Messages);
            return r;
        }

        [Fact]
        public void MinimalModel()
        {
            Assert.Equal(
                "(unit\n" +
                "  (model M\n" +
                "    (init (params)\n" +
                "      (set self.w (call param)))\n" +
                "    (forward (params x)\n" +
                "      (return x))\n" +
                "    (backward default)))\n",
                Clean("model M:\n" + Ops).Printed);
        }

        [Fact]
        public void InitParamsWithAndWithoutTypes()
        {
            var r = Clean("model M:\n    init(heads: int, eps: float, n):\n        self.s = 1.0 / sqrt(n)\n    forward(x):\n        return x\n    backward() = default\n");
            Assert.Contains("(init (params heads:int eps:float n)", r.Printed);
            Assert.Contains("(set self.s (/ 1.0 (call sqrt n)))", r.Printed);
        }

        [Fact]
        public void TypeHints()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(x: tensor[float32, (batch, seq, 512)], m: tensor[int8, (4)], y):\n        return x\n    backward() = default\n");
            Assert.Contains("(forward (params (x (tensor float32 batch seq 512)) (m (tensor int8 4)) y)", r.Printed);
        }

        [Fact]
        public void NewDtypesInTypeHints()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(a: tensor[bool, (2)], b: tensor[float8_e4m3, (n)]):\n        return a\n    backward() = default\n");
            Assert.Contains("(a (tensor bool 2)) (b (tensor float8_e4m3 n))", r.Printed);
        }

        [Fact]
        public void BackwardBody()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward():\n        g = grad(x)\n        return g\n");
            Assert.Contains("    (backward\n      (assign g (call grad x))\n      (return g))", r.Printed);
        }

        [Fact]
        public void TupleReturn()
        {
            var r = Clean("model M:\n    init():\n        self.w = param()\n    forward(x):\n        q = x\n        return tuple(q, x)\n    backward() = default\n");
            Assert.Contains("(return (tuple q x))", r.Printed);
        }

        [Fact]
        public void IncludesAndRun()
        {
            var r = Clean("include \"layers/norm.hds\"\ninclude \"a.hds\"\nmodel M:\n" + Ops +
                          "run M(d_model=512, heads=8):\n    forward(tokens)\n    backward() = default\n");
            Assert.StartsWith("(unit\n  (include \"layers/norm.hds\")\n  (include \"a.hds\")\n", r.Printed);
            Assert.EndsWith("  (run M (kw d_model 512) (kw heads 8)\n    (forward tokens)\n    (backward default)))\n", r.Printed);
        }

        [Fact]
        public void RunWithoutBackward()
        {
            var r = Clean("model M:\n" + Ops + "run M():\n    forward(a, b)\n");
            Assert.EndsWith("  (run M\n    (forward a b)))\n", r.Printed);
        }

        [Fact]
        public void RunWithPlainBackward()
        {
            Assert.Contains("(backward))", Clean("model M:\n" + Ops + "run M():\n    forward(a)\n    backward()\n").Printed);
        }

        [Fact]
        public void DirectivesAreKeptOpaque()
        {
            var r = Clean("#compiler optimize(3)\nmodel M:\n    init():\n        self.w = param()\n    forward(x):\n        #pragma loop_depth(16)\n        return x\n    backward() = default\n");
            Assert.StartsWith("(unit\n  (directive \"#compiler optimize(3)\")\n", r.Printed);
            Assert.Contains("      (directive \"#pragma loop_depth(16)\")\n      (return x))", r.Printed);
            var d = r.Tree!.Directives[0];
            Assert.Equal(5, d.TokenCount);
        }

        [Fact]
        public void DirectiveWordsWorkAsNames()
        {
            var r = Clean("model M:\n    init():\n        self.norm = LayerNorm()\n    forward(value):\n        seed = self.norm.forward(value)\n        return seed\n    backward() = default\n");
            Assert.Contains("(set self.norm (call LayerNorm))", r.Printed);
            Assert.Contains("(assign seed (call (. (. self norm) forward) value))", r.Printed);
        }

        [Fact]
        public void BlankLinesAndCommentsBetweenOperations()
        {
            Clean("model M:\n\n    # weights\n    init():\n        self.w = param()\n\n\n    forward(x):\n        return x\n\n    backward() = default\n\n\n");
        }

        [Fact]
        public void SeveralModels()
        {
            var r = Clean("model A:\n" + Ops + "\nmodel B:\n" + Ops);
            Assert.Equal(2, r.Tree!.Models.Length);
        }

        [Fact]
        public void SpansCoverTheirSource()
        {
            var r = Clean("model M:\n" + Ops);
            var m = r.Tree!.Models[0];
            Assert.Equal(0, m.Span.Start);
            Assert.Equal("forward(x):\n        return x", r.Source.Text.Substring(m.Forward!.Span.Start, m.Forward.Span.Length));
            var ret = (Helios.Compiler.Syntax.Ast.ReturnStmt)m.Forward.Stmts[0];
            Assert.Equal("return x", r.Source.Text.Substring(ret.Span.Start, ret.Span.Length));
        }
    }
}
