using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Kir;
using Helios.Compiler.Tests.Fir;

namespace Helios.Compiler.Tests.Kir
{
    /// <summary>Typing forward() bodies: op inference, scalar operands, submodel calls and error reporting.</summary>
    public class TypeCheckerTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private sealed record Checked(FirHelper.Result R, KirInstance? Entry, DiagnosticBag Bag)
        {
            public string Result => Entry!.Result.IsDefault ? "<untyped>" : string.Join(", ", Entry.Result);

            public string Messages => string.Concat(Bag.InOrder().Select(d =>
            {
                var f = R.Project[d.Location.File];
                var (line, col) = f.Text.GetLineCol(d.Location.Span.Start);
                return $"{d.Code} {line}:{col} {d.Message}\n";
            }));

            public string Codes => string.Join(" ", Bag.InOrder().Select(d => d.Code));
        }

        /// <summary>A model M (plus <paramref name="extra"/> models) resolved cleanly, then type-checked.</summary>
        private Checked Check(string init, string body, string forward, string fwdBody, string run, string extra = "")
        {
            var src = "#compiler optimize(2)\n" + extra
                    + $"model M:\n    init({init}):\n{(body.Length == 0 ? "        self.z = 0\n" : body)}    forward({forward}):\n{fwdBody}    backward() = default\n" + run;
            var r = _h.Resolve(src);
            Assert.Equal("", r.Messages);
            var bag = new DiagnosticBag();
            return new Checked(r, TypeChecker.CheckProgram(r.Program, bag), bag);
        }

        private Checked Simple(string fwdBody, string x = "tensor[float32, (4, 8)]", string body = "") =>
            Check("", body, $"x: {x}", fwdBody, "run M():\n    forward(x)\n");

        private const string Mlp =
            "        self.w1: tensor[float32, (d_in, h)] = param()\n" +
            "        self.b1: tensor[float32, (h)] = param()\n" +
            "        self.w2: tensor[float32, (h, d_out)] = param()\n";

        [Fact]
        public void MlpForwardIsTyped()
        {
            var c = Check("d_in: int, h: int, d_out: int", Mlp, "x: tensor[float32, (batch, d_in)]",
                "        y = relu(x @ self.w1 + self.b1)\n        return y @ self.w2\n",
                "run M(d_in=8, h=16, d_out=10) where batch=4:\n    forward(x)\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 10]", c.Result);
            var y = c.Entry!.Model.Forward.Stmts.OfType<FirAssign>().Single();
            Assert.Equal("float32[4, 16]", c.Entry.Types(y.Value.Id).Single().ToString());
        }

        [Fact]
        public void ShapeMismatchNamesTheOperand()
        {
            var c = Simple("        return x @ self.w\n", body: "        self.w: tensor[float32, (7, 3)] = param()\n");
            Assert.Equal("<untyped>", c.Result);
            Assert.Single(c.Bag.InOrder());
            Assert.Contains("'self.w' is float32[7, 3]", c.Messages);
        }

        [Fact]
        public void DtypeMismatchIsAnError()
        {
            var c = Simple("        return x + self.w\n", body: "        self.w: tensor[float16, (4, 8)] = param()\n");
            Assert.Equal("<untyped>", c.Result);
            Assert.Single(c.Bag.InOrder());
            Assert.StartsWith("H-0600-", c.Codes);
        }

        [Fact]
        public void FailuresDoNotCascade()
        {
            var c = Simple("        a = x @ self.w\n        b = relu(a)\n        return b + x\n", body: "        self.w: tensor[float32, (7, 3)] = param()\n");
            Assert.Single(c.Bag.InOrder());
        }

        [Fact]
        public void ScalarOperandBecomesARankZeroConstant()
        {
            var c = Simple("        return x * 2\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 8]", c.Result);
            var mul = (FirOpCall)((FirReturn)c.Entry!.Model.Forward.Stmts[0]).Value;
            Assert.Equal("float32[]", c.Entry.Types(mul.Inputs[1].Id).Single().ToString());
        }

        [Theory]
        [InlineData("tensor[int32, (4, 8)]", "x * 2.5", "the float 2.5 cannot become a int32 tensor")]
        [InlineData("tensor[int8, (4, 8)]", "x + 300", "300 is out of range for int8 (-128 to 127)")]
        [InlineData("tensor[float16, (4, 8)]", "x * 1e6", "1000000.0 overflows float16")]
        public void ScalarThatDoesNotFitIsAnError(string type, string expr, string message)
        {
            var c = Simple($"        return {expr}\n", x: type);
            Assert.Equal("H-0600-0022", c.Codes);
            Assert.Contains(message, c.Messages);
        }

        [Fact]
        public void ScalarFromInitArgumentIsCheckedPerInstance()
        {
            var c = Check("k: int", "        self.k = k\n", "x: tensor[int8, (4)]", "        return x + self.k\n", "run M(k=200):\n    forward(x)\n");
            Assert.Equal("H-0600-0022", c.Codes);
        }

        private const string Sub =
            "model Sub:\n    init(d: int):\n        self.w: tensor[float32, (d, d)] = param()\n" +
            "    forward(y: tensor[float32, (n, d)]):\n        return y @ self.w\n    backward() = default\n";

        [Fact]
        public void SubmodelCallBindsDimsFromArgumentShapes()
        {
            var c = Check("", "        self.s = Sub(d=8)\n", "x: tensor[float32, (batch, 8)]", "        return self.s.forward(x)\n",
                          "run M() where batch=5:\n    forward(x)\n", extra: Sub);
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[5, 8]", c.Result);
        }

        [Fact]
        public void SubmodelArgumentMismatchIsReportedAtTheArgument()
        {
            var c = Check("", "        self.s = Sub(d=8)\n", "x: tensor[float32, (4, 7)]", "        return self.s.forward(x)\n",
                          "run M():\n    forward(x)\n", extra: Sub);
            Assert.Equal("H-0600-0011 12:31 Sub.forward() takes y as float32[n=4, 8], got 'x' float32[4, 7]: dim 1 is 7, not 8\n", c.Messages);
        }

        [Fact]
        public void NamedDimMustAgreeAcrossArguments()
        {
            const string pair = "model P:\n    init():\n        self.k = 1\n" +
                "    forward(a: tensor[float32, (n)], b: tensor[float32, (n)]):\n        return a + b\n    backward() = default\n";
            var c = Check("", "        self.p = P()\n", "x: tensor[float32, (4)], z: tensor[float32, (3)]", "        return self.p.forward(x, z)\n",
                          "run M():\n    forward(x, z)\n", extra: pair);
            Assert.Equal("H-0600-0011", c.Codes);
            Assert.Contains("dim 0 is 3, but 'n' is already 4", c.Messages);
        }

        [Fact]
        public void SharedSubmodelInstanceIsCheckedOnce()
        {
            const string bad = "model B:\n    init():\n        self.w: tensor[float32, (3, 3)] = param()\n" +
                "    forward(y: tensor[float32, (4, 8)]):\n        return y @ self.w\n    backward() = default\n";
            var c = Check("", "        self.a = B()\n        self.b = B()\n", "x: tensor[float32, (4, 8)]",
                          "        return self.a.forward(x) + self.b.forward(x)\n", "run M():\n    forward(x)\n", extra: bad);
            Assert.Single(c.Bag.InOrder());
        }

        [Fact]
        public void DifferentArgumentShapesMakeDifferentInstances()
        {
            var bag = new DiagnosticBag();
            var r = _h.Resolve("#compiler optimize(2)\n" + Sub +
                "model M:\n    init():\n        self.s = Sub(d=8)\n    forward(x: tensor[float32, (4, 8)], z: tensor[float32, (2, 8)]):\n" +
                "        return tuple(self.s.forward(x), self.s.forward(z))\n    backward() = default\n" +
                "run M():\n    forward(x, z)\n");
            Assert.Equal("", r.Messages);
            var cache = new KirCache(r.Program, bag);
            var entry = cache.Entry()!;
            TypeChecker.Check(cache, r.Program, entry);
            Assert.Equal("float32[4, 8], float32[2, 8]", string.Join(", ", entry.Result));
            Assert.Equal(3, cache.Count);
        }

        [Fact]
        public void MultiOutputOpCanBeReturned()
        {
            var c = Simple("        return chunk(x, chunks=2, axis=1)\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 4], float32[4, 4]", c.Result);
        }

        [Fact]
        public void MultiOutputOpCannotBeAnOperand()
        {
            var c = Simple("        c = chunk(x, chunks=2, axis=1)\n        return relu(c)\n");
            Assert.Equal("H-0600-0023", c.Codes);
            Assert.Contains("'c' has 2 outputs (float32[4, 4], float32[4, 4])", c.Messages);
        }

        [Fact]
        public void TupleAssignmentSplitsTheOutputs()
        {
            var c = Simple("        a, b = chunk(x, chunks=2, axis=1)\n        return a + b\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 4]", c.Result);
        }

        [Fact]
        public void TupleAssignmentReadsTheOldNames()
        {
            var c = Simple("        x, y = chunk(x, chunks=2, axis=1)\n        return x @ transpose(y)\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 4]", c.Result);
        }

        [Theory]
        [InlineData("        a, b, c = chunk(x, chunks=2, axis=1)\n        return a\n", "3 names are assigned, but the value has 2 outputs (float32[4, 4], float32[4, 4])")]
        [InlineData("        a, b = relu(x)\n        return a\n", "2 names are assigned, but the value has 1 output (float32[4, 8])")]
        [InlineData("        a, b = x\n        return a\n", "2 names are assigned, but 'x' has 1 output (float32[4, 8])")]
        public void TupleAssignmentCountMustMatch(string body, string message)
        {
            var c = Simple(body);
            Assert.Equal("H-0600-0025", c.Codes);
            Assert.Contains(message, c.Messages);
            Assert.Equal("<untyped>", c.Result);
        }

        [Fact]
        public void IndexPicksOneOutput()
        {
            var c = Simple("        c = chunk(x, chunks=4, axis=1)\n        return relu(c[3]) + chunk(x, chunks=4, axis=1)[0]\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 2]", c.Result);
        }

        [Fact]
        public void IndexZeroOfOneTensorIsThatTensor()
        {
            var c = Simple("        return x[0]\n");
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 8]", c.Result);
        }

        [Fact]
        public void IndexOutOfRangeIsReported()
        {
            var c = Simple("        c = chunk(x, chunks=2, axis=1)\n        return c[2]\n");
            Assert.Equal("H-0600-0026", c.Codes);
            Assert.Contains("output 2 does not exist: 'c' has 2 outputs (float32[4, 4], float32[4, 4])", c.Messages);
        }

        [Fact]
        public void SubmodelTupleResultCanBeSplit()
        {
            const string pair = "model P:\n    init():\n        self.k = 1\n" +
                "    forward(y: tensor[float32, (4, 8)]):\n        return tuple(relu(y), -y)\n    backward() = default\n";
            var c = Check("", "        self.p = P()\n", "x: tensor[float32, (4, 8)]",
                          "        a, s = self.p.forward(x)\n        return a + self.p.forward(x)[0]\n", "run M():\n    forward(x)\n", extra: pair);
            Assert.Equal("", c.Messages);
            Assert.Equal("float32[4, 8]", c.Result);
        }

        [Fact]
        public void FullTransformerExampleIsTyped()
        {
            var r = _h.Resolve(("transformer.hds", ResolverTests.Transformer), ("layers/norm.hds", ResolverTests.Norm));
            Assert.Equal("", r.Messages);
            var bag = new DiagnosticBag();
            var entry = TypeChecker.CheckProgram(r.Program, bag)!;
            Assert.Equal("", string.Concat(bag.InOrder().Select(d => $"{d.Code} {d.Message}\n")));
            Assert.Equal("float32[4, 128, 512]", string.Join(", ", entry.Result));
        }
    }
}
