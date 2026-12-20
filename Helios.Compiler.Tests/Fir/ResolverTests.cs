using Helios.Compiler.Fir;

namespace Helios.Compiler.Tests.Fir
{
    /// <summary>Name resolution, classification, block rules and scalar folding.</summary>
    public class ResolverTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private const string Header = "#compiler optimize(2)\n";

        /// <summary>A model M with the given init header, init body and forward body, plus a run of it.</summary>
        /// <summary>An empty init body gets a placeholder member; <paramref name="extra"/> models go before the run.</summary>
        private static string M(string init, string body, string forward = "x: tensor[float32, (4, 8)]",
                                string fwdBody = "        return x\n", string run = "run M():\n    forward(x)\n", string extra = "") =>
            Header + $"model M:\n    init({init}):\n{(body.Length == 0 ? "        self.z = 0\n" : body)}    forward({forward}):\n{fwdBody}    backward() = default\n"
                   + extra + run;

        private FirHelper.Result Clean(string src)
        {
            var r = _h.Resolve(src);
            Assert.Equal("", r.Messages);
            return r;
        }

        private const string W = "        self.w: tensor[float32, (8, 8)] = param()\n";

        // ── The full example ───────────────────────────────────────

        internal const string Norm = """
            model LayerNorm:
                init(d_model: int):
                    self.gamma: tensor[float32, (d_model)] = param(init=ones)
                    self.beta: tensor[float32, (d_model)] = param(init=zeros)
                forward(x: tensor[float32, (batch, seq, d_model)]):
                    return layernorm(x, self.gamma, self.beta, eps=1e-5)
                backward() = default

            """;

        internal const string Transformer = """
            #compiler optimize(2)
            #compiler seed(42)

            include "layers/norm.hds"

            model Attention:
                init(heads: int, d_model: int):
                    self.d_head = d_model / heads
                    self.w_q: tensor[float32, (d_model, d_model)] = param(init=xavier_uniform)
                    self.w_k: tensor[float32, (d_model, d_model)] = param(init=xavier_uniform)
                    self.w_v: tensor[float32, (d_model, d_model)] = param(init=xavier_uniform)
                    self.w_o: tensor[float32, (d_model, d_model)] = param(init=xavier_uniform)
                    self.scale  = 1.0 / sqrt(self.d_head)
                    self.norm   = LayerNorm(d_model=d_model)

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    q       = matmul(x, self.w_q)
                    k       = matmul(x, self.w_k)
                    v       = matmul(x, self.w_v)
                    scores  = matmul(q, transpose(k))
                    scores  = mul(scores, self.scale)
                    scores  = softmax(scores)
                    out     = matmul(scores, v)
                    out     = matmul(out, self.w_o)
                    out     = self.norm.forward(out)
                    return out

                backward() = default

            model FFN:
                init(d_model: int, d_ff: int):
                    self.w1: tensor[float32, (d_model, d_ff)] = param(init=xavier_uniform)
                    self.w2: tensor[float32, (d_ff, d_model)] = param(init=xavier_uniform)
                    self.b1: tensor[float32, (d_ff)]          = param(init=zeros)
                    self.b2: tensor[float32, (d_model)]       = param(init=zeros)

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    #pragma optimize(3)
                    x = matmul(x, self.w1) + self.b1
                    x = gelu(x)
                    #pragma end
                    x = matmul(x, self.w2) + self.b2
                    return x

                backward() = optimize_default(3)

            model TransformerBlock:
                init(d_model: int, heads: int, d_ff: int):
                    self.attn   = Attention(heads=heads, d_model=d_model)
                    self.ffn    = FFN(d_model=d_model, d_ff=d_ff)
                    self.norm1  = LayerNorm(d_model=d_model)
                    self.norm2  = LayerNorm(d_model=d_model)

                forward(x: tensor[float32, (batch, seq, d_model)]):
                    residual    = x
                    x           = self.attn.forward(x)
                    x           = x + residual
                    x           = self.norm1.forward(x)
                    residual    = x
                    x           = self.ffn.forward(x)
                    x           = x + residual
                    x           = self.norm2.forward(x)
                    return x

                backward() = default

            run TransformerBlock(d_model=512, heads=8, d_ff=2048) where batch=4, seq=128:
                forward(tokens)
                backward() = default

            """;

        [Fact]
        public void FullExampleResolves()
        {
            var r = _h.Resolve(("transformer.hds", Transformer), ("layers/norm.hds", Norm));
            Assert.Equal("", r.Messages);
            Snapshot.Match(r.Printed);
        }

        [Fact]
        public void ShippedExampleResolves()
        {
            var dir = new DirectoryInfo(Path.GetDirectoryName(ThisFile())!);
            while (!File.Exists(Path.Combine(dir.FullName, "Helios.sln"))) dir = dir.Parent!;
            var r = _h.Resolve(("mlp.hds", File.ReadAllText(Path.Combine(dir.FullName, "examples", "mlp.hds"))));
            Assert.Equal("", r.Messages);
            Assert.Contains("(run MLP d_in=784 d_hidden=256 d_out=10 (where batch=32) (inputs images) backward=custom)", r.Printed);
        }

        private static string ThisFile([System.Runtime.CompilerServices.CallerFilePath] string path = "") => path;

        [Fact]
        public void ModelsAreInCompileOrder()
        {
            var r = _h.Resolve(("transformer.hds", Transformer), ("layers/norm.hds", Norm));
            Assert.Equal(["LayerNorm", "Attention", "FFN", "TransformerBlock"], r.Program.Models.Select(m => r.Program.Names[m.Name]));
            Assert.All(r.Program.Models, (m, i) => Assert.Equal(i, m.Id));
        }

        [Fact]
        public void ExpressionIdsAreDense()
        {
            var r = _h.Resolve(("transformer.hds", Transformer), ("layers/norm.hds", Norm));
            foreach (var m in r.Program.Models)
            {
                var seen = new HashSet<int>();
                foreach (var s in m.Forward.Stmts)
                    Walk(s switch { FirAssign a => a.Value, FirReturn ret => ret.Value, _ => throw new InvalidOperationException() });
                Assert.All(seen, id => Assert.InRange(id, 0, m.NodeCount - 1));

                void Walk(FirExpr e)
                {
                    Assert.True(seen.Add(e.Id), $"id {e.Id} used twice");
                    foreach (var c in e switch
                    {
                        FirOpCall op => op.Inputs,
                        FirSubmodelCall sc => sc.Args,
                        FirTuple t => t.Elements,
                        FirIndex x => [x.Target],
                        _ => [],
                    }) Walk(c);
                }
            }
        }

        // ── Scalars and folding ────────────────────────────────────

        [Fact]
        public void ConstantScalarsFold()
        {
            var r = Clean(M("", "        self.a = 6 / 3\n        self.b = self.a ** 3 + 0.5\n        self.c = 7 // -2\n        self.d = floor(2.7) * abs(-3)\n" + W,
                fwdBody: "        return x @ self.w\n"));
            Assert.Contains("(scalar a 2)", r.Printed);
            Assert.Contains("(scalar b 8.5)", r.Printed);
            Assert.Contains("(scalar c -4)", r.Printed);
            Assert.Contains("(scalar d 6)", r.Printed);
        }

        [Fact]
        public void ScalarsOverInitParamsStaySymbolic()
        {
            var r = Clean(M("d: int, h: int", "        self.k = d // h\n        self.s = 1.0 / sqrt(self.k)\n" + W,
                fwdBody: "        return x @ self.w\n", run: "run M(d=8, h=2):\n    forward(x)\n"));
            Assert.Contains("(scalar k (// d h))", r.Printed);
            Assert.Contains("(scalar s (/ 1.0 (sqrt self.k)))", r.Printed);
        }

        [Theory]
        [InlineData("self.a = 7 / 2", "H-0400-0006")]
        [InlineData("self.a = 1 / 0", "H-0400-0001")]
        [InlineData("self.a = 9223372036854775807 + 1", "H-0400-0002")]
        [InlineData("self.a = sqrt(-1)", "H-0400-0007")]
        [InlineData("self.a = log(0)", "H-0400-0007")]
        [InlineData("self.a = 2 @ 3", "H-0300-0055")]
        [InlineData("self.a = undefined_name", "H-0300-0001")]
        [InlineData("self.a = self.b", "H-0300-0001")]
        public void ScalarErrors(string line, string code)
        {
            var r = _h.Resolve(M("", $"        {line}\n" + W, fwdBody: "        return x @ self.w\n"));
            Assert.Equal(code, r.Codes);
        }

        [Fact]
        public void InexactDivisionSuggestsFloorDivision()
        {
            var r = _h.Resolve(M("", "        self.a = 512 / 3\n" + W, fwdBody: "        return x @ self.w\n"));
            Assert.Contains("512 / 3 is not exact; use // for floor division", r.Messages);
        }

        [Fact]
        public void MemberUsedBeforeDeclaration()
        {
            var r = _h.Resolve(M("", "        self.a = self.b + 1\n        self.b = 2\n" + W, fwdBody: "        return x @ self.w\n"));
            Assert.Contains("H-0300-0001 main.hds:4:23 'self.b' is used before it is declared", r.Messages);
        }

        // ── Params ─────────────────────────────────────────────────

        [Fact]
        public void ParamShapesFoldMemberDims()
        {
            var r = Clean(M("d: int", "        self.h = 4 * 2\n        self.w: tensor[float16, (d, self.h, 5)] = param(init=kaiming_normal)\n",
                fwdBody: "        return x * self.w\n", run: "run M(d=3):\n    forward(x)\n"));
            Assert.Contains("(param w float16 (d 8 5) init=kaiming_normal)", r.Printed);
        }

        [Fact]
        public void SymbolicMemberDimStaysAReference()
        {
            var r = Clean(M("d: int", "        self.h = d * 2\n        self.w: tensor[float32, (self.h)] = param()\n",
                fwdBody: "        return x * self.w\n", run: "run M(d=3):\n    forward(x)\n"));
            Assert.Contains("(param w float32 (self.h))", r.Printed);
        }

        [Theory]
        [InlineData("self.w = param()", "H-0300-0047")]
        [InlineData("self.w: tensor[float32, (8)] = param(init=glorot)", "H-0300-0050")]
        [InlineData("self.w: tensor[float32, (8)] = param(std=1)", "H-0300-0049")]
        [InlineData("self.w: tensor[float32, (8)] = param(1)", "H-0300-0049")]
        [InlineData("self.w: tensor[float32, (0)] = param()", "H-0400-0008")]
        [InlineData("self.w: tensor[float32, (8)] = param() * 2", "H-0300-0065")]
        public void ParamErrors(string line, string code)
        {
            var r = _h.Resolve(M("", $"        {line}\n", fwdBody: "        return x\n"));
            Assert.Equal(code, string.Join(" ", r.Codes.Split(' ').Where(c => c[0] == 'H')));
        }

        [Fact]
        public void MissingAnnotationHasAFixIt()
        {
            var r = _h.Resolve(M("", "        self.w = param()\n", fwdBody: "        return x * self.w\n"));
            var d = Assert.Single(r.Project.Diagnostics.InOrder());
            Assert.Equal("H-0300-0047", d.Code);
            Assert.Contains("self.w: tensor[float32, (d_in, d_out)] = param()", d.Note);
        }

        [Fact]
        public void NonPositiveOrFractionalMemberDim()
        {
            var r = _h.Resolve(M("", "        self.h = 2.5\n        self.w: tensor[float32, (self.h)] = param()\n", fwdBody: "        return x * self.w\n"));
            Assert.Equal("H-0400-0008", r.Codes);
        }

        [Theory]
        [InlineData("self.a: tensor[float32, (8)] = 2")]
        [InlineData("self.a: tensor[float32, (8)] = Sub()")]
        public void AnnotationOnNonParam(string line)
        {
            var sub = "model Sub:\n    init():\n        self.k = 1\n    forward(y: tensor[float32, (4, 8)]):\n        return y\n    backward() = default\n";
            var r = _h.Resolve(M("", $"        {line}\n", fwdBody: "        return x\n", extra: sub));
            Assert.Contains("H-0300-0048", r.Codes);
        }

        // ── Submodels ──────────────────────────────────────────────

        private const string Sub = "model Sub:\n    init(n: int, s: float):\n        self.k = n\n    forward(y: tensor[float32, (4, 8)]):\n        return y\n    backward() = default\n";

        [Fact]
        public void SubmodelArgsMatchByPositionAndName()
        {
            var r = Clean(M("", "        self.a = Sub(3, s=2)\n", fwdBody: "        return self.a.forward(x)\n", extra: Sub));
            Assert.Contains("(submodel a Sub 3 2.0)", r.Printed);
            var arg = Assert.IsType<FirConst>(((FirSubmodelMember)r.Model("M").Members[0]).Args[1]);
            Assert.False(arg.Value.IsInt); // an int into a float parameter is stored as a float
        }

        [Theory]
        [InlineData("Sub(3)", "missing init argument 's' for Sub")]
        [InlineData("Sub(3, 1.0, 2)", "Sub takes 2 init argument(s)")]
        [InlineData("Sub(n=1, s=1.0, q=2)", "Sub has no init parameter 'q'")]
        [InlineData("Sub(1, n=2, s=1.0)", "init parameter 'n' of Sub is given twice")]
        public void SubmodelArgErrors(string call, string message)
        {
            var r = _h.Resolve(M("", $"        self.a = {call}\n", fwdBody: "        return self.a.forward(x)\n", extra: Sub));
            Assert.Equal("H-0300-0057", r.Codes);
            Assert.Contains(message, r.Messages);
        }

        [Fact]
        public void FloatIntoIntInitParameter()
        {
            var r = _h.Resolve(M("", "        self.a = Sub(1.5, 2.0)\n", fwdBody: "        return self.a.forward(x)\n", extra: Sub));
            Assert.Equal("H-0400-0004", r.Codes);
        }

        [Fact]
        public void SubmodelCycleReportsThePath()
        {
            var src = Header +
                "model A:\n    init():\n        self.b = B()\n    forward(x: tensor[float32, (4, 8)]):\n        return self.b.forward(x)\n    backward() = default\n" +
                "model B:\n    init():\n        self.a = A()\n    forward(x: tensor[float32, (4, 8)]):\n        return self.a.forward(x)\n    backward() = default\n" +
                "run A():\n    forward(x)\n";
            var r = _h.Resolve(src);
            Assert.Equal("H-0300-0058 main.hds:10:14 submodel cycle: A -> B -> A\n", r.Messages);
        }

        [Fact]
        public void SelfContainingModel()
        {
            var r = _h.Resolve(Header + "model A:\n    init():\n        self.me = A()\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n");
            Assert.Contains("submodel cycle: A -> A", r.Messages);
        }

        [Fact]
        public void NestedSubmodelCallAndParam()
        {
            var inner = "model In:\n    init():\n        self.w: tensor[float32, (8)] = param()\n    forward(y: tensor[float32, (4, 8)]):\n        return y\n    backward() = default\n";
            var outer = "model Out:\n    init():\n        self.i = In()\n    forward(y: tensor[float32, (4, 8)]):\n        return y\n    backward() = default\n";
            var r = Clean(M("", "        self.o = Out()\n", fwdBody: "        return self.o.i.forward(x) * self.o.i.w\n", extra: inner + outer));
            Assert.Contains("(return (op mul (self.o.i.forward x) self.o.i.w))", r.Printed);
        }

        [Theory]
        [InlineData("self.a(x)", "H-0300-0003")]
        [InlineData("self.a.other(x)", "H-0300-0003")]
        [InlineData("self.k.forward(x)", "H-0300-0013")]
        [InlineData("self.a", "H-0300-0063")]
        [InlineData("self.a.forward(x, x)", "H-0300-0052")]
        [InlineData("self.a.forward()", "H-0300-0052")]
        [InlineData("self.nope.forward(x)", "H-0300-0001")]
        public void SubmodelCallErrors(string expr, string code)
        {
            var r = _h.Resolve(M("", "        self.a = Sub(1, 2.0)\n        self.k = 3\n", fwdBody: $"        return {expr}\n", extra: Sub));
            Assert.Equal(code, string.Join(" ", r.Codes.Split(" ").Where(c => c[0] == 'H')));
        }

        [Fact]
        public void SubmodelCallByInputName()
        {
            var r = Clean(M("", "        self.a = Sub(1, 2.0)\n", fwdBody: "        return self.a.forward(y=x)\n", extra: Sub));
            Assert.Contains("(return (self.a.forward x))", r.Printed);
        }

        // ── forward bodies ─────────────────────────────────────────

        [Fact]
        public void ReassignmentIsSsaRenaming()
        {
            var r = Clean(M("", W, fwdBody: "        x = x @ self.w\n        x = relu(x)\n        y = x + x\n        return y\n"));
            Assert.Contains("(= x#0 (op matmul x self.w))", r.Printed);
            Assert.Contains("(= x#1 (op relu x#0))", r.Printed);
            Assert.Contains("(= y#2 (op add x#1 x#1))", r.Printed);
            Assert.Contains("(return y#2)", r.Printed);
        }

        [Fact]
        public void OperatorsDesugarToOps()
        {
            var r = Clean(M("", W + "        self.s = 0.5\n", fwdBody: "        return -(x @ self.w) ** 2 / self.s - x * 2\n"));
            Assert.Contains("(return (op sub (op div (op neg (op pow (op matmul x self.w) 2)) 0.5) (op mul x 2)))", r.Printed);
        }

        [Fact]
        public void KeywordInputsAttributesAndLists()
        {
            var r = Clean(M("", "", fwdBody: "        y = transpose(x, dim0=0, dim1=1)\n        z = layernorm(input=y, eps=1e-3)\n        return reshape(z, shape=tuple(2, 16))\n"));
            Assert.Contains("(= y#0 (op transpose x dim0=0 dim1=1))", r.Printed);
            Assert.Contains("(= z#1 (op layernorm y#0 eps=0.001))", r.Printed);
            Assert.Contains("(return (op reshape z#1 shape=[2 16]))", r.Printed);
        }

        [Fact]
        public void ScalarFunctionOnATensorIsTheOp()
        {
            var r = Clean(M("", "", fwdBody: "        return sqrt(x) + sqrt(4)\n"));
            Assert.Contains("(return (op add (op sqrt x) 2.0))", r.Printed);
        }

        [Fact]
        public void TupleReturn()
        {
            var r = Clean(M("", W, fwdBody: "        return tuple(x, x @ self.w)\n"));
            Assert.Contains("(return (tuple x (op matmul x self.w)))", r.Printed);
        }

        [Theory]
        [InlineData("        return unknown_op(x)\n", "H-0300-0051")]
        [InlineData("        return add_relu(x, x)\n", "H-0300-0064")]
        [InlineData("        return add(x)\n", "H-0300-0052")]
        [InlineData("        return add(x, x, x)\n", "H-0300-0052")]
        [InlineData("        return softmax(x, dim=1)\n", "H-0300-0053")]
        [InlineData("        return softmax(x, axis=1, axis=2)\n", "H-0300-0054")]
        [InlineData("        return reshape(x)\n", "H-0300-0054")]
        [InlineData("        return transpose(x, dim0=1.5)\n", "H-0400-0004")]
        [InlineData("        return matmul(x, x, transpose_a=2)\n", "H-0400-0004")]
        [InlineData("        return cast(x, dtype=float16)\n", "H-0200-0010")]
        [InlineData("        return add(1, 2)\n", "H-0300-0055")]
        [InlineData("        y = 2\n        return x\n", "H-0300-0055")]
        [InlineData("        return 3\n", "H-0300-0055")]
        [InlineData("        return x // 2\n", "H-0300-0056")]
        [InlineData("        y = tuple(x, x)\n        return y\n", "H-0300-0060")]
        [InlineData("        return undefined\n", "H-0300-0001")]
        [InlineData("        return param()\n", "H-0300-0009")]
        [InlineData("        return Sub(1, 2.0)\n", "H-0300-0065")]
        [InlineData("        return grad(x, x)\n", "H-0300-0011")]
        [InlineData("        return hadx.grad(x, x)\n", "H-0300-0011")]
        [InlineData("        y = x\n", "H-0300-0061")]
        [InlineData("        return x\n        y = x\n", "H-0300-0062")]
        [InlineData("        return x.shape\n", "H-0300-0001")]
        [InlineData("        return self\n", "H-0300-0063")]
        [InlineData("        a, a = chunk(x, chunks=2)\n        return a\n", "H-0300-0074")]
        [InlineData("        return (2)[0]\n", "H-0300-0055")]
        [InlineData("        return x[99999999999999999999]\n", "H-0400-0002")]
        public void ForwardErrors(string body, string code)
        {
            var r = _h.Resolve(M("", "", fwdBody: body, extra: Sub));
            Assert.Equal(code, r.Codes);
        }

        [Fact]
        public void QualifiedFusionOp()
        {
            var r = Clean(M("", "", fwdBody: "        return hfx1.add_relu(x, x)\n"));
            Assert.Contains("(return (op hfx1.add_relu x x))", r.Printed);
        }

        [Fact]
        public void AmbiguousOpListsTheQualifiedNames()
        {
            var r = _h.Resolve(M("", "", fwdBody: "        return add_relu(x, x)\n"));
            Assert.Contains("hfx1.add_relu, hfx2.add_relu", r.Messages);
        }

        [Fact]
        public void DuplicateNames()
        {
            var r = _h.Resolve(Header + "model M:\n    init(a, a):\n        self.k = 1\n        self.k = 2\n    forward(x: tensor[float32, (4)], x: tensor[float32, (4)]):\n        return x\n    backward() = default\n"
                               + "run M(a=1):\n    forward(x, y)\n");
            Assert.Equal("H-0300-0005 H-0300-0005 H-0300-0005", r.Codes);
        }

        // ── init and backward blocks ───────────────────────────────

        [Theory]
        [InlineData("        self.a = relu(2)\n", "H-0300-0010")]
        [InlineData("        self.a = self.w + 1\n", "H-0300-0010")]
        [InlineData("        self.a = self.w\n", "H-0300-0056")]
        [InlineData("        self.a = sqrt(self.w)\n", "H-0300-0010")]
        [InlineData("        self.s = Sub(1, 2.0)\n        self.a = self.s.forward(1)\n", "H-0300-0010")]
        public void TensorWorkInInit(string line, string code)
        {
            var r = _h.Resolve(M("", W + line, fwdBody: "        return x @ self.w\n", extra: Sub));
            Assert.Contains(code, r.Codes);
        }

        [Fact]
        public void CustomBackwardAllowsOnlyAutodiffOps()
        {
            var ok = _h.Resolve(Header + "model M:\n    init():\n" + W + "    forward(x: tensor[float32, (4, 8)]):\n        return x @ self.w\n    backward():\n        g = grad(x, x)\n        return hadx.stop_grad(g)\n" + Run);
            Assert.Equal("H-0300-0075", ok.Codes);

            var bad = _h.Resolve(Header + "model M:\n    init():\n" + W + "    forward(x: tensor[float32, (4, 8)]):\n        return x @ self.w\n    backward():\n        g = relu(x)\n        h = hfx1.add_relu(g, g)\n        return g + g\n" + Run);
            Assert.Equal("H-0300-0075 H-0300-0012 H-0300-0012 H-0300-0012", bad.Codes);
        }

        [Fact]
        public void ForwardLocalsAreNotVisibleInBackward()
        {
            var r = _h.Resolve(Header + "model M:\n    init():\n" + W + "    forward(x: tensor[float32, (4, 8)]):\n        y = x @ self.w\n        return y\n    backward():\n        return grad(y, x)\n" + Run);
            Assert.Equal("H-0300-0075 H-0300-0001", r.Codes);
        }

        private const string Run = "run M():\n    forward(x)\n";

        // ── Warnings ───────────────────────────────────────────────

        [Fact]
        public void UnusedParamAndSubmodel()
        {
            var r = _h.Resolve(M("", W + "        self.s = Sub(1, 2.0)\n", fwdBody: "        return x\n", extra: Sub));
            Assert.Equal("W-0300-0001 W-0300-0002", r.Codes);
        }

        [Fact]
        public void RandomOpsWithoutSeedWarn()
        {
            var r = _h.Resolve(M("", "", fwdBody: "        return dropout(x)\n"));
            Assert.Equal("W-0300-0005", r.Codes);
            var seeded = _h.Resolve("#compiler optimize(1)\n#compiler seed(3)\n" + M("", "", fwdBody: "        return dropout(x)\n")[Header.Length..]);
            Assert.Equal("", seeded.Codes);
        }

        // ── run ────────────────────────────────────────────────────

        [Fact]
        public void RunArgumentsFold()
        {
            var r = Clean(M("d: int, s: float", W, fwdBody: "        return x @ self.w\n", run: "run M(d=2 * 4, s=1):\n    forward(x)\n    backward()\n"));
            Assert.Contains("(run M d=8 s=1.0 (inputs x) backward=custom)", r.Printed);
            Assert.False(r.Program.Run!.Args[1]!.Value.IsInt);
        }

        [Theory]
        [InlineData("run M(d=k):\n    forward(x)\n", "H-0300-0001")]
        [InlineData("run M(d=self.w):\n    forward(x)\n", "H-0300-0014")]
        [InlineData("run M(d=2.5):\n    forward(x)\n", "H-0400-0004")]
        [InlineData("run M():\n    forward(x)\n", "H-0300-0057")]
        [InlineData("run M(d=1):\n    forward(x, x)\n", "H-0300-0005")]
        [InlineData("run M(d=1):\n    forward(x + 1)\n", "H-0300-0066")]
        public void RunErrors(string run, string code)
        {
            var r = _h.Resolve(M("d: int", W, fwdBody: "        return x @ self.w\n", run: run));
            Assert.Equal(code, r.Codes);
        }

        [Fact]
        public void ForwardParameterNeedsATypeHint()
        {
            var r = _h.Resolve(M("", "", forward: "x"));
            Assert.Equal("H-0300-0067", r.Codes);
        }

        [Fact]
        public void NamedDimCannotSizeAParam()
        {
            var r = _h.Resolve(M("d: int", "        self.w: tensor[float32, (batch, d)] = param()\n",
                fwdBody: "        return x * self.w\n", run: "run M(d=8):\n    forward(x)\n"));
            Assert.Equal("H-0300-0068", r.Codes);
        }

        private const string Batched = "x: tensor[float32, (batch, d)]";

        [Fact]
        public void WhereBindsEntryDims()
        {
            var r = Clean(M("d: int", "", forward: Batched, run: "run M(d=8) where batch=4:\n    forward(x)\n"));
            Assert.Contains("(where batch=4)", r.Printed);
            Assert.Equal(4, r.Program.Run!.Where[0].Value);
        }

        [Theory]
        [InlineData("run M(d=8):\n    forward(x)\n", "H-0300-0069")]
        [InlineData("run M(d=8) where batch=2, batch=3:\n    forward(x)\n", "H-0300-0070")]
        [InlineData("run M(d=8) where batch=2, d=8:\n    forward(x)\n", "H-0300-0070")]
        [InlineData("run M(d=8) where batch=2, seq=3:\n    forward(x)\n", "H-0300-0071")]
        [InlineData("run M(d=8) where batch=?:\n    forward(x)\n", "H-0300-0072")]
        [InlineData("run M(d=8) where batch=0:\n    forward(x)\n", "H-0400-0008")]
        [InlineData("run M(d=8) where batch=2:\n    forward(x, y)\n", "H-0300-0073")]
        [InlineData("run M(d=8) where batch=2:\n    forward()\n", "H-0300-0073")]
        public void WhereAndInputErrors(string run, string code)
        {
            var r = _h.Resolve(M("d: int", "", forward: Batched, run: run));
            Assert.Equal(code, r.Codes);
        }
    }
}
