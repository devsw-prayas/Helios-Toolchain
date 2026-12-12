using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Kir;
using Helios.Compiler.Tests.Fir;

namespace Helios.Compiler.Tests.Kir
{
    /// <summary>Model instances: concrete param and input types, and sharing of equal instances and environments.</summary>
    public class KirCacheTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        private sealed record Setup(FirHelper.Result R, KirCache Cache, DiagnosticBag Bag)
        {
            public FirModel M => R.Model("M");
            public int Member(string name) => M.MemberIndex(R.Program.Names.Intern(name));
            public string Messages => string.Concat(Bag.InOrder().Select(d => $"{d.Code} {d.Message}\n"));
        }

        private Setup Make(string init, string body, string forward, string run, string fwdBody = "        return x\n", string extra = "")
        {
            var src = "#compiler optimize(2)\n" + extra
                    + $"model M:\n    init({init}):\n{body}    forward({forward}):\n{fwdBody}    backward() = default\n" + run;
            var r = _h.Resolve(src);
            Assert.Equal("", r.Messages);
            var bag = new DiagnosticBag();
            return new Setup(r, new KirCache(r.Program, bag), bag);
        }

        private const string Typed =
            "        self.h = d * 2\n        self.w: tensor[float16, (d, self.h)] = param()\n";

        [Fact]
        public void EntryHasConcreteParamAndInputTypes()
        {
            var s = Make("d: int", Typed, "x: tensor[float32, (batch, d)]", "run M(d=4) where batch=3:\n    forward(x)\n",
                         fwdBody: "        return x @ self.w\n");
            var e = s.Cache.Entry()!;
            Assert.Equal("float16[4, 8]", e.Param(s.Member("w")).ToString());
            Assert.Null(e.Param(s.Member("h")));
            Assert.Equal("float32[3, 4]", e.Input(0).ToString());
            Assert.Equal(3, e.Dim(s.R.Program.Names.Intern("batch")));
            Assert.Equal("", s.Messages);
        }

        [Fact]
        public void EqualInstancesAreSharedAndDimsDoNotSplitTheEnvironment()
        {
            var s = Make("d: int", Typed, "x: tensor[float32, (batch, d)]", "run M(d=4) where batch=3:\n    forward(x)\n",
                         fwdBody: "        return x @ self.w\n");
            var batch = s.R.Program.Names.Intern("batch");
            var args = s.R.Program.Run!.Args;
            var a = s.Cache.Entry()!;
            var b = s.Cache.Instance(s.M.Id, args, [new KirDim(batch, 3)]);
            var c = s.Cache.Instance(s.M.Id, args, [new KirDim(batch, 5)]);
            Assert.Same(a, b);
            Assert.NotSame(a, c);
            Assert.Same(a.Scalars, c.Scalars);
            Assert.Equal("float32[5, 4]", c.Input(0).ToString());
            Assert.Equal(2, s.Cache.Count);
        }

        [Fact]
        public void BindingsTheSignatureDoesNotUseAreIgnored()
        {
            var s = Make("d: int", Typed, "x: tensor[float32, (batch, d)]", "run M(d=4) where batch=3:\n    forward(x)\n",
                         fwdBody: "        return x @ self.w\n");
            var names = s.R.Program.Names;
            var a = s.Cache.Entry()!;
            var b = s.Cache.Instance(s.M.Id, s.R.Program.Run!.Args, [new KirDim(names.Intern("seq"), 9), new KirDim(names.Intern("batch"), 3)]);
            Assert.Same(a, b);
        }

        [Fact]
        public void UnboundDimLeavesTheInputUntypedWithoutAReport()
        {
            var s = Make("d: int", Typed, "x: tensor[float32, (batch, d)]", "run M(d=4) where batch=3:\n    forward(x)\n",
                         fwdBody: "        return x @ self.w\n");
            var inst = s.Cache.Instance(s.M.Id, s.R.Program.Run!.Args, []);
            Assert.Null(inst.Input(0));
            Assert.NotNull(inst.Param(s.Member("w")));
            Assert.Equal("", s.Messages);
        }

        [Fact]
        public void SubmodelEnvironmentsWithEqualArgumentsAreShared()
        {
            const string sub = "model Sub:\n    init(n: int):\n        self.k = n\n    forward(y: tensor[float32, (4)]):\n        return y\n    backward() = default\n";
            var s = Make("d: int", "        self.a = Sub(n=d)\n        self.b = Sub(n=2)\n        self.c = Sub(n=3)\n",
                         "x: tensor[float32, (4)]", "run M(d=2):\n    forward(x)\n",
                         fwdBody: "        return self.c.forward(self.b.forward(self.a.forward(x)))\n", extra: sub);
            var env = s.Cache.Entry()!.Scalars;
            Assert.Same(env.Child(s.Member("a")), env.Child(s.Member("b")));
            Assert.NotSame(env.Child(s.Member("a")), env.Child(s.Member("c")));
        }

        [Fact]
        public void BadDimFromInitArgumentsIsReportedOnce()
        {
            var s = Make("d: int", "        self.h = d - 4\n        self.w: tensor[float32, (self.h)] = param()\n",
                         "x: tensor[float32, (batch, 4)]", "run M(d=4) where batch=3:\n    forward(x)\n",
                         fwdBody: "        return x * self.w\n");
            var e = s.Cache.Entry()!;
            s.Cache.Instance(s.M.Id, s.R.Program.Run!.Args, [new KirDim(s.R.Program.Names.Intern("batch"), 7)]);
            Assert.Null(e.Param(s.Member("w")));
            Assert.Equal("H-0400-0008 dimension 0 is not a positive integer\n", s.Messages);
        }

        [Fact]
        public void FloatInitParameterCannotBeADim()
        {
            var s = Make("d: float", "        self.w: tensor[float32, (d)] = param()\n",
                         "x: tensor[float32, (4)]", "run M(d=2):\n    forward(x)\n", fwdBody: "        return x * self.w\n");
            Assert.Null(s.Cache.Entry()!.Param(s.Member("w")));
            Assert.Equal("H-0400-0008 dimension 2.0 is not a positive integer\n", s.Messages);
        }
    }
}
