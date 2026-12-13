using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Kir;
using Helios.Compiler.Registry;
using Helios.Compiler.Tests.Fir;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Tests.Kir
{
    /// <summary>Folding op attributes per instance: constants, init arguments, members and submodel members.</summary>
    public class AttrFolderTests : IDisposable
    {
        private readonly FirHelper _h = new();

        public void Dispose() => _h.Dispose();

        /// <summary>The folded calls of the run model's forward body, in source order, and the diagnostics.</summary>
        private sealed record Folded(OpAttrs?[] Calls, string Messages);

        /// <summary>A model M with the given init header and body, a forward body over x: [4, 8], and a run of it.</summary>
        private Folded Fold(string init, string body, string forward, string runArgs = "", string extra = "")
        {
            var src = "#compiler optimize(2)\n" + extra
                    + $"model M:\n    init({init}):\n{body}    forward(x: tensor[float32, (4, 8)]):\n{forward}    backward() = default\n"
                    + $"run M({runArgs}):\n    forward(x)\n";
            var r = _h.Resolve(src);
            Assert.Equal("", r.Messages);

            var run = r.Program.Run!;
            var bag = new DiagnosticBag();
            var env = new ScalarEnv(r.Program, r.Program.Models[run.Model], run.Args, bag);
            var calls = new List<FirOpCall>();
            foreach (var s in env.Model.Forward.Stmts)
                Collect(s switch { FirAssign a => a.Value, FirReturn ret => ret.Value, _ => null }, calls);

            var folded = calls.OrderBy(c => c.Span.Start).Select(c => AttrFolder.Fold(c, env)).ToArray();
            return new Folded(folded, Render(r.Project, bag));
        }

        private static void Collect(FirExpr? e, List<FirOpCall> into)
        {
            switch (e)
            {
                case FirOpCall c:
                    into.Add(c);
                    foreach (var i in c.Inputs) Collect(i, into);
                    break;
                case FirTuple t:
                    foreach (var i in t.Elements) Collect(i, into);
                    break;
                case FirIndex x:
                    Collect(x.Target, into);
                    break;
            }
        }

        private static string Render(Helios.Compiler.Project.ParsedProject p, DiagnosticBag bag) => string.Concat(bag.InOrder().Select(d =>
        {
            var (line, col) = p[d.Location.File].Text.GetLineCol(d.Location.Span.Start);
            return $"{d.Code} {line}:{col} {d.Message}\n";
        }));

        private static Folded Clean(Folded f)
        {
            Assert.Equal("", f.Messages);
            Assert.All(f.Calls, c => Assert.NotNull(c));
            return f;
        }

        private const string Z = "        self.z = 0\n";

        // ── Values ─────────────────────────────────────────────────

        [Fact]
        public void ConstantsAndDefaults()
        {
            var f = Clean(Fold("", Z, "        y = transpose(x, dim0=0)\n        return reduce_sum(y, axes=tuple(0, 1), keepdims=1)\n"));
            var t = f.Calls[0]!.Value;
            Assert.Equal(0, t.Int("dim0"));
            Assert.Equal(-1, t.Int("dim1")); // default
            var s = f.Calls[1]!.Value;
            Assert.Equal([0L, 1L], s.Ints("axes").ToArray());
            Assert.True(s.Bool("keepdims"));
        }

        [Fact]
        public void InitArgumentsAndMembers()
        {
            var f = Clean(Fold("ax: int, s: float", "        self.k = ax - 2\n        self.half = s / 4\n        self.ax = ax\n",
                               "        y = softmax(x, axis=self.k)\n        y = leaky_relu(y, negative_slope=self.half)\n        return leaky_relu(y, negative_slope=self.ax)\n",
                               runArgs: "ax=1, s=2"));
            Assert.Equal(-1, f.Calls[0]!.Value.Int("axis"));
            Assert.Equal(0.5, f.Calls[1]!.Value.Get("negative_slope").Floats[0]);
            Assert.Equal(AttrValue.Float(1.0).Floats, f.Calls[2]!.Value.Get("negative_slope").Floats); // int stored as float
        }

        [Fact]
        public void SubmodelMemberThroughPath()
        {
            const string sub = "model S:\n    init(n: int):\n        self.k = n * 2\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n";
            var f = Clean(Fold("n: int", "        self.sub = S(n=n - 1)\n", "        return softmax(x, axis=self.sub.k)\n", runArgs: "n=0", extra: sub));
            Assert.Equal(-2, f.Calls[0]!.Value.Int("axis"));
        }

        // ── Errors ─────────────────────────────────────────────────

        [Fact]
        public void FloatForIntAttributeIsReportedOnce()
        {
            var f = Fold("s: float", "        self.s = s\n", "        return softmax(x, axis=self.s)\n", runArgs: "s=1");
            Assert.Null(f.Calls[0]);
            Assert.Equal("H-0400-0004 6:32 attribute 'axis' needs an int, got 1.0\n", f.Messages);
        }

        [Fact]
        public void BoolAttributeNeedsZeroOrOne()
        {
            var f = Fold("k: int", "        self.k = k\n", "        return reduce_sum(x, keepdims=self.k)\n", runArgs: "k=2");
            Assert.Null(f.Calls[0]);
            Assert.Equal("H-0400-0004 6:39 attribute 'keepdims' is a bool and needs 0 or 1, got 2\n", f.Messages);
        }

        [Fact]
        public void FailedMemberIsReportedOnceAcrossUses()
        {
            var f = Fold("n: int", "        self.k = n / 2\n", "        y = softmax(x, axis=self.k)\n        return softmax(y, axis=self.k)\n", runArgs: "n=3");
            Assert.All(f.Calls, c => Assert.Null(c));
            Assert.Equal("H-0400-0006 4:18 3 / 2 is not a whole number\n", f.Messages);
        }

        [Fact]
        public void SubmodelArgumentOfWrongTypeIsReported()
        {
            const string sub = "model S:\n    init(n: int):\n        self.k = n\n    forward(x: tensor[float32, (4, 8)]):\n        return x\n    backward() = default\n";
            var f = Fold("s: float", "        self.sub = S(n=s)\n", "        return softmax(x, axis=self.sub.k)\n", runArgs: "s=1", extra: sub);
            Assert.Null(f.Calls[0]);
            Assert.Equal("H-0400-0004 10:24 init parameter 'n' is an int, got 1.0\n", f.Messages);
        }
    }
}
