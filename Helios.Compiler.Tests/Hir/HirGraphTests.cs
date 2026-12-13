using Helios.Compiler.Fir;
using Helios.Compiler.Hir;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Tests.Hir
{
    public class HirGraphTests
    {
        private static readonly HirNodeInfo Info = new("", -1, default);
        private static OpSchema S(string name) => OpSchemaRegistry.Schemas[name];

        private static (HirGraph G, ValueId X, HirType T) WithInput()
        {
            var g = new HirGraph();
            var t = g.Type(Dtype.Float32, [4, 8]);
            var x = g.Result(g.AddNode(S("input"), [], [t], HirAttrPool.None, Info));
            g.SetName(x, "x");
            return (g, x, t);
        }

        private static ValueId Relu(HirGraph g, ValueId a, HirType t) => g.Result(g.AddNode(S("relu"), [a], [t], HirAttrPool.None, Info));

        private static List<HirUse> UsesOf(HirGraph g, ValueId v)
        {
            var l = new List<HirUse>();
            foreach (var u in g.Uses(v)) l.Add(u);
            return l;
        }

        // ── Shapes and attributes ──────────────────────────────────

        [Fact]
        public void EqualShapesShareOneId()
        {
            var p = new HirShapePool();
            var a = p.Intern([2, 3]);
            Assert.Equal(a, p.Intern([2, 3]));
            Assert.NotEqual(a, p.Intern([3, 2]));
            Assert.NotEqual(a, p.Intern([2, 3, 1]));
            var scalar = p.Intern([]);
            Assert.Equal(0, p.Rank(scalar));
            Assert.Equal(scalar, p.Intern([]));
            Assert.Equal([2L, 3L], p.Dims(a).ToArray());
            Assert.Equal("[2, 3]", p.Format(a));
            Assert.Equal(0UL, p.SymbolicMask(a));
            Assert.Equal(4, p.Count);
        }

        [Fact]
        public void AttrBlockRoundTripsInHlxLayout()
        {
            var pool = new HirAttrPool();
            var op = S("layernorm");
            Assert.True(pool.TryAdd(new OpAttrs(op, [AttrValue.Int(-1), AttrValue.Float(1e-5)]), out uint off, out _));
            Assert.Equal(0u, off);
            var b = pool.Bytes;
            Assert.Equal(8 + 16 + 16, b.Length);
            Assert.Equal(2, b[0]); // record count
            Assert.Equal(1, b[8]); // key of axis
            Assert.Equal((byte)AttrType.Int, b[10]);
            Assert.Equal(1, b[11]);

            var recs = new List<string>();
            foreach (var a in pool.Read(off))
                recs.Add(a.Type == AttrType.Float ? $"{a.Key}={a.Float()}" : $"{a.Key}={a.Int()}");
            Assert.Equal(["1=-1", "2=1E-05"], recs);
        }

        [Fact]
        public void AttrBlockKeepsOnlyWrittenValuesAndStaysAligned()
        {
            var pool = new HirAttrPool();
            Assert.True(pool.TryAdd(OpAttrs.Defaults(S("layernorm")), out uint none, out _));
            Assert.Equal(HirAttrPool.None, none);
            Assert.True(pool.TryAdd(new OpAttrs(S("reshape"), [AttrValue.OfInts(2, -1, 4)]), out uint a, out _));
            Assert.True(pool.TryAdd(new OpAttrs(S("layernorm"), [null, AttrValue.Float(0.5)]), out uint b, out _));
            Assert.Equal(0u, a % 8);
            Assert.Equal(0u, b % 8);
            foreach (var r in pool.Read(a)) Assert.Equal([2L, -1, 4], [r.Int(0), r.Int(1), r.Int(2)]);
            int n = 0;
            foreach (var r in pool.Read(b)) { Assert.Equal(2, r.Key); n++; }
            Assert.Equal(1, n);
        }

        [Fact]
        public void TooLongListIsRefused()
        {
            var pool = new HirAttrPool();
            Assert.False(pool.TryAdd(new OpAttrs(S("reshape"), [AttrValue.OfInts(new long[256])]), out _, out int bad));
            Assert.Equal(0, bad);
            Assert.True(pool.Bytes.IsEmpty);
        }

        // ── Nodes, values and uses ─────────────────────────────────

        [Fact]
        public void MultiOutputNodeOwnsAContiguousResultRange()
        {
            var (g, x, _) = WithInput();
            var half = g.Type(Dtype.Float32, [4, 4]);
            var n = g.AddNode(S("chunk"), [x], [half, half], HirAttrPool.None, Info);
            Assert.Equal(2, g.ResultCount(n));
            var r1 = g.Result(n, 1);
            Assert.Equal(g.Result(n, 0).Index + 1, r1.Index);
            Assert.Equal(n, g.Def(r1));
            Assert.Equal(1, g.ResultIndex(r1));
            Assert.Equal("[4, 4]", g.Shapes.Format(g.TypeOf(r1).Shape));
            Assert.Throws<ArgumentOutOfRangeException>(() => g.Result(n, 2));
        }

        [Fact]
        public void UsesListEveryOperandSlot()
        {
            var (g, x, t) = WithInput();
            var add = g.AddNode(S("add"), [x, x], [t], HirAttrPool.None, Info);
            var r = Relu(g, x, t);
            var uses = UsesOf(g, x);
            Assert.Equal(3, uses.Count);
            Assert.Contains(new HirUse(add, 0), uses);
            Assert.Contains(new HirUse(add, 1), uses);
            Assert.Contains(new HirUse(g.Def(r), 0), uses);
            Assert.Equal("x", g.Name(x));
            Assert.Null(g.Name(r));
        }

        [Fact]
        public void ReplaceAllUsesMovesOperandsAndOutputs()
        {
            var (g, x, t) = WithInput();
            var a = Relu(g, x, t);
            var b = Relu(g, x, t);
            var sum = g.AddNode(S("add"), [a, a], [t], HirAttrPool.None, Info);
            g.AddOutput(a);
            g.ReplaceAllUses(a, b);
            Assert.False(g.HasUses(a));
            Assert.Equal([b, b], g.Operands(sum).ToArray());
            Assert.Equal(2, UsesOf(g, b).Count);
            Assert.Equal(b, g.Outputs[0]);
        }

        [Fact]
        public void ReplaceAllUsesRejectsADifferentType()
        {
            var (g, x, _) = WithInput();
            var c = g.AddConst(ScalarValue.OfFloat(2), g.Type(Dtype.Float32, []), Info);
            Relu(g, x, g.TypeOf(x));
            Assert.Throws<InvalidOperationException>(() => g.ReplaceAllUses(x, c));
        }

        [Fact]
        public void SetOperandRelinksTheUse()
        {
            var (g, x, t) = WithInput();
            var y = Relu(g, x, t);
            var n = g.AddNode(S("add"), [x, x], [t], HirAttrPool.None, Info);
            g.SetOperand(n, 1, y);
            Assert.Equal([new HirUse(n, 0)], UsesOf(g, x).Where(u => u.Node == n));
            Assert.Equal([new HirUse(n, 1)], UsesOf(g, y));
        }

        [Fact]
        public void DeleteLeavesATombstoneAndDropsItsUses()
        {
            var (g, x, t) = WithInput();
            var y = Relu(g, x, t);
            Assert.Throws<InvalidOperationException>(() => g.Delete(g.Def(x)));
            g.Delete(g.Def(y));
            Assert.True(g.IsDead(g.Def(y)));
            Assert.False(g.HasUses(x));
            Assert.Equal(2, g.NodeCount);
            Assert.Equal(1, g.LiveNodeCount);
        }

        [Fact]
        public void DeleteRefusesAGraphOutput()
        {
            var (g, x, t) = WithInput();
            var y = Relu(g, x, t);
            g.AddOutput(y);
            Assert.Throws<InvalidOperationException>(() => g.Delete(g.Def(y)));
        }

        [Fact]
        public void ConstKeepsItsValue()
        {
            var g = new HirGraph();
            var c = g.AddConst(ScalarValue.OfInt(3), g.Type(Dtype.Int32, []), Info);
            Assert.Equal("const", g.Op(g.Def(c)).Name);
            Assert.Equal(3, g.ConstValue(g.Def(c)).Int);
        }

        // ── Compaction ─────────────────────────────────────────────

        [Fact]
        public void CompactDropsTombstonesAndRenumbers()
        {
            var (g, x, t) = WithInput();
            var dead = Relu(g, x, t);
            var live = Relu(g, x, t);
            g.AddOutput(live);
            g.Delete(g.Def(dead));
            var file = new SourceLocation(new SourceFileId(2), new TextSpan(5, 3));
            var c = g.AddConst(ScalarValue.OfFloat(1.5), g.Type(Dtype.Float32, []), new HirNodeInfo("blocks.0", 3, file));

            var h = g.Compact();
            Assert.Equal(3, h.NodeCount);
            Assert.Equal(3, h.LiveNodeCount);
            Assert.Equal("relu", h.Op(h.Def(h.Outputs[0])).Name);
            Assert.Equal("x", h.Name(h.Operands(h.Def(h.Outputs[0]))[0]));
            var cn = new NodeId(2);
            Assert.Equal(1.5, h.ConstValue(cn).Float);
            Assert.Equal("blocks.0", h.Scope(cn));
            Assert.Equal(3, h.OptLevel(cn));
            Assert.Equal(file, h.Span(cn));
            Assert.Single(UsesOf(h, h.Operands(h.Def(h.Outputs[0]))[0]));
        }

        [Fact]
        public void CompactMovesDefinitionsBeforeUses()
        {
            var (g, x, t) = WithInput();
            var a = Relu(g, x, t);
            var user = g.AddNode(S("add"), [a, a], [t], HirAttrPool.None, Info);
            g.AddOutput(g.Result(user));
            // A rewrite appends a replacement after its user.
            var b = Relu(g, x, t);
            g.ReplaceAllUses(a, b);
            g.Delete(g.Def(a));

            var h = g.Compact();
            Assert.Equal(["input", "relu", "add"], Enumerable.Range(0, h.NodeCount).Select(i => h.Op(new NodeId(i)).Name));
            for (int i = 0; i < h.NodeCount; i++)
                foreach (var v in h.Operands(new NodeId(i))) Assert.True(h.Def(v).Index < i);
        }
    }
}
