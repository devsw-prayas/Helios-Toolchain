namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Merges nodes that compute the same thing: same op, operands, attributes, result types and optimize level, and for
    /// a const the same value. The earlier node stays. Operand order is ignored for commutative ops.
    /// </summary>
    /// <remarks>
    /// Attributes are compared as written, so a default spelled out does not match one left out. Params, inputs, random
    /// ops and ops with an effect are never merged (<see cref="HirEffects.IsMergeable"/>).
    /// </remarks>
    public static class CommonSubexpression
    {
        /// <summary>Returns the number of nodes merged away. Nodes must be in definition-before-use order.</summary>
        public static int Run(HirGraph g, int programLevel, int minLevel)
        {
            // nodes with one hash form a chain through next
            var head = new Dictionary<int, int>(g.NodeCount);
            var next = new int[g.NodeCount];
            int merged = 0;
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                if (g.IsDead(n) || !HirEffects.IsMergeable(g.Op(n))) continue;
                int level = HirPasses.LevelOf(g, n, programLevel);
                if (level < minLevel) continue;

                int hash = Hash(g, n, level);
                int first = head.GetValueOrDefault(hash, -1);
                int same = first;
                while (same >= 0 && !Same(g, new NodeId(same), n, programLevel)) same = next[same];
                if (same < 0)
                {
                    next[i] = first;
                    head[hash] = i;
                    continue;
                }

                for (int r = 0; r < g.ResultCount(n); r++) g.ReplaceAllUses(g.Result(n, r), g.Result(new NodeId(same), r));
                g.Delete(n);
                merged++;
            }
            return merged;
        }

        private static int Hash(HirGraph g, NodeId n, int level)
        {
            var op = g.Op(n);
            var h = new HashCode();
            h.Add(op.Code);
            h.Add(level);
            var operands = g.Operands(n);
            if (HirEffects.IsCommutative(op) && operands.Length == 2)
            {
                h.Add(Math.Min(operands[0].Index, operands[1].Index));
                h.Add(Math.Max(operands[0].Index, operands[1].Index));
            }
            else foreach (var v in operands) h.Add(v.Index);
            h.AddBytes(g.Attrs.Block(g.AttrOffset(n)));
            for (int r = 0; r < g.ResultCount(n); r++) h.Add(g.TypeOf(g.Result(n, r)));
            if (op.Name == "const")
            {
                var c = g.ConstValue(n);
                h.Add(c.Int);
                h.Add(BitConverter.DoubleToInt64Bits(c.Float));
            }
            return h.ToHashCode();
        }

        private static bool Same(HirGraph g, NodeId a, NodeId b, int programLevel)
        {
            var op = g.Op(a);
            if (op.Code != g.Op(b).Code || HirPasses.LevelOf(g, a, programLevel) != HirPasses.LevelOf(g, b, programLevel)) return false;

            var x = g.Operands(a);
            var y = g.Operands(b);
            if (!x.SequenceEqual(y) &&
                !(HirEffects.IsCommutative(op) && x.Length == 2 && y.Length == 2 && x[0] == y[1] && x[1] == y[0])) return false;

            if (!g.Attrs.Block(g.AttrOffset(a)).SequenceEqual(g.Attrs.Block(g.AttrOffset(b)))) return false;
            if (g.ResultCount(a) != g.ResultCount(b)) return false;
            for (int r = 0; r < g.ResultCount(a); r++)
                if (g.TypeOf(g.Result(a, r)) != g.TypeOf(g.Result(b, r))) return false;

            if (op.Name != "const") return true;
            // by bits: 0.0 and -0.0 compare equal but are different constants
            ScalarConst(g, a, out bool ai, out long av);
            ScalarConst(g, b, out bool bi, out long bv);
            return ai == bi && av == bv;
        }

        private static void ScalarConst(HirGraph g, NodeId n, out bool isInt, out long bits)
        {
            var c = g.ConstValue(n);
            isInt = c.IsInt;
            bits = c.IsInt ? c.Int : BitConverter.DoubleToInt64Bits(c.Float);
        }
    }
}
