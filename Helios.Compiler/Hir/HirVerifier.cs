using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Checks the structural invariants of a <see cref="HirGraph"/>. A problem here is a compiler bug, not a user error,
    /// so problems come back as plain messages. Never throws on a malformed graph.
    /// </summary>
    /// <remarks>
    /// Checked: every operand is defined by a live node that comes earlier (defs dominate uses in straight-line code);
    /// each value's defining node owns it; every value has a known dtype and a pool shape; operand and result counts
    /// fit the op's schema; use lists match the operands exactly; regions are valid (only region 0 exists); const
    /// nodes have a value; outputs are live values; and, after <see cref="HirGraph.Compact"/>, no tombstones remain.
    /// </remarks>
    public static class HirVerifier
    {
        public static List<string> Verify(HirGraph g, bool compacted = false)
        {
            var errors = new List<string>();
            var expectedUses = new int[g.ValueCount];

            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                var op = g.Op(n);
                if (g.IsDead(n))
                {
                    if (compacted) errors.Add($"{n} ({op.Name}): tombstone after compaction");
                    continue;
                }
                if (g.Region(n).Index != 0) errors.Add($"{n} ({op.Name}): region {g.Region(n).Index} does not exist");

                var operands = g.Operands(n);
                if (operands.Length < op.MinInputs || operands.Length > op.MaxInputs)
                    errors.Add($"{n} ({op.Name}): {operands.Length} operands, schema takes {Range(op.MinInputs, op.MaxInputs)}");
                int results = g.ResultCount(n);
                if (results < op.MinOutputs || results > op.MaxOutputs)
                    errors.Add($"{n} ({op.Name}): {results} results, schema gives {Range(op.MinOutputs, op.MaxOutputs)}");

                for (int k = 0; k < operands.Length; k++)
                {
                    var v = operands[k];
                    if ((uint)v.Index >= (uint)g.ValueCount)
                    {
                        errors.Add($"{n} ({op.Name}): operand {k} is {v}, which does not exist");
                        continue;
                    }
                    expectedUses[v.Index]++;
                    var d = g.Def(v);
                    if (g.IsDead(d)) errors.Add($"{n} ({op.Name}): operand {k} is {v}, defined by tombstone {d}");
                    else if (d.Index >= i) errors.Add($"{n} ({op.Name}): operand {k} is {v}, defined later by {d}");
                }

                if (op.Name == "const")
                {
                    try { g.ConstValue(n); }
                    catch (ArgumentException) { errors.Add($"{n} (const): no value"); }
                }
            }

            for (int i = 0; i < g.ValueCount; i++)
            {
                var v = new ValueId(i);
                var d = g.Def(v);
                if ((uint)d.Index >= (uint)g.NodeCount)
                {
                    errors.Add($"{v}: defining node {d} does not exist");
                    continue;
                }
                int r = g.ResultIndex(v);
                if (r < 0 || r >= g.ResultCount(d) || g.Result(d, r) != v) errors.Add($"{v}: not result {r} of {d}");

                var t = g.TypeOf(v);
                if (!Enum.IsDefined(t.Dtype)) errors.Add($"{v}: unknown dtype {(byte)t.Dtype}");
                if ((uint)t.Shape.Index >= (uint)g.Shapes.Count) errors.Add($"{v}: shape {t.Shape} is not in the pool");

                int uses = 0;
                bool wrongTarget = false;
                foreach (var u in g.Uses(v))
                {
                    uses++;
                    if (g.IsDead(u.Node) || g.Operands(u.Node)[u.Operand] != v) wrongTarget = true;
                    if (uses > expectedUses[i]) break;
                }
                if (wrongTarget) errors.Add($"{v}: use list names an operand that is not {v}");
                else if (uses != expectedUses[i]) errors.Add($"{v}: use list has {uses} entries, operands use it {expectedUses[i]} times");
            }

            foreach (var o in g.Outputs)
            {
                if ((uint)o.Index >= (uint)g.ValueCount) errors.Add($"output {o} does not exist");
                else if (g.IsDead(g.Def(o))) errors.Add($"output {o} is defined by tombstone {g.Def(o)}");
            }
            return errors;
        }

        private static string Range(int min, int max) =>
            max == OpSchema.Variadic ? $"{min} or more" : min == max ? $"{min}" : $"{min} to {max}";
    }
}
