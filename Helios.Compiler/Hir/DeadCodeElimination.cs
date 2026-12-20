namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Deletes nodes whose results nothing uses, and then whatever only they used. Nodes with an effect and program
    /// inputs stay (<see cref="HirEffects.IsRemovable"/>).
    /// </summary>
    public static class DeadCodeElimination
    {
        /// <summary>Returns the number of nodes deleted. Nodes must be in definition-before-use order.</summary>
        public static int Run(HirGraph g, int programLevel, int minLevel)
        {
            var isOutput = new bool[g.ValueCount];
            foreach (var o in g.Outputs) isOutput[o.Index] = true;

            int deleted = 0;
            for (int i = g.NodeCount - 1; i >= 0; i--)
            {
                var n = new NodeId(i);
                if (g.IsDead(n) || !HirEffects.IsRemovable(g.Op(n)) || HirPasses.LevelOf(g, n, programLevel) < minLevel) continue;
                bool used = false;
                for (int r = 0; r < g.ResultCount(n) && !used; r++)
                {
                    var v = g.Result(n, r);
                    used = isOutput[v.Index] || g.HasUses(v);
                }
                if (used) continue;
                g.Delete(n);
                deleted++;
            }
            return deleted;
        }
    }
}
