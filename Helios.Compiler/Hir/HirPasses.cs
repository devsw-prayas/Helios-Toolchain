using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Runs the graph optimizations in <see cref="OptPassRegistry"/> order. A pass touches a node only when the node's
    /// optimize level reaches the pass's minimum: the level of its <c>#pragma optimize</c> region, else the program's.
    /// </summary>
    public static class HirPasses
    {
        /// <summary>Optimizes <paramref name="g"/> and returns the compacted result; <paramref name="g"/> must not be used afterwards.</summary>
        public static HirGraph Optimize(HirGraph g, int programLevel)
        {
            g = Apply(g, "ConstantFolding", programLevel, ConstantFolding.Run);
            g = Apply(g, "DeadCodeElimination", programLevel, DeadCodeElimination.Run);
            return Apply(g, "CommonSubexpression", programLevel, CommonSubexpression.Run);
        }

        /// <summary>The optimize level that applies to <paramref name="n"/>.</summary>
        public static int LevelOf(HirGraph g, NodeId n, int programLevel) => g.OptLevel(n) is >= 0 and var level ? level : programLevel;

        private static HirGraph Apply(HirGraph g, string name, int programLevel, Func<HirGraph, int, int, int> pass) =>
            pass(g, programLevel, OptPassRegistry.Passes[name].MinLevel) > 0 ? g.Compact() : g;
    }
}
