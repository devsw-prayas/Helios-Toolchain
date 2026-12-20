using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>What a pass may do with an op, judged from its schema.</summary>
    public static class HirEffects
    {
        /// <summary>
        /// True when the op can be dropped once nothing uses its results. Ops without results (asserts, debug ops,
        /// markers), stores and autodiff ops stay; so do inputs, because they are the program's signature.
        /// </summary>
        public static bool IsRemovable(OpSchema op) =>
            op.MaxOutputs > 0 && op.Name is not ("input" or "store") && !IsAutoDiff(op);

        /// <summary>
        /// True when two uses with equal operands and attributes always give equal results. Not so for random ops, which
        /// are the ones with a <c>seed</c>: each use draws its own numbers.
        /// </summary>
        public static bool IsMergeable(OpSchema op)
        {
            if (!IsRemovable(op) || op.Name is "param" or "load" or "clone") return false;
            foreach (var a in op.Attrs)
                if (a.Name == "seed") return false;
            return true;
        }

        /// <summary>True when swapping the two operands gives the same result.</summary>
        public static bool IsCommutative(OpSchema op) => op.Name is "add" or "mul" or "eq" or "ne" or "and" or "or" or "xor";

        private static bool IsAutoDiff(OpSchema op) => op.Name.StartsWith("hadx.", StringComparison.Ordinal);
    }
}
