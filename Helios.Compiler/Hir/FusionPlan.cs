using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>The nodes one fused op covers, in graph order. The last one, the root, produces the fused op's result.</summary>
    public sealed record FusionRegion(OpSchema Op, NodeId[] Nodes)
    {
        public NodeId Root => Nodes[^1];
    }

    /// <summary>
    /// Which nodes of a graph are fused. The graph itself is unchanged, so dropping the plan gives the plain program.
    /// </summary>
    /// <remarks>
    /// A region's nodes run together at its root's position. That is always a valid order: only the root's result is
    /// used outside the region, and everything the region reads is defined before the node reading it.
    /// </remarks>
    public sealed class FusionPlan
    {
        private readonly int[] _regionOf;

        internal FusionPlan(int[] regionOf, List<FusionRegion> regions)
        {
            _regionOf = regionOf;
            Regions = regions;
        }

        public IReadOnlyList<FusionRegion> Regions { get; }

        /// <summary>The region <paramref name="n"/> belongs to, or null.</summary>
        public FusionRegion? RegionOf(NodeId n) => _regionOf[n.Index] < 0 ? null : Regions[_regionOf[n.Index]];
    }
}
