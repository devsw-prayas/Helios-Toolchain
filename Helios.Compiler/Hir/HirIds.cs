namespace Helios.Compiler.Hir
{
    // Typed handles into the arenas of one HirGraph. They are stable within a pass; Compact renumbers them.

    /// <summary>A node (one instruction) of a <see cref="HirGraph"/>.</summary>
    public readonly record struct NodeId(int Index)
    {
        public static readonly NodeId None = new(-1);
        public bool IsNone => Index < 0;
        public override string ToString() => IsNone ? "n?" : $"n{Index}";
    }

    /// <summary>A value: one result of a node.</summary>
    public readonly record struct ValueId(int Index)
    {
        public static readonly ValueId None = new(-1);
        public bool IsNone => Index < 0;
        public override string ToString() => IsNone ? "%?" : $"%{Index}";
    }

    /// <summary>An interned shape in a <see cref="HirShapePool"/>.</summary>
    public readonly record struct ShapeId(int Index)
    {
        public override string ToString() => $"s{Index}";
    }

    /// <summary>The region a node belongs to. Every node is in region 0 until nested control-flow regions exist.</summary>
    public readonly record struct RegionId(int Index)
    {
        public static readonly RegionId Root = new(0);
        public override string ToString() => $"r{Index}";
    }
}
