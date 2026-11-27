namespace Helios.Compiler.Registry
{
    /// <summary>Attribute value type. The byte value is the TLV <c>type</c> tag written to the ATTRS pool.</summary>
    public enum AttrType : byte
    {
        Int = 1,
        Float = 2,
        Ints = 3,
        Floats = 4,
        Bool = 5,
        String = 6,
        Dtype = 7,
    }

    /// <summary>How an op's output shapes are derived from its inputs and attributes.</summary>
    public enum ShapeRule : byte
    {
        Unspecified = 0,
        /// <summary>Output has the shape of input 0.</summary>
        SameAsInput,
        /// <summary>Numpy-style broadcast of all inputs.</summary>
        Broadcast,
        /// <summary>[..., m, k] x [..., k, n] -> [..., m, n].</summary>
        MatMul,
        /// <summary>Input 0 with two dims swapped (attrs dim0, dim1).</summary>
        Transpose,
        /// <summary>Shape taken from the <c>shape</c> attribute.</summary>
        Reshape,
        /// <summary>Convolution output size from stride, padding and dilation.</summary>
        Conv,
        /// <summary>[..., in] x weight[out, in] -> [..., out].</summary>
        Linear,
        /// <summary>q[..., s_q, d] with v[..., s_kv, d_v] -> [..., s_q, d_v].</summary>
        Attention,
        /// <summary>Output i has the shape and dtype of input i.</summary>
        MatchInputs,
        /// <summary>Output has the shape of input 1 (e.g. a gradient w.r.t. that input).</summary>
        SameAsInput1,
        /// <summary>Input 0 reduced over the <c>axes</c> attribute, honoring <c>keepdims</c>.</summary>
        Reduce,
        /// <summary>Pooling window over the spatial dims from kernel_size, stride and padding.</summary>
        Pool,
    }

    public sealed record AttrValue(AttrType Type, long[] Ints, double[] Floats, string? Str)
    {
        public static AttrValue Int(long v) => new(AttrType.Int, [v], [], null);
        public static AttrValue Float(double v) => new(AttrType.Float, [], [v], null);
        public static AttrValue OfInts(params long[] v) => new(AttrType.Ints, v, [], null);
        public static AttrValue OfFloats(params double[] v) => new(AttrType.Floats, [], v, null);
        public static AttrValue Bool(bool v) => new(AttrType.Bool, [v ? 1 : 0], [], null);
        public static AttrValue String(string v) => new(AttrType.String, [], [], v);
        public static AttrValue Dtype(byte v) => new(AttrType.Dtype, [v], [], null);
    }

    /// <param name="Key">Per-op attribute key written to the TLV record. Unique within an op.</param>
    /// <param name="Default">Value used when the attribute is absent. Null when <paramref name="Required"/>.</param>
    public sealed record AttrSpec(ushort Key, string Name, AttrType Type, bool Required, AttrValue? Default);

    /// <summary>
    /// Static signature of one opcode. Generated from <c>Schemas/*.json</c> into <c>OpSchemaRegistry.g.cs</c> by <c>tools/SchemaGen</c>.
    /// </summary>
    /// <param name="Inputs">Input names in operand order. Inputs past <paramref name="MinInputs"/> are optional.</param>
    /// <param name="MaxInputs"><see cref="Variadic"/> when the last input repeats.</param>
    /// <param name="Outputs">Output names in operand order. Outputs come first in the OPERANDS pool. Empty for markers.</param>
    /// <param name="MaxOutputs"><see cref="Variadic"/> when the last output repeats (split, chunk, unstack).</param>
    /// <param name="Review">True when the schema is a draft awaiting human review.</param>
    public sealed record OpSchema(
        string Name,
        OpCode Code,
        string[] Inputs,
        int MinInputs,
        int MaxInputs,
        string[] Outputs,
        int MinOutputs,
        int MaxOutputs,
        AttrSpec[] Attrs,
        ShapeRule Shape,
        bool Review)
    {
        public const int Variadic = ushort.MaxValue;
    }
}
