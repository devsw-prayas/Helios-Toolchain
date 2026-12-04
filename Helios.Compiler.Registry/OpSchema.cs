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

        /// <summary>The op has no outputs (markers, assertions, region delimiters).</summary>
        None,
        /// <summary>Shape and dtype come from the source declaration (entry inputs, params, consts), not from operands.</summary>
        Declared,

        /// <summary>Dims <c>start_dim..end_dim</c> (inclusive) merged into one dim holding their product.</summary>
        Flatten,
        /// <summary>Size-1 dims at <c>axes</c> removed; empty <c>axes</c> removes every size-1 dim. A listed dim must be 1.</summary>
        Squeeze,
        /// <summary>A size-1 dim inserted at <c>axis</c>, which ranges over [-rank-1, rank].</summary>
        Unsqueeze,
        /// <summary>Dims reordered by <c>perm</c>, which must be a permutation of 0..rank-1.</summary>
        Permute,
        /// <summary>Inputs agree on every dim except <c>axis</c>; the output's <c>axis</c> dim is their sum.</summary>
        Concat,
        /// <summary>Inputs share one shape; a new dim of size input-count is inserted at <c>axis</c>.</summary>
        Stack,
        /// <summary>One output per entry in <c>sizes</c>, each taking that many elements of <c>axis</c>. The sizes sum to the dim.</summary>
        Split,
        /// <summary><c>chunks</c> equal outputs along <c>axis</c>. The dim must divide evenly by <c>chunks</c>.</summary>
        Chunk,
        /// <summary>One output per element of <c>axis</c>, each with that dim removed.</summary>
        Unstack,
        /// <summary>Each dim grows by its <c>[before, after]</c> pair in <c>pads</c> (2*rank entries, dim 0 first).</summary>
        Pad,
        /// <summary>Strided slice over <c>axes</c> with <c>starts</c>, <c>ends</c>, <c>steps</c>; negative indices count from the end and bounds clamp.</summary>
        Slice,
        /// <summary>The <c>axis</c> dim becomes <c>length</c>; <c>start + length</c> must not exceed it.</summary>
        Narrow,
        /// <summary>Shape and <c>reps</c>/<c>repeats</c> are left-padded with 1s to equal rank, then multiplied dim by dim.</summary>
        Tile,
        /// <summary>Rank-1 output of length rank(input 0).</summary>
        ShapeVector,
        /// <summary>Rank-0 output.</summary>
        Scalar,
        /// <summary>Input 0 with the single <c>axis</c> removed, or kept as size 1 when <c>keepdims</c>.</summary>
        ReduceAxis,
        /// <summary>Two rank-1 inputs of equal length give a rank-0 output.</summary>
        Dot,
        /// <summary>[n] and [m] give [n, m].</summary>
        Outer,
        /// <summary>[n] gives [n+|offset|, n+|offset|]; [m, n] gives the length of diagonal <c>offset</c>.</summary>
        Diag,
        /// <summary>A rank-2 input gives a rank-0 output.</summary>
        Trace,
        /// <summary>[N, C, *spatial] gives [N, C, 1, ..., 1].</summary>
        GlobalPool,
        /// <summary>Output has the index's shape. Index rank equals input rank and each index dim fits the input, except along <c>axis</c>.</summary>
        Gather,
        /// <summary>A rank-1 index of length k replaces the <c>axis</c> dim with k.</summary>
        IndexSelect,
        /// <summary>A rank-0 index removes the <c>axis</c> dim.</summary>
        Select,
        /// <summary>Every output is input 0 with the <c>axis</c> dim set to <c>k</c>, which must not exceed it.</summary>
        TopK,
        /// <summary>Rank-1 output whose length depends on runtime data. Rejected while shapes are static.</summary>
        DataDependent,

        /// <summary>[..., in1] and [..., in2] with weight [out, in1, in2] give [..., out].</summary>
        Bilinear,
        /// <summary>The <see cref="Conv"/> output, then pooled by <c>pool_kernel</c> and <c>pool_stride</c> (empty means the kernel).</summary>
        ConvPool,
        /// <summary>[..., in] with weight [2*hidden, in] (and optional bias [2*hidden]) give [..., hidden].</summary>
        GatedLinear,
        /// <summary>Inputs share one shape. <c>reduction</c> 0 keeps it; 1 or 2 gives rank 0.</summary>
        LossElementwise,
        /// <summary>Logits [N, C, ...] with class-index targets [N, ...]. <c>reduction</c> 0 gives the targets' shape; 1 or 2 gives rank 0.</summary>
        LossClass,
        /// <summary>Input 0 with a trailing dim of size <c>dim</c> appended.</summary>
        AppendDim,
        /// <summary>Ids [...] with table input 1 [vocab, d] give [..., d].</summary>
        Embedding,
        /// <summary>Token ids [...] with tables <c>w_tok</c> [vocab, d] and <c>w_pos</c> [positions, d] give [..., d].</summary>
        TokPosEmbed,
        /// <summary>[*shape(input 0), *shape(input 1)].</summary>
        Jacobian,
        /// <summary>[*shape(input 1), *shape(input 1)].</summary>
        InputSquared,
        /// <summary>Like <see cref="InputSquared"/>, but input 0 must be rank 0.</summary>
        Hessian,
        /// <summary>Input 0 broadcast to <c>shape</c>: new dims are prepended, -1 keeps a dim, and an existing dim must be 1 or equal.</summary>
        Expand,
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
    /// <param name="Dtype">How output dtypes follow from input dtypes.</param>
    /// <param name="InputRoles">The dtype role of each input, aligned with <paramref name="Inputs"/>.</param>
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
        DtypeClass Dtype,
        DtypeRole[] InputRoles,
        bool Review)
    {
        public const int Variadic = ushort.MaxValue;
    }
}
