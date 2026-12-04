using System.Collections.Frozen;

namespace Helios.Compiler.Registry
{
    /// <summary>
    /// How an op's output dtypes follow from its input dtypes. Each class is a support table of
    /// <c>inputs → accumulate → outputs</c> rows; a combination with no row is an error, and nothing is promoted.
    /// </summary>
    public enum DtypeClass : byte
    {
        /// <summary>No outputs (markers, assertions, region delimiters).</summary>
        None,
        /// <summary>Dtype comes from the source declaration (entry inputs, params, consts).</summary>
        Declared,
        /// <summary>Matrix multiply-accumulate (matmul, conv, linear, attention). Rows pair the first two data inputs.</summary>
        Mma,
        /// <summary>Accumulating reductions over float or int data.</summary>
        Reduce,
        /// <summary>Accumulating reductions that only make sense on floats (mean, norms, softmax, average pooling).</summary>
        ReduceFloat,
        /// <summary>Losses: computed and returned in f32.</summary>
        Loss,
        /// <summary>Arithmetic on any non-bool dtype; output keeps it.</summary>
        Elementwise,
        /// <summary>Math functions and activations; floats only, output keeps the dtype.</summary>
        ElementwiseFloat,
        /// <summary>Comparisons: any dtype in, bool out.</summary>
        Compare,
        /// <summary>Logical ops: bool in, bool out.</summary>
        Logical,
        /// <summary>Index-valued results (argmax, shape, numel): any dtype in, int64 out.</summary>
        Index,
        /// <summary>Lookups by an index input: output has the data dtype.</summary>
        Gather,
        /// <summary>Data movement that never changes values: any dtype, output keeps it.</summary>
        ShapeOnly,
        /// <summary>Output dtype from the <c>dtype</c> attribute, else the destination hint, else f32.</summary>
        FromAttr,
        /// <summary>Values keep the data dtype; indices are int64.</summary>
        TopK,
        /// <summary>Float data to int8 or uint8.</summary>
        Quantize,
        /// <summary>int8 or uint8 data to a float.</summary>
        Dequantize,
    }

    /// <summary>What dtype an input must have, relative to its op's dtype class.</summary>
    public enum DtypeRole : byte
    {
        /// <summary>Matched against the class's rows. All data inputs share one dtype, except the Mma operand pair.</summary>
        Data,
        /// <summary>Must equal the output dtype (bias, norm weights, residual).</summary>
        Result,
        /// <summary>int32 or int64.</summary>
        Index,
        /// <summary>bool.</summary>
        Bool,
        /// <summary>bool, or the output dtype (an additive mask).</summary>
        Mask,
        /// <summary>Any float dtype (learning rates, scales).</summary>
        Float,
        /// <summary>Any integer dtype (zero points).</summary>
        Int,
        /// <summary>Unconstrained (shape-only uses, step counters).</summary>
        Any,
    }

    /// <summary>One supported combination. Single-input classes have <c>A == B</c>.</summary>
    /// <param name="Accumulate">The dtype the op accumulates in, or null when it does not accumulate.</param>
    /// <param name="Outputs">Allowed output dtypes; the first is the default.</param>
    public sealed record DtypeRow(Dtype A, Dtype B, Dtype? Accumulate, Dtype[] Outputs);

    public static class DtypeClassRegistry
    {
        private static readonly FrozenDictionary<(DtypeClass, Dtype, Dtype), DtypeRow> Lookup;

        /// <summary>Every row of every class, in table order.</summary>
        public static readonly FrozenDictionary<DtypeClass, DtypeRow[]> Rows;

        public static readonly Dtype[] AllDtypes = Enum.GetValues<Dtype>();
        public static readonly Dtype[] Floats = [Dtype.Float16, Dtype.BFloat16, Dtype.Float32, Dtype.Float64];
        public static readonly Dtype[] Ints = [Dtype.Int8, Dtype.UInt8, Dtype.Int16, Dtype.Int32, Dtype.Int64];
        private static readonly Dtype[] Fp8 = [Dtype.Float8E4M3, Dtype.Float8E5M2];
        private static readonly Dtype[] Int8s = [Dtype.Int8, Dtype.UInt8];

        public static bool IsFloat(Dtype d) => Array.IndexOf(Floats, d) >= 0;
        public static bool IsInt(Dtype d) => Array.IndexOf(Ints, d) >= 0;

        static DtypeClassRegistry()
        {
            var rows = new Dictionary<DtypeClass, List<DtypeRow>>();
            void Add(DtypeClass c, Dtype a, Dtype b, Dtype? acc, params Dtype[] outputs)
            {
                if (!rows.TryGetValue(c, out var list)) rows[c] = list = [];
                list.Add(new DtypeRow(a, b, acc, outputs));
            }
            void Same(DtypeClass c, Dtype d, Dtype? acc, params Dtype[] outputs) => Add(c, d, d, acc, outputs);

            // Mma: tensor-core support on Ampere, Hopper and Blackwell.
            Same(DtypeClass.Mma, Dtype.Float16, Dtype.Float32, Dtype.Float16, Dtype.Float32);
            Same(DtypeClass.Mma, Dtype.BFloat16, Dtype.Float32, Dtype.BFloat16, Dtype.Float32);
            Same(DtypeClass.Mma, Dtype.Tf32, Dtype.Float32, Dtype.Float32);
            Same(DtypeClass.Mma, Dtype.Float32, Dtype.Float32, Dtype.Float32);
            Same(DtypeClass.Mma, Dtype.Float64, Dtype.Float64, Dtype.Float64);
            foreach (var a in Fp8)
                foreach (var b in Fp8)
                    Add(DtypeClass.Mma, a, b, Dtype.Float32,
                        Dtype.BFloat16, Dtype.Float16, Dtype.Float32, Dtype.Float8E4M3, Dtype.Float8E5M2);
            foreach (var a in Int8s)
                foreach (var b in Int8s)
                    Add(DtypeClass.Mma, a, b, Dtype.Int32, Dtype.Int32, Dtype.Int8);

            foreach (var c in new[] { DtypeClass.Reduce, DtypeClass.ReduceFloat })
            {
                Same(c, Dtype.Float16, Dtype.Float32, Dtype.Float16, Dtype.Float32);
                Same(c, Dtype.BFloat16, Dtype.Float32, Dtype.BFloat16, Dtype.Float32);
                Same(c, Dtype.Float32, Dtype.Float32, Dtype.Float32);
                Same(c, Dtype.Float64, Dtype.Float64, Dtype.Float64);
            }
            foreach (var d in Ints) Same(DtypeClass.Reduce, d, Dtype.Int64, Dtype.Int64);

            foreach (var d in new[] { Dtype.Float16, Dtype.BFloat16, Dtype.Float32 })
                Same(DtypeClass.Loss, d, Dtype.Float32, Dtype.Float32);

            foreach (var d in AllDtypes)
            {
                if (d != Dtype.Bool) Same(DtypeClass.Elementwise, d, null, d);
                if (d != Dtype.Bool) Same(DtypeClass.TopK, d, null, d);
                Same(DtypeClass.Compare, d, null, Dtype.Bool);
                Same(DtypeClass.Index, d, null, Dtype.Int64);
                Same(DtypeClass.Gather, d, null, d);
                Same(DtypeClass.ShapeOnly, d, null, d);
            }
            foreach (var d in Floats) Same(DtypeClass.ElementwiseFloat, d, null, d);
            Same(DtypeClass.Logical, Dtype.Bool, null, Dtype.Bool);

            foreach (var d in new[] { Dtype.Float16, Dtype.BFloat16, Dtype.Float32 })
                Same(DtypeClass.Quantize, d, null, Dtype.Int8, Dtype.UInt8);
            foreach (var d in Int8s)
                Same(DtypeClass.Dequantize, d, null, Dtype.Float32, Dtype.Float16, Dtype.BFloat16);

            Rows = rows.ToFrozenDictionary(kv => kv.Key, kv => kv.Value.ToArray());
            var lookup = new Dictionary<(DtypeClass, Dtype, Dtype), DtypeRow>();
            foreach (var (c, list) in rows)
                foreach (var r in list)
                    lookup.Add((c, r.A, r.B), r);
            Lookup = lookup.ToFrozenDictionary();
        }

        /// <summary>The row for data dtypes <paramref name="a"/> and <paramref name="b"/> (equal for single-input classes).</summary>
        public static bool TryFind(DtypeClass c, Dtype a, Dtype b, out DtypeRow row) => Lookup.TryGetValue((c, a, b), out row!);
    }
}
