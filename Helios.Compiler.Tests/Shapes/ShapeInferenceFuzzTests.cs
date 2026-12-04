using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Shapes;

namespace Helios.Compiler.Tests.Shapes
{
    /// <summary>
    /// Every op, random shapes and random attribute values: inference returns outputs or an error, never throws, and
    /// never yields a dim below 1.
    /// </summary>
    public class ShapeInferenceFuzzTests
    {
        private static readonly long[] Interesting = [-3, -2, -1, 0, 1, 2, 3, 4, 7, 8, long.MaxValue, long.MinValue];

        private static long Pick(Random r) => r.Next(3) == 0 ? Interesting[r.Next(Interesting.Length)] : r.Next(-4, 9);

        private static AttrValue RandomAttr(AttrSpec spec, Random r)
        {
            switch (spec.Type)
            {
                case AttrType.Int: return AttrValue.Int(Pick(r));
                case AttrType.Bool: return AttrValue.Bool(r.Next(2) == 0);
                case AttrType.Float: return AttrValue.Float(r.NextDouble());
                case AttrType.Ints:
                    var v = new long[r.Next(0, 7)];
                    for (int i = 0; i < v.Length; i++) v[i] = Pick(r);
                    return AttrValue.OfInts(v);
                case AttrType.Floats: return AttrValue.OfFloats(r.NextDouble());
                case AttrType.Dtype: return AttrValue.Dtype(1);
                default: return AttrValue.String("x");
            }
        }

        private static ImmutableArray<long> RandomShape(Random r)
        {
            var s = new long[r.Next(0, 6)];
            for (int i = 0; i < s.Length; i++) s[i] = r.Next(5) == 0 ? r.Next(1, 70) : r.Next(1, 5);
            return ImmutableArray.Create(s);
        }

        [Fact]
        public void InferenceNeverThrowsOnAnyOp()
        {
            var r = new Random(20261204);
            var outputs = new List<ImmutableArray<long>>();
            int ok = 0;
            foreach (var op in OpSchemaRegistry.Schemas.Values.OrderBy(s => s.Name, StringComparer.Ordinal))
            {
                if (op.Shape is ShapeRule.Declared or ShapeRule.Unspecified) continue;
                for (int iter = 0; iter < 300; iter++)
                {
                    int max = op.MaxInputs == OpSchema.Variadic ? op.Inputs.Length + 2 : op.MaxInputs;
                    var inputs = new ImmutableArray<long>[r.Next(op.MinInputs, max + 1)];
                    for (int i = 0; i < inputs.Length; i++) inputs[i] = RandomShape(r);
                    var values = new AttrValue?[op.Attrs.Length];
                    for (int i = 0; i < values.Length; i++)
                        if (op.Attrs[i].Required || r.Next(2) == 0) values[i] = RandomAttr(op.Attrs[i], r);

                    var error = ShapeInference.Infer(op, inputs, new OpAttrs(op, values), outputs);
                    if (error is null)
                    {
                        ok++;
                        foreach (var s in outputs)
                            Assert.All(s, d => Assert.True(d >= 1, $"{op.Name}: dim {d} in {ShapeText.Format(s)}"));
                    }
                    else
                    {
                        Assert.Empty(outputs);
                        Assert.True(DiagnosticRegistry.Diagnostics.ContainsKey(error.Code), $"{op.Name}: unknown code {error.Code}");
                        Assert.InRange(error.Input, -1, inputs.Length - 1);
                    }
                }
            }
            Assert.True(ok > 0);
        }
    }
}
