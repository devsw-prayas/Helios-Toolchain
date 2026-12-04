using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Tests.Typing
{
    /// <summary>Runs shape inference on a registry op with shapes given as arrays and attributes given by name.</summary>
    internal static class ShapeTestHelper
    {
        public static OpAttrs Attrs(OpSchema op, (string Name, AttrValue Value)[] given)
        {
            var values = new AttrValue?[op.Attrs.Length];
            foreach (var (name, value) in given)
            {
                int i = Array.FindIndex(op.Attrs, a => a.Name == name);
                Assert.True(i >= 0, $"{op.Name} has no attribute {name}");
                values[i] = value;
            }
            return new OpAttrs(op, values);
        }

        public static TypeCheckError? Run(string opName, long[][] inputs, out List<ImmutableArray<long>> outputs, params (string, AttrValue)[] attrs)
        {
            var op = OpSchemaRegistry.Schemas[opName];
            var shapes = inputs.Select(ImmutableArray.Create).ToArray();
            outputs = [];
            return ShapeInference.Infer(op, shapes, Attrs(op, attrs), outputs);
        }

        /// <summary>Infers a single-output op and returns its shape formatted, e.g. <c>[2, 3]</c>.</summary>
        public static string Out(string opName, long[][] inputs, params (string, AttrValue)[] attrs)
        {
            var e = Run(opName, inputs, out var outs, attrs);
            Assert.True(e is null, $"{opName}: unexpected error {e}");
            Assert.Single(outs);
            return ShapeText.Format(outs[0]);
        }

        /// <summary>Infers a multi-output op and returns every output shape, joined by spaces.</summary>
        public static string Outs(string opName, long[][] inputs, params (string, AttrValue)[] attrs)
        {
            var e = Run(opName, inputs, out var outs, attrs);
            Assert.True(e is null, $"{opName}: unexpected error {e}");
            return string.Join(" ", outs.Select(s => ShapeText.Format(s)));
        }

        /// <summary>Asserts the inference fails with <paramref name="code"/> and returns the error.</summary>
        public static TypeCheckError Fails(string code, string opName, long[][] inputs, params (string, AttrValue)[] attrs)
        {
            var e = Run(opName, inputs, out var outs, attrs);
            Assert.NotNull(e);
            Assert.True(code == e.Code, $"{opName}: expected {code}, got {e}");
            Assert.Empty(outs);
            Assert.True(DiagnosticRegistry.Diagnostics.ContainsKey(e.Code));
            return e;
        }

        public static (string, AttrValue) I(string name, long v) => (name, AttrValue.Int(v));
        public static (string, AttrValue) L(string name, params long[] v) => (name, AttrValue.OfInts(v));
        public static (string, AttrValue) B(string name, bool v) => (name, AttrValue.Bool(v));

        public const string ShapeMismatch = "H-0600-0002";
        public const string RankMismatch = "H-0600-0003";
        public const string InvalidShape = "H-0600-0007";
        public const string AxisOutOfRange = "H-0600-0019";
        public const string InvalidAttr = "H-0600-0020";
        public const string DataDependent = "H-0600-0021";
    }
}
