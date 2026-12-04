using System.Collections.Immutable;
using System.Text;

namespace Helios.Compiler.Typing
{
    /// <summary>
    /// Why shape or dtype inference rejected an op use. The caller turns it into a diagnostic, naming the operand at
    /// <see cref="Input"/> (or the attribute <see cref="Attr"/>) and pointing at its span.
    /// </summary>
    /// <param name="Code">A DiagnosticRegistry key in the type-checker block.</param>
    /// <param name="Input">Index of the operand at fault, or -1 when the attribute or the op as a whole is.</param>
    /// <param name="Attr">Name of the attribute at fault, if any.</param>
    /// <param name="Message">What is wrong, in terms of shapes, dtypes and values only.</param>
    public sealed record TypeCheckError(string Code, int Input, string? Attr, string Message)
    {
        internal const string DtypeMismatch = "H-0600-0001";
        internal const string ShapeMismatch = "H-0600-0002";
        internal const string RankMismatch = "H-0600-0003";
        internal const string InvalidDtype = "H-0600-0006";
        internal const string InvalidShape = "H-0600-0007";
        internal const string AxisOutOfRange = "H-0600-0019";
        internal const string InvalidAttr = "H-0600-0020";
        internal const string DataDependent = "H-0600-0021";

        internal static TypeCheckError Mismatch(int input, string message) => new(ShapeMismatch, input, null, message);
        internal static TypeCheckError Rank(int input, string message) => new(RankMismatch, input, null, message);
        internal static TypeCheckError Invalid(int input, string message) => new(InvalidShape, input, null, message);
        internal static TypeCheckError Attribute(string attr, string message) => new(InvalidAttr, -1, attr, message);

        internal static TypeCheckError Axis(string attr, long axis, int rank) =>
            new(AxisOutOfRange, -1, attr, $"{attr} {axis} is out of range for rank {rank}");
    }

    public static class ShapeText
    {
        /// <summary>Formats a shape as <c>[2, 3]</c>; rank 0 is <c>[]</c>.</summary>
        public static string Format(ImmutableArray<long> shape) => Format(shape.AsSpan());

        public static string Format(ReadOnlySpan<long> shape)
        {
            var sb = new StringBuilder("[");
            for (int i = 0; i < shape.Length; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(shape[i]);
            }
            return sb.Append(']').ToString();
        }
    }
}
