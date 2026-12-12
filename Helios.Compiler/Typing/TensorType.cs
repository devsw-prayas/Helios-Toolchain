using System.Collections.Immutable;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Typing
{
    /// <summary>A concrete tensor type: a dtype and a static shape of positive dims. Compared by value.</summary>
    public readonly struct TensorType(Dtype dtype, ImmutableArray<long> shape) : IEquatable<TensorType>
    {
        public Dtype Dtype { get; } = dtype;
        public ImmutableArray<long> Shape { get; } = shape;

        public bool Equals(TensorType other) => Dtype == other.Dtype && Shape.AsSpan().SequenceEqual(other.Shape.AsSpan());
        public override bool Equals(object? obj) => obj is TensorType t && Equals(t);

        public override int GetHashCode()
        {
            var h = new HashCode();
            h.Add(Dtype);
            foreach (var d in Shape) h.Add(d);
            return h.ToHashCode();
        }

        public static bool operator ==(TensorType a, TensorType b) => a.Equals(b);
        public static bool operator !=(TensorType a, TensorType b) => !a.Equals(b);

        /// <summary>Formats as <c>float32[2, 3]</c>.</summary>
        public override string ToString() => DtypeRegistry.Name(Dtype) + ShapeText.Format(Shape);
    }
}
