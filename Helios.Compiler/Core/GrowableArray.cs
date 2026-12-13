using System.Runtime.CompilerServices;

namespace Helios.Compiler.Core
{
    /// <summary>
    /// An append-mostly array with <c>ref</c> element access and a <see cref="Span"/> view. Grows by doubling. Used for
    /// the struct-of-arrays columns of the HIR, where a <see cref="List{T}"/> would copy on every element write.
    /// </summary>
    public sealed class GrowableArray<T>(int capacity = 16)
    {
        private T[] _items = new T[Math.Max(capacity, 1)];

        public int Count { get; private set; }

        public Span<T> Span => _items.AsSpan(0, Count);

        public ref T this[int index]
        {
            get
            {
                if ((uint)index >= (uint)Count) ThrowIndex(index);
                return ref _items[index];
            }
        }

        /// <summary>Appends <paramref name="item"/> and returns its index.</summary>
        public int Add(T item)
        {
            if (Count == _items.Length) Grow(Count + 1);
            _items[Count] = item;
            return Count++;
        }

        public void AddRange(ReadOnlySpan<T> items)
        {
            if (Count + items.Length > _items.Length) Grow(Count + items.Length);
            items.CopyTo(_items.AsSpan(Count));
            Count += items.Length;
        }

        /// <summary>Appends <paramref name="n"/> default elements and returns them for in-place writing.</summary>
        public Span<T> Reserve(int n)
        {
            if (Count + n > _items.Length) Grow(Count + n);
            var s = _items.AsSpan(Count, n);
            s.Clear();
            Count += n;
            return s;
        }

        public void Clear()
        {
            if (RuntimeHelpers.IsReferenceOrContainsReferences<T>()) Array.Clear(_items, 0, Count);
            Count = 0;
        }

        private void Grow(int min) => Array.Resize(ref _items, Math.Max(_items.Length * 2, min));

        [MethodImpl(MethodImplOptions.NoInlining)]
        private void ThrowIndex(int index) => throw new ArgumentOutOfRangeException(nameof(index), index, $"count is {Count}");
    }
}
