using System.Runtime.CompilerServices;

namespace Helios.Compiler.Hlx
{
    /// <summary>Append-only growable array owned by one builder. Grows by doubling and never shrinks.</summary>
    internal sealed class GrowableBuffer<T>(int initialCapacity = 64) where T : unmanaged
    {
        private T[] _items = new T[initialCapacity];

        public int Count { get; private set; }

        public ReadOnlySpan<T> Span => _items.AsSpan(0, Count);

        public ref T this[int index]
        {
            get
            {
                if ((uint)index >= (uint)Count) ThrowIndex(index);
                return ref _items[index];
            }
        }

        public void Add(T item)
        {
            if (Count == _items.Length) Grow(Count + 1);
            _items[Count++] = item;
        }

        public void AddRange(ReadOnlySpan<T> items)
        {
            if (Count + items.Length > _items.Length) Grow(Count + items.Length);
            items.CopyTo(_items.AsSpan(Count));
            Count += items.Length;
        }

        /// <summary>Appends <paramref name="n"/> zeroed elements and returns them for in-place writing.</summary>
        public Span<T> Reserve(int n)
        {
            if (Count + n > _items.Length) Grow(Count + n);
            var s = _items.AsSpan(Count, n);
            s.Clear();
            Count += n;
            return s;
        }

        public Span<T> Slice(int start, int length) => _items.AsSpan(0, Count).Slice(start, length);

        public void Truncate(int count)
        {
            if ((uint)count > (uint)Count) ThrowIndex(count);
            Count = count;
        }

        private void Grow(int min)
        {
            var cap = Math.Max(_items.Length * 2, min);
            Array.Resize(ref _items, cap);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ThrowIndex(int i) => throw new ArgumentOutOfRangeException(nameof(i), i, null);
    }
}
