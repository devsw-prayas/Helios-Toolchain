using Helios.Compiler.Core;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Interned shapes. Equal dim lists get the same <see cref="ShapeId"/>, so shape equality is an integer compare.
    /// Each entry keeps a mask of symbolic dims, which is always 0 while shapes are static.
    /// </summary>
    public sealed class HirShapePool
    {
        private struct Entry
        {
            public int Offset;
            public int Rank;
            public ulong Symbolic;
            public int Next; // next entry in the same hash bucket, or -1
        }

        private readonly GrowableArray<long> _dims = new(64);
        private readonly GrowableArray<Entry> _entries = new(16);
        private readonly Dictionary<int, int> _buckets = [];

        public int Count => _entries.Count;

        public ShapeId Intern(ReadOnlySpan<long> dims)
        {
            int hash = Hash(dims);
            if (_buckets.TryGetValue(hash, out int head))
            {
                for (int i = head; i >= 0; i = _entries[i].Next)
                    if (Dims(new ShapeId(i)).SequenceEqual(dims)) return new ShapeId(i);
            }
            int offset = _dims.Count;
            _dims.AddRange(dims);
            int id = _entries.Add(new Entry { Offset = offset, Rank = dims.Length, Next = _buckets.TryGetValue(hash, out int h) ? h : -1 });
            _buckets[hash] = id;
            return new ShapeId(id);
        }

        public ReadOnlySpan<long> Dims(ShapeId id)
        {
            ref var e = ref _entries[id.Index];
            return _dims.Span.Slice(e.Offset, e.Rank);
        }

        public int Rank(ShapeId id) => _entries[id.Index].Rank;

        /// <summary>Bit i set when dim i is symbolic. Reserved: always 0 while shapes are static.</summary>
        public ulong SymbolicMask(ShapeId id) => _entries[id.Index].Symbolic;

        /// <summary>Formats as <c>[2, 3]</c>.</summary>
        public string Format(ShapeId id) => "[" + string.Join(", ", Dims(id).ToArray()) + "]";

        private static int Hash(ReadOnlySpan<long> dims)
        {
            var h = new HashCode();
            h.Add(dims.Length);
            foreach (var d in dims) h.Add(d);
            return h.ToHashCode();
        }
    }
}
