namespace Helios.Compiler.Syntax
{
    /// <summary>An interned identifier. Compare ids, never strings. <see cref="None"/> (0) is never handed out.</summary>
    public readonly record struct NameId(uint Value)
    {
        public static readonly NameId None = new(0);

        public bool IsNone => Value == 0;

        public override string ToString() => $"#{Value}";
    }

    /// <summary>
    /// Ordinal, case-sensitive string interner for one compilation. It is an open-addressing hash table keyed by the
    /// hash of a <see cref="ReadOnlySpan{T}"/>, so interning a name that already exists allocates nothing. Only a new
    /// name allocates, once, for its string. Ids are dense in first-intern order (1, 2, 3, ...), so they are
    /// deterministic for a given input. Not thread-safe.
    /// </summary>
    public sealed class NameTable
    {
        private const int InitialCapacity = 64; // power of two

        private int[] _slots;              // 0 = empty, else NameId.Value
        private string[] _names;           // indexed by NameId.Value; [0] unused
        private int[] _hashes;             // indexed by NameId.Value
        private int _count;                // names interned

        public NameTable(int capacity = InitialCapacity)
        {
            var cap = InitialCapacity;
            while (cap < capacity * 2) cap <<= 1;
            _slots = new int[cap];
            _names = new string[capacity + 1];
            _hashes = new int[capacity + 1];
        }

        public int Count => _count;

        public string this[NameId id] =>
            id.IsNone || id.Value > (uint)_count
                ? throw new ArgumentOutOfRangeException(nameof(id), id, null)
                : _names[id.Value];

        public NameId Intern(ReadOnlySpan<char> name)
        {
            var hash = string.GetHashCode(name);
            var mask = _slots.Length - 1;
            var i = hash & mask;
            while (true)
            {
                var slot = _slots[i];
                if (slot == 0) break;
                if (_hashes[slot] == hash && name.SequenceEqual(_names[slot])) return new NameId((uint)slot);
                i = (i + 1) & mask;
            }

            // new name: claim slot i
            var id = ++_count;
            if (id == _names.Length)
            {
                Array.Resize(ref _names, _names.Length * 2);
                Array.Resize(ref _hashes, _hashes.Length * 2);
            }
            _names[id] = name.ToString();
            _hashes[id] = hash;
            _slots[i] = id;
            if (_count * 2 > _slots.Length) Grow();
            return new NameId((uint)id);
        }

        public NameId Intern(string name) => Intern(name.AsSpan());

        public bool TryGet(ReadOnlySpan<char> name, out NameId id)
        {
            var hash = string.GetHashCode(name);
            var mask = _slots.Length - 1;
            for (var i = hash & mask; _slots[i] != 0; i = (i + 1) & mask)
            {
                var slot = _slots[i];
                if (_hashes[slot] == hash && name.SequenceEqual(_names[slot]))
                {
                    id = new NameId((uint)slot);
                    return true;
                }
            }
            id = NameId.None;
            return false;
        }

        private void Grow()
        {
            var slots = new int[_slots.Length * 2];
            var mask = slots.Length - 1;
            for (int id = 1; id <= _count; id++)
            {
                var i = _hashes[id] & mask;
                while (slots[i] != 0) i = (i + 1) & mask;
                slots[i] = id;
            }
            _slots = slots;
        }
    }
}
