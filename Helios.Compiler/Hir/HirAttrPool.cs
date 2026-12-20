using System.Buffers.Binary;
using System.Text;
using Helios.Compiler.Core;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Hir
{
    /// <summary>One attribute record read back from a <see cref="HirAttrPool"/> block.</summary>
    public readonly ref struct HirAttr(ushort key, AttrType type, int count, ReadOnlySpan<byte> payload)
    {
        public ushort Key { get; } = key;
        public AttrType Type { get; } = type;

        /// <summary>Elements in a list, bytes in a string, 1 for a scalar.</summary>
        public int Count { get; } = count;

        public ReadOnlySpan<byte> Payload { get; } = payload;

        public long Int(int i = 0) => BinaryPrimitives.ReadInt64LittleEndian(Payload[(i * 8)..]);
        public double Float(int i = 0) => BinaryPrimitives.ReadDoubleLittleEndian(Payload[(i * 8)..]);
        public string String() => Encoding.UTF8.GetString(Payload[..Count]);
    }

    /// <summary>
    /// Attribute blocks of a <see cref="HirGraph"/>, in the same keyed TLV layout as the <c>.hlx</c> ATTRS section, so
    /// emission copies them. A block is a <c>u16</c> record count padded to 8 bytes, then records of
    /// <c>u16 key, u8 type, u8 n, u32 pad</c> each followed by a payload padded to 8: <c>n</c> i64 or f64 elements, or
    /// <c>n</c> utf8 bytes for a string. Only attributes the source wrote are stored; the rest take schema defaults.
    /// </summary>
    public sealed class HirAttrPool
    {
        /// <summary>Offset meaning "no attribute block".</summary>
        public const uint None = 0xFFFFFFFFu;

        /// <summary>The most elements a list (or bytes a string) can have: <c>n</c> is a u8.</summary>
        public const int MaxElements = byte.MaxValue;

        private readonly GrowableArray<byte> _bytes = new(256);

        public ReadOnlySpan<byte> Bytes => _bytes.Span;

        /// <summary>
        /// Appends a block for the written attributes of <paramref name="attrs"/> and returns its offset, or
        /// <see cref="None"/> when nothing was written. Fails on a list or string longer than <see cref="MaxElements"/>;
        /// <paramref name="tooLong"/> is then the attribute's index in the schema.
        /// </summary>
        public bool TryAdd(OpAttrs attrs, out uint offset, out int tooLong)
        {
            offset = None;
            tooLong = -1;
            var specs = attrs.Op.Attrs;
            int written = 0;
            for (int i = 0; i < specs.Length; i++)
            {
                if (attrs.Written(i) is not { } v) continue;
                if (Elements(v) > MaxElements)
                {
                    tooLong = i;
                    return false;
                }
                written++;
            }
            if (written == 0) return true;

            int start = _bytes.Count;
            BinaryPrimitives.WriteUInt16LittleEndian(_bytes.Reserve(8), (ushort)written);
            for (int i = 0; i < specs.Length; i++)
            {
                if (attrs.Written(i) is { } v) Record(specs[i].Key, v);
            }
            offset = (uint)start;
            return true;
        }

        /// <summary>The records of the block at <paramref name="offset"/>, in the order they were written.</summary>
        public Enumerator Read(uint offset) => new(offset == None ? default : _bytes.Span[(int)offset..]);

        /// <summary>The bytes of the block at <paramref name="offset"/>; empty for <see cref="None"/>.</summary>
        public ReadOnlySpan<byte> Block(uint offset)
        {
            if (offset == None) return default;
            int size = 8;
            foreach (var a in Read(offset)) size += 8 + a.Payload.Length;
            return _bytes.Span.Slice((int)offset, size);
        }

        public ref struct Enumerator
        {
            private ReadOnlySpan<byte> _rest;
            private int _left;

            internal Enumerator(ReadOnlySpan<byte> block)
            {
                _left = block.IsEmpty ? 0 : BinaryPrimitives.ReadUInt16LittleEndian(block);
                _rest = block.IsEmpty ? default : block[8..];
                Current = default;
            }

            public HirAttr Current { get; private set; }

            public readonly Enumerator GetEnumerator() => this;

            public bool MoveNext()
            {
                if (_left == 0) return false;
                _left--;
                var type = (AttrType)_rest[2];
                int n = _rest[3];
                int size = PayloadSize(type, n);
                Current = new HirAttr(BinaryPrimitives.ReadUInt16LittleEndian(_rest), type, n, _rest.Slice(8, size));
                _rest = _rest[(8 + size)..];
                return true;
            }
        }

        private void Record(ushort key, AttrValue v)
        {
            int n = Elements(v);
            var rec = _bytes.Reserve(8 + PayloadSize(v.Type, n));
            BinaryPrimitives.WriteUInt16LittleEndian(rec, key);
            rec[2] = (byte)v.Type;
            rec[3] = (byte)n;
            var p = rec[8..];
            switch (v.Type)
            {
                case AttrType.Float or AttrType.Floats:
                    for (int i = 0; i < v.Floats.Length; i++) BinaryPrimitives.WriteDoubleLittleEndian(p[(i * 8)..], v.Floats[i]);
                    break;
                case AttrType.String:
                    Encoding.UTF8.GetBytes(v.Str, p);
                    break;
                default: // Int, Ints, Bool, Dtype: i64 elements
                    for (int i = 0; i < v.Ints.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(p[(i * 8)..], v.Ints[i]);
                    break;
            }
        }

        private static int Elements(AttrValue v) => v.Type switch
        {
            AttrType.String => Encoding.UTF8.GetByteCount(v.Str ?? ""),
            AttrType.Float or AttrType.Floats => v.Floats.Length,
            _ => v.Ints.Length,
        };

        private static int PayloadSize(AttrType type, int n) => type == AttrType.String ? (n + 7) & ~7 : n * 8;
    }
}
