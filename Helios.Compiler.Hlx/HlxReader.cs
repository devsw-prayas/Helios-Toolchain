using System.Buffers.Binary;
using System.Text;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>
    /// Zero-copy view over a .hlx image. <see cref="TryOpen"/> validates only the header and section table, so entry
    /// accessors can still throw on a corrupt image. Run <see cref="HlxVerifier"/> before trusting the contents.
    /// </summary>
    public readonly ref struct HlxReader
    {
        private readonly ReadOnlySpan<byte> _img;

        public ReadOnlySpan<byte> StrTab { get; }
        public ReadOnlySpan<byte> DimPool { get; }
        public ReadOnlySpan<byte> TensorTable { get; }
        public ReadOnlySpan<byte> Attrs { get; }
        public ReadOnlySpan<byte> Consts { get; }
        public ReadOnlySpan<byte> Operands { get; }
        public ReadOnlySpan<byte> Code { get; }

        public byte Major => _img[4];
        public byte Minor => _img[5];
        public int StringCount { get; }
        public int DimCount { get; }
        public int TensorCount { get; }
        public int AttrBlockCount { get; }
        public int ConstCount { get; }
        public int OperandCount { get; }
        public int InstructionCount { get; }

        private HlxReader(ReadOnlySpan<byte> img, scoped ReadOnlySpan<long> offs, scoped ReadOnlySpan<long> sizes, scoped ReadOnlySpan<uint> counts)
        {
            _img = img;
            StrTab = img.Slice((int)offs[0], (int)sizes[0]);
            DimPool = img.Slice((int)offs[1], (int)sizes[1]);
            TensorTable = img.Slice((int)offs[2], (int)sizes[2]);
            Attrs = img.Slice((int)offs[3], (int)sizes[3]);
            Consts = img.Slice((int)offs[4], (int)sizes[4]);
            Operands = img.Slice((int)offs[5], (int)sizes[5]);
            Code = img.Slice((int)offs[6], (int)sizes[6]);
            StringCount = (int)counts[0];
            DimCount = (int)counts[1];
            TensorCount = (int)counts[2];
            AttrBlockCount = (int)counts[3];
            ConstCount = (int)counts[4];
            OperandCount = (int)counts[5];
            InstructionCount = (int)counts[6];
        }

        /// <summary>Validates the header and section table. On failure <paramref name="error"/> holds the diagnostic.</summary>
        public static bool TryOpen(ReadOnlySpan<byte> img, out HlxReader reader, out HlxDiagnostic error)
        {
            reader = default;
            error = default;
            if (img.Length < HlxLayout.HeaderSize) return Fail(out error, "H-0700-0001", $"image is {img.Length} B");

            if (BinaryPrimitives.ReadUInt32LittleEndian(img) != HlxFormat.Magic)
                return Fail(out error, "H-0700-0002", $"found 0x{BinaryPrimitives.ReadUInt32LittleEndian(img):X8}");
            if (img[4] != HlxFormat.Major || img[5] != HlxFormat.Minor)
                return Fail(out error, "H-0700-0003", $"found {img[4]}.{img[5]}, expected {HlxFormat.Major}.{HlxFormat.Minor}");
            if (BinaryPrimitives.ReadUInt16LittleEndian(img[6..]) != 0 || BinaryPrimitives.ReadUInt32LittleEndian(img[12..]) != 0)
                return Fail(out error, "H-0700-0012", "flags or reserved is non-zero");

            var fileSize = BinaryPrimitives.ReadUInt64LittleEndian(img[24..]);
            if (fileSize != (ulong)img.Length) return Fail(out error, "H-0700-0004", $"header says {fileSize} B, image is {img.Length} B");

            var count = BinaryPrimitives.ReadUInt32LittleEndian(img[8..]);
            if (count != HlxLayout.SectionCount) return Fail(out error, "H-0700-0006", $"found {count}");

            var tableOff = BinaryPrimitives.ReadUInt64LittleEndian(img[16..]);
            const int tableSize = HlxLayout.SectionCount * HlxLayout.SectionEntrySize;
            if (tableOff != HlxLayout.SectionTableOffset) return Fail(out error, "H-0700-0005", $"found {tableOff}");
            if (img.Length < HlxLayout.SectionTableOffset + tableSize) return Fail(out error, "H-0700-0008", "section table");

            Span<long> offs = stackalloc long[HlxLayout.SectionCount];
            Span<long> sizes = stackalloc long[HlxLayout.SectionCount];
            Span<uint> counts = stackalloc uint[HlxLayout.SectionCount];
            long prevEnd = HlxLayout.SectionTableOffset + tableSize;
            for (int i = 0; i < HlxLayout.SectionCount; i++)
            {
                var e = img.Slice(HlxLayout.SectionTableOffset + i * HlxLayout.SectionEntrySize, HlxLayout.SectionEntrySize);
                var kind = BinaryPrimitives.ReadUInt32LittleEndian(e);
                counts[i] = BinaryPrimitives.ReadUInt32LittleEndian(e[4..]);
                var off = BinaryPrimitives.ReadUInt64LittleEndian(e[8..]);
                var size = BinaryPrimitives.ReadUInt64LittleEndian(e[16..]);
                var name = (SectionKind)(i + 1);

                if (kind != (uint)(i + 1)) return Fail(out error, "H-0700-0007", $"entry {i} has kind {kind}");
                if (off > (ulong)img.Length || size > (ulong)img.Length - off)
                    return Fail(out error, "H-0700-0008", $"{name}: [{off}, +{size}) in a {img.Length} B image");
                if (off % HlxLayout.Alignment != 0) return Fail(out error, "H-0700-0009", $"{name} at {off}");
                if ((long)off < prevEnd) return Fail(out error, "H-0700-0011", $"{name} starts at {off}, before {prevEnd}");

                var elem = ElementSize(name);
                if (elem > 0 && size != (ulong)counts[i] * (ulong)elem)
                    return Fail(out error, "H-0700-0010", $"{name}: {size} B for {counts[i]} x {elem} B");

                offs[i] = (long)off;
                sizes[i] = (long)size;
                prevEnd = (long)(off + size);
            }

            reader = new HlxReader(img, offs, sizes, counts);
            return true;
        }

        private static int ElementSize(SectionKind k) => k switch
        {
            SectionKind.DimPool => 8,
            SectionKind.Tensors => HlxLayout.TensorEntrySize,
            SectionKind.Operands => 4,
            SectionKind.Code => HlxLayout.InstSize,
            _ => 0, // STRTAB, ATTRS and CONSTS are variable-length
        };

        private static bool Fail(out HlxDiagnostic d, string code, string detail)
        {
            d = new HlxDiagnostic(code, detail);
            return false;
        }

        // ── entries ────────────────────────────────────────────────

        public TensorEntry Tensor(uint id)
        {
            var e = TensorTable.Slice(checked((int)id * HlxLayout.TensorEntrySize), HlxLayout.TensorEntrySize);
            return new TensorEntry
            {
                NameStr = BinaryPrimitives.ReadUInt32LittleEndian(e),
                Dtype = e[4],
                Rank = e[5],
                Layout = e[6],
                Role = e[7],
                DimsOff = BinaryPrimitives.ReadUInt32LittleEndian(e[8..]),
                ConstOff = BinaryPrimitives.ReadUInt32LittleEndian(e[12..]),
                ConstSize = BinaryPrimitives.ReadUInt32LittleEndian(e[16..]),
                AliasOf = BinaryPrimitives.ReadUInt32LittleEndian(e[20..]),
            };
        }

        public Inst Instruction(int index)
        {
            var e = Code.Slice(checked(index * HlxLayout.InstSize), HlxLayout.InstSize);
            return new Inst
            {
                Opcode = BinaryPrimitives.ReadUInt32LittleEndian(e),
                OperandOff = BinaryPrimitives.ReadUInt32LittleEndian(e[4..]),
                NIn = BinaryPrimitives.ReadUInt16LittleEndian(e[8..]),
                NOut = e[10],
                Flags = e[11],
                AttrOff = BinaryPrimitives.ReadUInt32LittleEndian(e[12..]),
            };
        }

        public long Dim(int index) => BinaryPrimitives.ReadInt64LittleEndian(DimPool[checked(index * 8)..]);

        public void ReadDims(in TensorEntry t, Span<long> dst)
        {
            for (int i = 0; i < t.Rank; i++) dst[i] = Dim((int)t.DimsOff + i);
        }

        public long Numel(in TensorEntry t)
        {
            long n = 1;
            for (int i = 0; i < t.Rank; i++) n = checked(n * Dim((int)t.DimsOff + i));
            return n;
        }

        public uint Operand(int index) => BinaryPrimitives.ReadUInt32LittleEndian(Operands[checked(index * 4)..]);

        public uint Output(in Inst inst, int i) => Operand((int)inst.OperandOff + i);
        public uint Input(in Inst inst, int i) => Operand((int)inst.OperandOff + inst.NOut + i);

        /// <summary>UTF-8 bytes of the STRTAB entry at a byte offset.</summary>
        public ReadOnlySpan<byte> StringBytes(uint off)
        {
            var len = BinaryPrimitives.ReadUInt32LittleEndian(StrTab[(int)off..]);
            return StrTab.Slice((int)off + 4, checked((int)len));
        }

        public string String(uint off) => off == HlxLayout.None ? "" : Encoding.UTF8.GetString(StringBytes(off));

        public ReadOnlySpan<byte> ConstData(in TensorEntry t) =>
            t.ConstOff == HlxLayout.None ? default : Consts.Slice((int)t.ConstOff, (int)t.ConstSize);

        public AttrBlockReader AttrBlock(uint off) => new(Attrs, off);
    }

    /// <summary>One attribute record: payload is the raw bytes, not padded.</summary>
    public readonly ref struct AttrRecord(ushort key, AttrType type, byte n, ReadOnlySpan<byte> payload)
    {
        public ushort Key { get; } = key;
        public AttrType Type { get; } = type;
        public byte N { get; } = n;
        public ReadOnlySpan<byte> Payload { get; } = payload;

        public long Int(int i = 0) => BinaryPrimitives.ReadInt64LittleEndian(Payload[(i * 8)..]);
        public double Float(int i = 0) => BinaryPrimitives.ReadDoubleLittleEndian(Payload[(i * 8)..]);
        public string Str() => Encoding.UTF8.GetString(Payload);
    }

    /// <summary>Walks the records of one attribute block. Throws on a malformed block; the verifier checks first.</summary>
    public ref struct AttrBlockReader
    {
        private readonly ReadOnlySpan<byte> _attrs;
        private int _pos;
        private int _remaining;

        public int Count { get; }
        public AttrRecord Current { get; private set; }

        internal AttrBlockReader(ReadOnlySpan<byte> attrs, uint off)
        {
            _attrs = attrs;
            Count = BinaryPrimitives.ReadUInt16LittleEndian(attrs[(int)off..]);
            _remaining = Count;
            _pos = (int)off + 8;
            Current = default;
        }

        public bool MoveNext()
        {
            if (_remaining == 0) return false;
            var h = _attrs.Slice(_pos, 8);
            var type = (AttrType)h[2];
            var n = h[3];
            var len = type == AttrType.String ? n : n * 8;
            Current = new AttrRecord(BinaryPrimitives.ReadUInt16LittleEndian(h), type, n, _attrs.Slice(_pos + 8, len));
            _pos += 8 + HlxBuilder.PayloadSize(type, n);
            _remaining--;
            return true;
        }

        public AttrBlockReader GetEnumerator() => this;
    }
}
