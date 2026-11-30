using System.Buffers.Binary;
using System.Collections.Frozen;
using System.Text;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>Description of one tensor passed to <see cref="HlxBuilder.AddTensor"/>.</summary>
    public readonly ref struct TensorDesc(ReadOnlySpan<char> name, byte dtype, ReadOnlySpan<long> dims, TensorRole role = TensorRole.Temp)
    {
        public ReadOnlySpan<char> Name { get; } = name;
        public byte Dtype { get; } = dtype;
        public ReadOnlySpan<long> Dims { get; } = dims;
        public TensorRole Role { get; } = role;
        public byte Layout { get; init; }

        /// <summary>An earlier tensor whose memory this one may reuse. A hint only, never semantics.</summary>
        public uint? AliasOf { get; init; }
    }

    /// <summary>
    /// Explicit owner of every .hlx pool. Build tensors and instructions, then call <see cref="WriteTo"/> once to freeze.
    /// Every tensor id must be defined by exactly one instruction, and only after every input it reads is defined.
    /// </summary>
    public sealed class HlxBuilder
    {
        private static readonly FrozenDictionary<uint, OpSchema> SchemaByCode = BuildSchemaIndex();

        private readonly GrowableBuffer<byte> _strtab = new(256);
        private readonly GrowableBuffer<long> _dims = new(64);
        private readonly GrowableBuffer<TensorEntry> _tensors = new(64);
        private readonly GrowableBuffer<bool> _defined = new(64);
        private readonly GrowableBuffer<byte> _attrs = new(256);
        private readonly GrowableBuffer<uint> _attrBlocks = new(32);
        private readonly GrowableBuffer<byte> _consts = new(256);
        private readonly GrowableBuffer<uint> _operands = new(128);
        private readonly GrowableBuffer<Inst> _code = new(64);

        private int _stringCount;
        private int _constCount;
        private bool _frozen;

        // open attribute block state (one at a time)
        private bool _attrOpen;
        private int _attrStart;
        private ushort _attrCount;

        public int TensorCount => _tensors.Count;
        public int InstructionCount => _code.Count;

        private static FrozenDictionary<uint, OpSchema> BuildSchemaIndex()
        {
            var d = new Dictionary<uint, OpSchema>(OpSchemaRegistry.Schemas.Count);
            foreach (var s in OpSchemaRegistry.Schemas.Values) d.Add(s.Code.Value, s);
            return d.ToFrozenDictionary();
        }

        public static bool TryGetSchema(OpCode op, out OpSchema schema) => SchemaByCode.TryGetValue(op.Value, out schema!);

        // ── strings ────────────────────────────────────────────────

        /// <summary>Appends a <c>u32 len + utf8</c> entry, padded to 4 bytes. Returns its byte offset in STRTAB.</summary>
        public uint AddString(ReadOnlySpan<char> s)
        {
            ThrowIfFrozen();
            var len = Encoding.UTF8.GetByteCount(s);
            var off = _strtab.Count;
            var dst = _strtab.Reserve(4 + ((len + 3) & ~3));
            BinaryPrimitives.WriteUInt32LittleEndian(dst, (uint)len);
            Encoding.UTF8.GetBytes(s, dst.Slice(4, len));
            _stringCount++;
            return (uint)off;
        }

        // ── tensors ────────────────────────────────────────────────

        /// <summary>Declares a tensor and returns its SSA id. It is not defined until an instruction outputs it.</summary>
        public uint AddTensor(in TensorDesc t)
        {
            ThrowIfFrozen();
            if (!DtypeInfo.IsKnown(t.Dtype)) throw new HlxBuildException($"unknown dtype id 0x{t.Dtype:X2}");
            if (t.Dims.Length > byte.MaxValue) throw new HlxBuildException($"rank {t.Dims.Length} exceeds 255");
            for (int i = 0; i < t.Dims.Length; i++)
                if (t.Dims[i] < 0) throw new HlxBuildException($"dim {i} is {t.Dims[i]}: symbolic dims are rejected in v2.1");
            if (t.AliasOf is uint a && a >= (uint)_tensors.Count)
                throw new HlxBuildException($"alias_of %{a} must name an earlier tensor");

            var entry = new TensorEntry
            {
                NameStr = t.Name.IsEmpty ? HlxLayout.None : AddString(t.Name),
                Dtype = t.Dtype,
                Rank = (byte)t.Dims.Length,
                Layout = t.Layout,
                Role = (byte)t.Role,
                DimsOff = (uint)_dims.Count,
                ConstOff = HlxLayout.None,
                ConstSize = 0,
                AliasOf = t.AliasOf ?? HlxLayout.None,
            };
            _dims.AddRange(t.Dims);
            _tensors.Add(entry);
            _defined.Add(false);
            return (uint)(_tensors.Count - 1);
        }

        /// <summary>Attaches constant data to a tensor. Returns its byte offset in CONSTS.</summary>
        public uint AddConst(uint tensorId, ReadOnlySpan<byte> data)
        {
            ThrowIfFrozen();
            ref var t = ref TensorRef(tensorId);
            if (t.ConstOff != HlxLayout.None) throw new HlxBuildException($"%{tensorId} already has constant data");

            var expected = Numel(t) * DtypeInfo.SizeOf(t.Dtype);
            if (expected != data.Length)
                throw new HlxBuildException($"%{tensorId}: const data is {data.Length} B, numel * sizeof(dtype) is {expected} B");
            if (expected > uint.MaxValue) throw new HlxBuildException($"%{tensorId}: const data exceeds 4 GiB");

            PadTo8(_consts);
            var off = (uint)_consts.Count;
            _consts.AddRange(data);
            t.ConstOff = off;
            t.ConstSize = (uint)data.Length;
            _constCount++;
            return off;
        }

        // ── attributes ─────────────────────────────────────────────

        /// <summary>Opens a keyed TLV attribute block. Call <see cref="AttrWriter.End"/> before the next Emit.</summary>
        public AttrWriter BeginAttrs()
        {
            ThrowIfFrozen();
            if (_attrOpen) throw new HlxBuildException("an attribute block is already open");
            PadTo8(_attrs);
            _attrStart = _attrs.Count;
            _attrs.Reserve(8); // u16 count + 6 pad
            _attrCount = 0;
            _attrOpen = true;
            return new AttrWriter(this, _attrStart);
        }

        internal void WriteAttr(int start, ushort key, AttrType type, int n, ReadOnlySpan<byte> payload)
        {
            if (!_attrOpen || start != _attrStart) throw new HlxBuildException("attribute block is not open");
            if (n > byte.MaxValue) throw new HlxBuildException($"attr {key}: {n} elements exceeds 255");
            if (HasAttrKey(key)) throw new HlxBuildException($"attr key {key} written twice");

            var rec = _attrs.Reserve(8 + HlxLayout.Align(payload.Length));
            BinaryPrimitives.WriteUInt16LittleEndian(rec, key);
            rec[2] = (byte)type;
            rec[3] = (byte)n;
            payload.CopyTo(rec[8..]);
            _attrCount++;
        }

        internal uint EndAttrs(int start)
        {
            if (!_attrOpen || start != _attrStart) throw new HlxBuildException("attribute block is not open");
            BinaryPrimitives.WriteUInt16LittleEndian(_attrs.Slice(_attrStart, 2), _attrCount);
            _attrOpen = false;
            _attrBlocks.Add((uint)_attrStart);
            return (uint)_attrStart;
        }

        private bool HasAttrKey(ushort key)
        {
            var block = _attrs.Span[(_attrStart + 8)..];
            for (int i = 0; i < _attrCount; i++)
            {
                if (BinaryPrimitives.ReadUInt16LittleEndian(block) == key) return true;
                block = block[(8 + PayloadSize((AttrType)block[2], block[3]))..];
            }
            return false;
        }

        internal static int PayloadSize(AttrType type, int n) => type == AttrType.String ? HlxLayout.Align(n) : n * 8;

        // ── instructions ───────────────────────────────────────────

        /// <summary>Appends one instruction and returns its index in CODE.</summary>
        /// <exception cref="HlxSsaException">An output is already defined, or an input is not yet defined.</exception>
        public int Emit(OpCode op, ReadOnlySpan<uint> outs, ReadOnlySpan<uint> ins, uint attrOff = HlxLayout.None)
        {
            ThrowIfFrozen();
            if (_attrOpen) throw new HlxBuildException("close the attribute block before Emit");
            if (!SchemaByCode.TryGetValue(op.Value, out var s)) throw new HlxBuildException($"unknown opcode {op}");

            if (ins.Length < s.MinInputs || ins.Length > s.MaxInputs)
                throw new HlxBuildException($"{s.Name}: {ins.Length} inputs, schema allows {s.MinInputs}..{Bound(s.MaxInputs)}");
            if (outs.Length < s.MinOutputs || outs.Length > s.MaxOutputs)
                throw new HlxBuildException($"{s.Name}: {outs.Length} outputs, schema allows {s.MinOutputs}..{Bound(s.MaxOutputs)}");
            if (ins.Length > ushort.MaxValue || outs.Length > byte.MaxValue)
                throw new HlxBuildException($"{s.Name}: n_in must fit u16 and n_out must fit u8");
            if (attrOff != HlxLayout.None && !IsAttrBlock(attrOff))
                throw new HlxBuildException($"{s.Name}: attr_off {attrOff} is not the start of an attribute block");

            // validate everything before mutating, so a throw leaves the builder unchanged
            for (int i = 0; i < ins.Length; i++)
            {
                var id = ins[i];
                if (id >= (uint)_tensors.Count) throw new HlxSsaException($"{s.Name}: input %{id} was never declared");
                if (!_defined[(int)id]) throw new HlxSsaException($"{s.Name}: input %{id} is used before its definition");
            }
            for (int i = 0; i < outs.Length; i++)
            {
                var id = outs[i];
                if (id >= (uint)_tensors.Count) throw new HlxSsaException($"{s.Name}: output %{id} was never declared");
                if (_defined[(int)id]) throw new HlxSsaException($"{s.Name}: output %{id} is already defined");
                for (int j = 0; j < i; j++)
                    if (outs[j] == id) throw new HlxSsaException($"{s.Name}: output %{id} appears twice");
            }

            var operandOff = (uint)_operands.Count;
            _operands.AddRange(outs);
            _operands.AddRange(ins);
            for (int i = 0; i < outs.Length; i++) _defined[(int)outs[i]] = true;

            _code.Add(new Inst
            {
                Opcode = op.Value,
                OperandOff = operandOff,
                NIn = (ushort)ins.Length,
                NOut = (byte)outs.Length,
                Flags = 0,
                AttrOff = attrOff,
            });
            return _code.Count - 1;
        }

        private bool IsAttrBlock(uint off)
        {
            int lo = 0, hi = _attrBlocks.Count - 1;
            var blocks = _attrBlocks.Span;
            while (lo <= hi)
            {
                int mid = (lo + hi) >>> 1;
                if (blocks[mid] == off) return true;
                if (blocks[mid] < off) lo = mid + 1; else hi = mid - 1;
            }
            return false;
        }

        // ── writer ─────────────────────────────────────────────────

        /// <summary>Total image size in bytes. Every section is 8-byte aligned, and so is the file end.</summary>
        public int ComputeSize()
        {
            long cursor = HlxLayout.HeaderSize + HlxLayout.SectionCount * HlxLayout.SectionEntrySize;
            Span<long> sizes = stackalloc long[HlxLayout.SectionCount];
            SectionSizes(sizes);
            for (int i = 0; i < sizes.Length; i++) cursor = HlxLayout.Align(cursor) + sizes[i];
            cursor = HlxLayout.Align(cursor);
            if (cursor > int.MaxValue) throw new HlxBuildException("image exceeds 2 GiB");
            return (int)cursor;
        }

        /// <summary>Writes the image and freezes the builder. Returns the bytes written.</summary>
        /// <exception cref="HlxSsaException">A declared tensor was never defined.</exception>
        public int WriteTo(Span<byte> dst)
        {
            if (_attrOpen) throw new HlxBuildException("an attribute block is still open");
            for (int i = 0; i < _defined.Count; i++)
                if (!_defined[i]) throw new HlxSsaException($"%{i} is declared but never defined");

            var size = ComputeSize();
            if (dst.Length < size) throw new ArgumentException($"destination is {dst.Length} B, image needs {size} B", nameof(dst));
            var img = dst[..size];
            img.Clear();

            Span<long> sizes = stackalloc long[HlxLayout.SectionCount];
            Span<long> offs = stackalloc long[HlxLayout.SectionCount];
            SectionSizes(sizes);
            long cursor = HlxLayout.HeaderSize + HlxLayout.SectionCount * HlxLayout.SectionEntrySize;
            for (int i = 0; i < sizes.Length; i++)
            {
                offs[i] = HlxLayout.Align(cursor);
                cursor = offs[i] + sizes[i];
            }

            _strtab.Span.CopyTo(img[(int)offs[0]..]);
            WriteDims(img.Slice((int)offs[1], (int)sizes[1]));
            WriteTensors(img.Slice((int)offs[2], (int)sizes[2]));
            _attrs.Span.CopyTo(img[(int)offs[3]..]);
            _consts.Span.CopyTo(img[(int)offs[4]..]);
            WriteOperands(img.Slice((int)offs[5], (int)sizes[5]));
            WriteCode(img.Slice((int)offs[6], (int)sizes[6]));

            Span<uint> counts =
            [
                (uint)_stringCount, (uint)_dims.Count, (uint)_tensors.Count, (uint)_attrBlocks.Count,
                (uint)_constCount, (uint)_operands.Count, (uint)_code.Count,
            ];
            var table = img.Slice(HlxLayout.SectionTableOffset, HlxLayout.SectionCount * HlxLayout.SectionEntrySize);
            for (int i = 0; i < HlxLayout.SectionCount; i++)
            {
                var e = table.Slice(i * HlxLayout.SectionEntrySize, HlxLayout.SectionEntrySize);
                BinaryPrimitives.WriteUInt32LittleEndian(e, (uint)(i + 1));   // SectionKind, in layout order
                BinaryPrimitives.WriteUInt32LittleEndian(e[4..], counts[i]);
                BinaryPrimitives.WriteUInt64LittleEndian(e[8..], (ulong)offs[i]);
                BinaryPrimitives.WriteUInt64LittleEndian(e[16..], (ulong)sizes[i]);
            }

            // header last
            BinaryPrimitives.WriteUInt32LittleEndian(img, HlxFormat.Magic);
            img[4] = HlxFormat.Major;
            img[5] = HlxFormat.Minor;
            BinaryPrimitives.WriteUInt16LittleEndian(img[6..], 0);
            BinaryPrimitives.WriteUInt32LittleEndian(img[8..], HlxLayout.SectionCount);
            BinaryPrimitives.WriteUInt32LittleEndian(img[12..], 0);
            BinaryPrimitives.WriteUInt64LittleEndian(img[16..], HlxLayout.SectionTableOffset);
            BinaryPrimitives.WriteUInt64LittleEndian(img[24..], (ulong)size);

            _frozen = true;
            return size;
        }

        public byte[] ToArray()
        {
            var buf = new byte[ComputeSize()];
            WriteTo(buf);
            return buf;
        }

        private void SectionSizes(Span<long> sizes)
        {
            sizes[0] = _strtab.Count;
            sizes[1] = (long)_dims.Count * 8;
            sizes[2] = (long)_tensors.Count * HlxLayout.TensorEntrySize;
            sizes[3] = _attrs.Count;
            sizes[4] = _consts.Count;
            sizes[5] = (long)_operands.Count * 4;
            sizes[6] = (long)_code.Count * HlxLayout.InstSize;
        }

        private void WriteDims(Span<byte> dst)
        {
            var dims = _dims.Span;
            for (int i = 0; i < dims.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(dst[(i * 8)..], dims[i]);
        }

        private void WriteTensors(Span<byte> dst)
        {
            var ts = _tensors.Span;
            for (int i = 0; i < ts.Length; i++)
            {
                var e = dst.Slice(i * HlxLayout.TensorEntrySize, HlxLayout.TensorEntrySize);
                ref readonly var t = ref ts[i];
                BinaryPrimitives.WriteUInt32LittleEndian(e, t.NameStr);
                e[4] = t.Dtype;
                e[5] = t.Rank;
                e[6] = t.Layout;
                e[7] = t.Role;
                BinaryPrimitives.WriteUInt32LittleEndian(e[8..], t.DimsOff);
                BinaryPrimitives.WriteUInt32LittleEndian(e[12..], t.ConstOff);
                BinaryPrimitives.WriteUInt32LittleEndian(e[16..], t.ConstSize);
                BinaryPrimitives.WriteUInt32LittleEndian(e[20..], t.AliasOf);
            }
        }

        private void WriteOperands(Span<byte> dst)
        {
            var ops = _operands.Span;
            for (int i = 0; i < ops.Length; i++) BinaryPrimitives.WriteUInt32LittleEndian(dst[(i * 4)..], ops[i]);
        }

        private void WriteCode(Span<byte> dst)
        {
            var code = _code.Span;
            for (int i = 0; i < code.Length; i++)
            {
                var e = dst.Slice(i * HlxLayout.InstSize, HlxLayout.InstSize);
                ref readonly var c = ref code[i];
                BinaryPrimitives.WriteUInt32LittleEndian(e, c.Opcode);
                BinaryPrimitives.WriteUInt32LittleEndian(e[4..], c.OperandOff);
                BinaryPrimitives.WriteUInt16LittleEndian(e[8..], c.NIn);
                e[10] = c.NOut;
                e[11] = c.Flags;
                BinaryPrimitives.WriteUInt32LittleEndian(e[12..], c.AttrOff);
            }
        }

        // ── helpers ────────────────────────────────────────────────

        private ref TensorEntry TensorRef(uint id)
        {
            if (id >= (uint)_tensors.Count) throw new HlxBuildException($"%{id} was never declared");
            return ref _tensors[(int)id];
        }

        private long Numel(in TensorEntry t)
        {
            long n = 1;
            var dims = _dims.Span.Slice((int)t.DimsOff, t.Rank);
            for (int i = 0; i < dims.Length; i++) n = checked(n * dims[i]);
            return n;
        }

        private static void PadTo8(GrowableBuffer<byte> buf)
        {
            var pad = HlxLayout.Align(buf.Count) - buf.Count;
            if (pad > 0) buf.Reserve(pad);
        }

        private static string Bound(int max) => max == OpSchema.Variadic ? "n" : max.ToString();

        private void ThrowIfFrozen()
        {
            if (_frozen) throw new HlxBuildException("the builder is frozen: WriteTo has already run");
        }
    }

    /// <summary>
    /// Writes one keyed TLV attribute block. Record layout: <c>u16 key, u8 type, u8 n, u32 pad</c>, then the payload padded to 8 B.
    /// Scalars (int, bool, dtype) and list elements are i64. Floats are f64. A string payload is n utf8 bytes.
    /// </summary>
    public readonly ref struct AttrWriter
    {
        private readonly HlxBuilder _b;
        private readonly int _start;

        internal AttrWriter(HlxBuilder b, int start)
        {
            _b = b;
            _start = start;
        }

        public AttrWriter Int(ushort key, long v)
        {
            Span<byte> p = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(p, v);
            _b.WriteAttr(_start, key, AttrType.Int, 1, p);
            return this;
        }

        public AttrWriter Bool(ushort key, bool v)
        {
            Span<byte> p = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(p, v ? 1 : 0);
            _b.WriteAttr(_start, key, AttrType.Bool, 1, p);
            return this;
        }

        public AttrWriter Dtype(ushort key, byte dtype)
        {
            Span<byte> p = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(p, dtype);
            _b.WriteAttr(_start, key, AttrType.Dtype, 1, p);
            return this;
        }

        public AttrWriter Float(ushort key, double v)
        {
            Span<byte> p = stackalloc byte[8];
            BinaryPrimitives.WriteDoubleLittleEndian(p, v);
            _b.WriteAttr(_start, key, AttrType.Float, 1, p);
            return this;
        }

        public AttrWriter Ints(ushort key, ReadOnlySpan<long> v)
        {
            if (v.Length > byte.MaxValue) throw new HlxBuildException($"attr {key}: {v.Length} elements exceeds 255");
            Span<byte> p = stackalloc byte[v.Length * 8];
            for (int i = 0; i < v.Length; i++) BinaryPrimitives.WriteInt64LittleEndian(p[(i * 8)..], v[i]);
            _b.WriteAttr(_start, key, AttrType.Ints, v.Length, p);
            return this;
        }

        public AttrWriter Floats(ushort key, ReadOnlySpan<double> v)
        {
            if (v.Length > byte.MaxValue) throw new HlxBuildException($"attr {key}: {v.Length} elements exceeds 255");
            Span<byte> p = stackalloc byte[v.Length * 8];
            for (int i = 0; i < v.Length; i++) BinaryPrimitives.WriteDoubleLittleEndian(p[(i * 8)..], v[i]);
            _b.WriteAttr(_start, key, AttrType.Floats, v.Length, p);
            return this;
        }

        public AttrWriter String(ushort key, ReadOnlySpan<char> v)
        {
            var n = Encoding.UTF8.GetByteCount(v);
            if (n > byte.MaxValue) throw new HlxBuildException($"attr {key}: string is {n} B, max 255");
            Span<byte> p = stackalloc byte[n];
            Encoding.UTF8.GetBytes(v, p);
            _b.WriteAttr(_start, key, AttrType.String, n, p);
            return this;
        }

        /// <summary>A scalar record with a raw i64 payload, e.g. a bool of 2. Lets the assembler reproduce any verified image.</summary>
        internal AttrWriter RawScalar(ushort key, AttrType type, long bits)
        {
            Span<byte> p = stackalloc byte[8];
            BinaryPrimitives.WriteInt64LittleEndian(p, bits);
            _b.WriteAttr(_start, key, type, 1, p);
            return this;
        }

        /// <summary>Closes the block and returns its offset, which is passed to Emit as attrOff.</summary>
        public uint End() => _b.EndAttrs(_start);
    }
}
