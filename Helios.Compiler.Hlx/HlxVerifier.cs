using System.Buffers.Binary;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>
    /// Reference verifier for .hlx v2.1 images. It never throws on malformed input: every problem becomes an
    /// H-0700 diagnostic. The C++ loader must accept exactly the images this verifier accepts.
    /// </summary>
    public static class HlxVerifier
    {
        public static List<HlxDiagnostic> Verify(ReadOnlySpan<byte> image)
        {
            var diags = new List<HlxDiagnostic>();
            if (!HlxReader.TryOpen(image, out var r, out var error))
            {
                diags.Add(error);
                return diags; // nothing else can be trusted
            }

            var numel = new long[r.TensorCount]; // -1 = unknown (bad dims)
            VerifyTensors(r, numel, diags);
            VerifyCode(r, diags);
            return diags;
        }

        public static bool IsValid(ReadOnlySpan<byte> image) => Verify(image).Count == 0;

        // ── tensors ────────────────────────────────────────────────

        private static void VerifyTensors(HlxReader r, long[] numel, List<HlxDiagnostic> diags)
        {
            for (int id = 0; id < r.TensorCount; id++)
            {
                var t = r.Tensor((uint)id);
                var dtypeOk = DtypeInfo.IsKnown(t.Dtype);
                if (!dtypeOk) diags.Add(new("H-0700-0020", $"dtype 0x{t.Dtype:X2}", Tensor: id));
                if (t.Role > (byte)TensorRole.Grad) diags.Add(new("H-0700-0024", $"role {t.Role}", Tensor: id));

                numel[id] = -1;
                if ((long)t.DimsOff + t.Rank > r.DimCount)
                {
                    diags.Add(new("H-0700-0021", $"dims [{t.DimsOff}, +{t.Rank}) of {r.DimCount}", Tensor: id));
                }
                else
                {
                    long n = 1;
                    bool ok = true;
                    for (int d = 0; d < t.Rank; d++)
                    {
                        var v = r.Dim((int)t.DimsOff + d);
                        if (v < 0)
                        {
                            diags.Add(new("H-0700-0022", $"dim {d} = {v}", Tensor: id));
                            ok = false;
                            break;
                        }
                        try { n = checked(n * v); }
                        catch (OverflowException)
                        {
                            diags.Add(new("H-0700-0021", "numel overflows i64", Tensor: id));
                            ok = false;
                            break;
                        }
                    }
                    if (ok) numel[id] = n;
                }

                if (t.NameStr != HlxLayout.None && !IsValidString(r, t.NameStr))
                    diags.Add(new("H-0700-0023", $"name_str {t.NameStr}", Tensor: id));

                if (t.AliasOf != HlxLayout.None)
                {
                    if (t.AliasOf >= (uint)id)
                    {
                        diags.Add(new("H-0700-0025", $"alias_of %{t.AliasOf}", Tensor: id));
                    }
                    else
                    {
                        var a = r.Tensor(t.AliasOf);
                        if (a.Dtype != t.Dtype || numel[t.AliasOf] != numel[id] || numel[id] < 0)
                            diags.Add(new("H-0700-0026", $"alias_of %{t.AliasOf}", Tensor: id));
                    }
                }

                if (t.ConstOff == HlxLayout.None)
                {
                    if (t.ConstSize != 0) diags.Add(new("H-0700-0029", $"const_size {t.ConstSize}", Tensor: id));
                }
                else if ((ulong)t.ConstOff + t.ConstSize > (ulong)r.Consts.Length)
                {
                    diags.Add(new("H-0700-0027", $"[{t.ConstOff}, +{t.ConstSize}) of {r.Consts.Length} B", Tensor: id));
                }
                else if (dtypeOk && numel[id] >= 0 && numel[id] * DtypeInfo.SizeOf(t.Dtype) != t.ConstSize)
                {
                    diags.Add(new("H-0700-0028", $"const_size {t.ConstSize}, expected {numel[id] * DtypeInfo.SizeOf(t.Dtype)}", Tensor: id));
                }
            }
        }

        private static bool IsValidString(HlxReader r, uint off)
        {
            if ((ulong)off + 4 > (ulong)r.StrTab.Length) return false;
            var len = BinaryPrimitives.ReadUInt32LittleEndian(r.StrTab[(int)off..]);
            return (ulong)off + 4 + len <= (ulong)r.StrTab.Length;
        }

        // ── code ───────────────────────────────────────────────────

        private static void VerifyCode(HlxReader r, List<HlxDiagnostic> diags)
        {
            var defined = new bool[r.TensorCount];
            for (int i = 0; i < r.InstructionCount; i++)
            {
                var inst = r.Instruction(i);
                if ((inst.Opcode & 0xFF) != 0)
                {
                    diags.Add(new("H-0700-0041", $"opcode 0x{inst.Opcode:X8}", Instruction: i));
                    continue;
                }
                var op = new OpCode((byte)(inst.Opcode >> 24), (byte)(inst.Opcode >> 16), (byte)(inst.Opcode >> 8));
                if (!HlxBuilder.TryGetSchema(op, out var s))
                {
                    diags.Add(new("H-0700-0040", $"opcode {op}", Instruction: i));
                    continue;
                }
                if (inst.Flags != 0) diags.Add(new("H-0700-0046", $"{s.Name}: flags 0x{inst.Flags:X2}", Instruction: i));

                if ((long)inst.OperandOff + inst.NOut + inst.NIn > r.OperandCount)
                {
                    diags.Add(new("H-0700-0042", $"{s.Name}: [{inst.OperandOff}, +{inst.NOut + inst.NIn}) of {r.OperandCount}", Instruction: i));
                    continue;
                }
                if (inst.NIn < s.MinInputs || inst.NIn > s.MaxInputs)
                    diags.Add(new("H-0700-0044", $"{s.Name}: {inst.NIn} inputs", Instruction: i));
                if (inst.NOut < s.MinOutputs || inst.NOut > s.MaxOutputs)
                    diags.Add(new("H-0700-0045", $"{s.Name}: {inst.NOut} outputs", Instruction: i));

                // strict SSA in CODE order: inputs first (an instruction cannot read its own outputs)
                for (int k = 0; k < inst.NIn; k++)
                {
                    var id = r.Input(inst, k);
                    if (id >= (uint)r.TensorCount) diags.Add(new("H-0700-0043", $"{s.Name}: input %{id}", Instruction: i));
                    else if (!defined[id]) diags.Add(new("H-0700-0061", $"{s.Name}: input %{id}", Instruction: i, Tensor: (int)id));
                }
                for (int k = 0; k < inst.NOut; k++)
                {
                    var id = r.Output(inst, k);
                    if (id >= (uint)r.TensorCount) diags.Add(new("H-0700-0043", $"{s.Name}: output %{id}", Instruction: i));
                    else if (defined[id]) diags.Add(new("H-0700-0060", $"{s.Name}: output %{id}", Instruction: i, Tensor: (int)id));
                    else defined[id] = true;
                }

                VerifyAttrs(r, inst.AttrOff, s, i, diags);
            }

            for (int id = 0; id < defined.Length; id++)
                if (!defined[id]) diags.Add(new("H-0700-0062", $"%{id}", Tensor: id));
        }

        // ── attributes ─────────────────────────────────────────────

        private static void VerifyAttrs(HlxReader r, uint off, OpSchema s, int inst, List<HlxDiagnostic> diags)
        {
            Span<bool> seen = s.Attrs.Length <= 64 ? stackalloc bool[s.Attrs.Length] : new bool[s.Attrs.Length];

            if (off != HlxLayout.None)
            {
                var attrs = r.Attrs;
                if (off % HlxLayout.Alignment != 0 || (ulong)off + 8 > (ulong)attrs.Length)
                {
                    diags.Add(new("H-0700-0047", $"{s.Name}: attr_off {off}", Instruction: inst));
                    return;
                }

                var count = BinaryPrimitives.ReadUInt16LittleEndian(attrs[(int)off..]);
                long pos = off + 8;
                Span<ushort> keys = count <= 64 ? stackalloc ushort[count] : new ushort[count];
                for (int k = 0; k < count; k++)
                {
                    if (pos + 8 > attrs.Length)
                    {
                        diags.Add(new("H-0700-0047", $"{s.Name}: record {k} header past ATTRS", Instruction: inst));
                        return;
                    }
                    var h = attrs.Slice((int)pos, 8);
                    var key = BinaryPrimitives.ReadUInt16LittleEndian(h);
                    var typeByte = h[2];
                    var n = h[3];
                    if (typeByte is < (byte)AttrType.Int or > (byte)AttrType.Dtype)
                    {
                        diags.Add(new("H-0700-0047", $"{s.Name}: record {k} type {typeByte}", Instruction: inst));
                        return;
                    }
                    var type = (AttrType)typeByte;
                    var payload = HlxBuilder.PayloadSize(type, n);
                    if (pos + 8 + payload > attrs.Length)
                    {
                        diags.Add(new("H-0700-0047", $"{s.Name}: record {k} payload past ATTRS", Instruction: inst));
                        return;
                    }
                    pos += 8 + payload;

                    bool dup = false;
                    for (int j = 0; j < k; j++) dup |= keys[j] == key;
                    keys[k] = key;
                    if (dup)
                    {
                        diags.Add(new("H-0700-0051", $"{s.Name}: key {key}", Instruction: inst));
                        continue;
                    }

                    int spec = -1;
                    for (int j = 0; j < s.Attrs.Length; j++)
                        if (s.Attrs[j].Key == key) { spec = j; break; }
                    if (spec < 0)
                    {
                        diags.Add(new("H-0700-0050", $"{s.Name}: key {key}", Instruction: inst));
                        continue;
                    }

                    var a = s.Attrs[spec];
                    seen[spec] = true;
                    var scalar = type is AttrType.Int or AttrType.Float or AttrType.Bool or AttrType.Dtype;
                    if (type != a.Type || (scalar && n != 1))
                        diags.Add(new("H-0700-0049", $"{s.Name}.{a.Name}: got {type} x{n}, schema {a.Type}", Instruction: inst));
                }
            }

            for (int j = 0; j < s.Attrs.Length; j++)
                if (s.Attrs[j].Required && !seen[j])
                    diags.Add(new("H-0700-0048", $"{s.Name}.{s.Attrs[j].Name}", Instruction: inst));
        }
    }
}
