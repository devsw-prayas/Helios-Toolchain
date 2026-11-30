using System.Collections.Frozen;
using System.Globalization;
using System.Text;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>
    /// Stable text form of a .hlx image, readable back by <see cref="HlxAssembler"/>. The image is verified first; an
    /// invalid image yields its verifier diagnostics as <c>; error</c> lines and no listing, and never throws.
    /// <code>
    /// ; helios-dlx hlx 2.1
    /// tensors 3
    ///   %0 input float32[4,64] "x"
    ///   %1 param float32[32,64] "w"
    ///   %2 temp float32[4,32] "y"
    /// consts 0
    /// code 3
    ///   %0:float32[4,64] = input
    ///   %1:float32[32,64] = param
    ///   %2:float32[4,32] = matmul %0, %1 {transpose_b=true}
    /// </code>
    /// Tensors list their role, dtype, dims, optional name, <c>alias=%n</c> and <c>layout=n</c>. Const data is listed in
    /// pool order as <c>hex:</c> bytes. Output types in <c>code</c> are annotations; the tensor table is authoritative.
    /// Attribute keys print under their schema name (<c>#key</c> when the op's schema has none). Value forms:
    /// <c>12</c> int, <c>1.5</c> float, <c>true</c> bool, <c>float32</c> dtype, <c>"s"</c> string,
    /// <c>[1, 2]</c> ints, <c>[1.0, 2.0]</c> floats, <c>ints[]</c>/<c>floats[]</c> empty lists, and
    /// <c>bool(n)</c>, <c>dtype(n)</c>, <c>f64(0x…)</c> for values with no plain spelling (non-0/1 bools, unknown dtype
    /// ids, NaN and infinities), so every value round-trips bit for bit.
    /// </summary>
    public static class HlxDisassembler
    {
        public const string Banner = "; helios-dlx hlx";

        private static readonly FrozenDictionary<uint, string> OpNames = BuildOpNames();
        private static readonly string?[] DtypeNames = BuildDtypeNames();

        private static FrozenDictionary<uint, string> BuildOpNames()
        {
            var d = new Dictionary<uint, string>();
            foreach (var (name, op) in OpCodeRegistry.OpcodeRegistry) d.TryAdd(op.Value, name);
            return d.ToFrozenDictionary();
        }

        private static string?[] BuildDtypeNames()
        {
            var names = new string?[256];
            foreach (var (name, id) in DtypeRegistry.DTypeRegistry) names[id] = name;
            return names;
        }

        internal static string? DtypeName(byte id) => DtypeNames[id];

        internal static string? OpName(uint opcode) => OpNames.TryGetValue(opcode, out var n) ? n : null;

        internal static string RoleName(byte role) => role switch
        {
            (byte)TensorRole.Input => "input",
            (byte)TensorRole.Param => "param",
            (byte)TensorRole.Const => "const",
            (byte)TensorRole.Temp => "temp",
            (byte)TensorRole.Output => "output",
            (byte)TensorRole.Grad => "grad",
            _ => "role(" + role.ToString(CultureInfo.InvariantCulture) + ")",
        };

        /// <summary>Disassembles a verified image. On verifier errors returns false and a text of <c>; error</c> lines.</summary>
        public static bool TryDisassemble(ReadOnlySpan<byte> image, out string text)
        {
            var diags = HlxVerifier.Verify(image);
            if (diags.Count > 0)
            {
                var sb = new StringBuilder();
                sb.Append(Banner).Append(": invalid image\n");
                foreach (var d in diags) sb.Append("; error ").Append(d.ToString()).Append('\n');
                text = sb.ToString();
                return false;
            }

            HlxReader.TryOpen(image, out var r, out _);
            text = Disassemble(r);
            return true;
        }

        /// <summary>Disassembles an image. Throws <see cref="InvalidDataException"/> when it does not verify.</summary>
        public static string Disassemble(ReadOnlySpan<byte> image) =>
            TryDisassemble(image, out var text) ? text : throw new InvalidDataException(text);

        private static string Disassemble(HlxReader r)
        {
            var sb = new StringBuilder();
            sb.Append(Banner).Append(' ').Append(r.Major).Append('.').Append(r.Minor).Append('\n');

            sb.Append("tensors ").Append(r.TensorCount).Append('\n');
            for (uint id = 0; id < r.TensorCount; id++)
            {
                var t = r.Tensor(id);
                sb.Append("  %").Append(id).Append(' ').Append(RoleName(t.Role)).Append(' ');
                AppendType(sb, r, t);
                if (t.NameStr != HlxLayout.None)
                {
                    sb.Append(' ');
                    AppendQuoted(sb, r.String(t.NameStr));
                }
                if (t.AliasOf != HlxLayout.None) sb.Append(" alias=%").Append(t.AliasOf);
                if (t.Layout != 0) sb.Append(" layout=").Append(t.Layout);
                sb.Append('\n');
            }

            // consts in pool order, so reassembly lays CONSTS out identically
            var byOffset = new List<(uint Off, uint Id)>(r.ConstCount);
            for (uint id = 0; id < r.TensorCount; id++)
            {
                var off = r.Tensor(id).ConstOff;
                if (off != HlxLayout.None) byOffset.Add((off, id));
            }
            byOffset.Sort();
            sb.Append("consts ").Append(byOffset.Count).Append('\n');
            foreach (var (_, id) in byOffset)
            {
                sb.Append("  %").Append(id).Append(" = ");
                var data = r.ConstData(r.Tensor(id));
                sb.Append("hex:").Append(Convert.ToHexString(data).ToLowerInvariant());
                sb.Append('\n');
            }

            sb.Append("code ").Append(r.InstructionCount).Append('\n');
            for (int i = 0; i < r.InstructionCount; i++)
            {
                var inst = r.Instruction(i);
                sb.Append("  ");
                for (int k = 0; k < inst.NOut; k++)
                {
                    if (k > 0) sb.Append(", ");
                    var id = r.Output(inst, k);
                    sb.Append('%').Append(id).Append(':');
                    AppendType(sb, r, r.Tensor(id));
                }
                if (inst.NOut > 0) sb.Append(" = ");

                var name = OpName(inst.Opcode);
                if (name is not null) sb.Append(name);
                else sb.Append("op(0x").Append(inst.Opcode.ToString("x8", CultureInfo.InvariantCulture)).Append(')');

                for (int k = 0; k < inst.NIn; k++)
                    sb.Append(k == 0 ? " %" : ", %").Append(r.Input(inst, k));

                if (inst.AttrOff != HlxLayout.None)
                {
                    HlxBuilder.TryGetSchema(ToOpCode(inst.Opcode), out var schema);
                    sb.Append(" {");
                    bool first = true;
                    foreach (var rec in r.AttrBlock(inst.AttrOff))
                    {
                        if (!first) sb.Append(", ");
                        first = false;
                        AppendKey(sb, schema, rec.Key);
                        sb.Append('=');
                        AppendValue(sb, rec);
                    }
                    sb.Append('}');
                }
                sb.Append('\n');
            }
            return sb.ToString();
        }

        internal static OpCode ToOpCode(uint v) => new((byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8));

        private static void AppendType(StringBuilder sb, HlxReader r, in TensorEntry t)
        {
            var dt = DtypeName(t.Dtype);
            if (dt is not null) sb.Append(dt);
            else sb.Append("dtype(").Append(t.Dtype).Append(')');
            sb.Append('[');
            for (int k = 0; k < t.Rank; k++)
            {
                if (k > 0) sb.Append(',');
                sb.Append(r.Dim((int)t.DimsOff + k).ToString(CultureInfo.InvariantCulture));
            }
            sb.Append(']');
        }

        private static void AppendKey(StringBuilder sb, OpSchema? schema, ushort key)
        {
            if (schema is not null)
                foreach (var a in schema.Attrs)
                    if (a.Key == key) { sb.Append(a.Name); return; }
            sb.Append('#').Append(key);
        }

        private static void AppendValue(StringBuilder sb, AttrRecord rec)
        {
            switch (rec.Type)
            {
                case AttrType.Int:
                    sb.Append(rec.Int().ToString(CultureInfo.InvariantCulture));
                    break;
                case AttrType.Bool:
                    var b = rec.Int();
                    if (b is 0 or 1) sb.Append(b == 1 ? "true" : "false");
                    else sb.Append("bool(").Append(b.ToString(CultureInfo.InvariantCulture)).Append(')');
                    break;
                case AttrType.Dtype:
                    var d = rec.Int();
                    var dn = d is >= 0 and <= 255 ? DtypeName((byte)d) : null;
                    if (dn is not null) sb.Append(dn);
                    else sb.Append("dtype(").Append(d.ToString(CultureInfo.InvariantCulture)).Append(')');
                    break;
                case AttrType.Float:
                    AppendFloat(sb, rec.Float());
                    break;
                case AttrType.String:
                    AppendQuoted(sb, rec.Str());
                    break;
                case AttrType.Ints:
                    if (rec.N == 0) { sb.Append("ints[]"); break; }
                    sb.Append('[');
                    for (int k = 0; k < rec.N; k++)
                        sb.Append(k == 0 ? "" : ", ").Append(rec.Int(k).ToString(CultureInfo.InvariantCulture));
                    sb.Append(']');
                    break;
                case AttrType.Floats:
                    if (rec.N == 0) { sb.Append("floats[]"); break; }
                    sb.Append('[');
                    for (int k = 0; k < rec.N; k++)
                    {
                        if (k > 0) sb.Append(", ");
                        AppendFloat(sb, rec.Float(k));
                    }
                    sb.Append(']');
                    break;
                default:
                    throw new InvalidDataException($"attr type {(byte)rec.Type}"); // the verifier rejects unknown types
            }
        }

        /// <summary>Shortest round-trip spelling that always reads back as a float (has '.', 'E' or is f64(bits)).</summary>
        private static void AppendFloat(StringBuilder sb, double v)
        {
            if (!double.IsFinite(v))
            {
                sb.Append("f64(0x").Append(BitConverter.DoubleToInt64Bits(v).ToString("x16", CultureInfo.InvariantCulture)).Append(')');
                return;
            }
            var s = v.ToString("R", CultureInfo.InvariantCulture);
            sb.Append(s);
            if (s.IndexOfAny(['.', 'E']) < 0) sb.Append(".0");
        }

        internal static void AppendQuoted(StringBuilder sb, string s)
        {
            sb.Append('"');
            foreach (var c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20 || c == 0x7f) sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
        }
    }
}
