using System.Globalization;
using System.Text;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>A syntax or semantic error in assembler text. <see cref="Line"/> is 1-based.</summary>
    public sealed class HlxAsmException(int line, string message) : Exception($"line {line}: {message}")
    {
        public int Line { get; } = line;
    }

    /// <summary>
    /// Reads the <see cref="HlxDisassembler"/> text form back into an image through <see cref="HlxBuilder"/>.
    /// Tensors are declared in listing order, consts attached in listing order and instructions emitted in order with
    /// one attribute block each, so any image whose pools are in that order (everything <see cref="HlxBuilder"/> writes
    /// when names, consts and attribute blocks are added in sequence) reassembles byte for byte.
    /// Builder errors (SSA, arity, const size) are reported as <see cref="HlxAsmException"/> on the offending line.
    /// </summary>
    public static class HlxAssembler
    {
        public static byte[] Assemble(string text)
        {
            var b = new HlxBuilder();
            var lines = text.Replace("\r\n", "\n").Split('\n');
            var section = "";
            int expected = -1, seen = 0;
            var dims = new List<long>();

            void CloseSection(int line)
            {
                if (expected >= 0 && seen != expected)
                    throw new HlxAsmException(line, $"'{section}' declares {expected} entries, found {seen}");
            }

            for (int i = 0; i < lines.Length; i++)
            {
                int ln = i + 1;
                var lx = new Lexer(lines[i], ln);
                if (lx.AtEnd) continue;

                try
                {
                    if (!lines[i].StartsWith(' ') && !lines[i].StartsWith('\t'))
                    {
                        var head = lx.Word();
                        if (head is not ("tensors" or "consts" or "code")) throw lx.Error($"unknown section '{head}'");
                        CloseSection(ln);
                        section = head;
                        expected = checked((int)lx.Int());
                        seen = 0;
                        lx.End();
                        continue;
                    }

                    seen++;
                    switch (section)
                    {
                        case "tensors": Tensor(b, ref lx, dims, seen - 1); break;
                        case "consts": Const(b, ref lx); break;
                        case "code": Instruction(b, ref lx); break;
                        default: throw lx.Error("entry before any section");
                    }
                }
                catch (HlxBuildException e)
                {
                    throw new HlxAsmException(ln, e.Message);
                }
                catch (OverflowException)
                {
                    throw new HlxAsmException(ln, "number out of range");
                }
            }
            CloseSection(lines.Length);
            return b.ToArray();
        }

        // %id role dtype[dims] ("name")? (alias=%n)? (layout=n)?
        private static void Tensor(HlxBuilder b, ref Lexer lx, List<long> dims, int expectedId)
        {
            var id = lx.Ref();
            if (id != expectedId) throw lx.Error($"tensors must be listed in id order: expected %{expectedId}, got %{id}");
            var role = ParseRole(ref lx, lx.Word());
            var dtype = ParseType(ref lx, dims);

            string name = "";
            uint? alias = null;
            byte layout = 0;
            if (lx.Peek('"')) name = lx.Str();
            while (!lx.AtEnd)
            {
                var key = lx.Word();
                lx.Expect('=');
                switch (key)
                {
                    case "alias": alias = lx.Ref(); break;
                    case "layout": layout = checked((byte)lx.Int()); break;
                    default: throw lx.Error($"unknown tensor field '{key}'");
                }
            }

            b.AddTensor(new TensorDesc(name, dtype, dims.ToArray(), (TensorRole)role) { AliasOf = alias, Layout = layout });
        }

        // %id = hex:<bytes>
        private static void Const(HlxBuilder b, ref Lexer lx)
        {
            var id = lx.Ref();
            lx.Expect('=');
            if (lx.Word() != "hex") throw lx.Error("expected hex:<bytes>");
            lx.Expect(':');
            var hex = lx.AtEnd ? "" : lx.Word();
            lx.End();
            byte[] data;
            try { data = Convert.FromHexString(hex); }
            catch (FormatException) { throw lx.Error("const data is not an even run of hex digits"); }
            b.AddConst(id, data);
        }

        // (%o(:type)?, ...) = )? opname (%in, ...)? ({key=value, ...})?
        private static void Instruction(HlxBuilder b, ref Lexer lx)
        {
            var outs = new List<uint>();
            if (lx.Peek('%'))
            {
                do
                {
                    outs.Add(lx.Ref());
                    if (lx.Accept(':')) ParseType(ref lx, null); // annotation only
                } while (lx.Accept(','));
                lx.Expect('=');
            }

            OpCode op;
            var opName = lx.Word();
            if (opName == "op")
            {
                lx.Expect('(');
                op = HlxDisassembler.ToOpCode(checked((uint)lx.Int()));
                lx.Expect(')');
            }
            else if (!OpCodeRegistry.OpcodeRegistry.TryGetValue(opName, out op)) throw lx.Error($"unknown op '{opName}'");

            var ins = new List<uint>();
            if (lx.Peek('%'))
                do ins.Add(lx.Ref()); while (lx.Accept(','));

            var attrOff = HlxLayout.None;
            if (lx.Accept('{'))
            {
                HlxBuilder.TryGetSchema(op, out var schema);
                var w = b.BeginAttrs();
                try
                {
                    if (!lx.Accept('}'))
                    {
                        do Attr(ref lx, ref w, schema); while (lx.Accept(','));
                        lx.Expect('}');
                    }
                }
                finally
                {
                    attrOff = w.End(); // always close, so a syntax error never leaves the builder mid-block
                }
            }
            lx.End();
            b.Emit(op, outs.ToArray(), ins.ToArray(), attrOff);
        }

        private static void Attr(ref Lexer lx, ref AttrWriter w, OpSchema? schema)
        {
            ushort key;
            if (lx.Accept('#')) key = checked((ushort)lx.Int());
            else
            {
                var name = lx.Word();
                key = 0;
                bool found = false;
                if (schema is not null)
                    foreach (var a in schema.Attrs)
                        if (a.Name == name) { key = a.Key; found = true; break; }
                if (!found) throw lx.Error($"'{name}' is not an attribute of {schema?.Name ?? "this op"}");
            }
            lx.Expect('=');

            if (lx.Peek('"')) { w = w.String(key, lx.Str()); return; }
            if (lx.Accept('['))
            {
                var ints = new List<long>();
                var floats = new List<double>();
                bool isFloat = false;
                do
                {
                    var (iv, fv, f) = Number(ref lx);
                    if (ints.Count + floats.Count > 0 && f != isFloat) throw lx.Error("a list mixes ints and floats");
                    isFloat = f;
                    if (f) floats.Add(fv); else ints.Add(iv);
                } while (lx.Accept(','));
                lx.Expect(']');
                w = isFloat ? w.Floats(key, floats.ToArray()) : w.Ints(key, ints.ToArray());
                return;
            }

            if (lx.PeekWordStart())
            {
                var word = lx.PeekWord();
                switch (word)
                {
                    case "true": lx.Word(); w = w.Bool(key, true); return;
                    case "false": lx.Word(); w = w.Bool(key, false); return;
                    case "ints": lx.Word(); lx.Expect('['); lx.Expect(']'); w = w.Ints(key, []); return;
                    case "floats": lx.Word(); lx.Expect('['); lx.Expect(']'); w = w.Floats(key, []); return;
                    case "bool": lx.Word(); w = w.RawScalar(key, AttrType.Bool, Paren(ref lx)); return;
                    case "dtype": lx.Word(); w = w.RawScalar(key, AttrType.Dtype, Paren(ref lx)); return;
                    case "f64":
                        lx.Word();
                        w = w.Float(key, BitConverter.Int64BitsToDouble(Paren(ref lx)));
                        return;
                }
                if (DtypeRegistry.DTypeRegistry.TryGetValue(word, out var dt)) { lx.Word(); w = w.Dtype(key, dt); return; }
            }

            var (i, d, isF) = Number(ref lx);
            w = isF ? w.Float(key, d) : w.Int(key, i);
        }

        private static long Paren(ref Lexer lx)
        {
            lx.Expect('(');
            var v = lx.Int();
            lx.Expect(')');
            return v;
        }

        /// <summary>An int, a float (has '.', 'e' or 'E') or <c>f64(bits)</c>.</summary>
        private static (long I, double F, bool IsFloat) Number(ref Lexer lx)
        {
            if (lx.PeekWordStart() && lx.PeekWord() == "f64")
            {
                lx.Word();
                return (0, BitConverter.Int64BitsToDouble(Paren(ref lx)), true);
            }
            var s = lx.Word();
            if (s.AsSpan().IndexOfAny(".eE") >= 0 && !s.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
            {
                if (!double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var d)) throw lx.Error($"bad float '{s}'");
                return (0, d, true);
            }
            return (Lexer.ParseInt(s, ref lx), 0, false);
        }

        private static byte ParseRole(ref Lexer lx, string word) => word switch
        {
            "input" => (byte)TensorRole.Input,
            "param" => (byte)TensorRole.Param,
            "const" => (byte)TensorRole.Const,
            "temp" => (byte)TensorRole.Temp,
            "output" => (byte)TensorRole.Output,
            "grad" => (byte)TensorRole.Grad,
            "role" => checked((byte)Paren(ref lx)),
            _ => throw lx.Error($"unknown role '{word}'"),
        };

        /// <summary><c>dtype[d0,d1,...]</c>; fills <paramref name="dims"/> when given.</summary>
        private static byte ParseType(ref Lexer lx, List<long>? dims)
        {
            var word = lx.Word();
            byte dtype;
            if (word == "dtype") dtype = checked((byte)Paren(ref lx));
            else if (!DtypeRegistry.DTypeRegistry.TryGetValue(word, out dtype)) throw lx.Error($"unknown dtype '{word}'");

            dims?.Clear();
            lx.Expect('[');
            if (!lx.Accept(']'))
            {
                do
                {
                    var d = lx.Int();
                    dims?.Add(d);
                } while (lx.Accept(','));
                lx.Expect(']');
            }
            return dtype;
        }

        /// <summary>Tokenizer over one line. Words are runs of <c>[A-Za-z0-9_.+-]</c>; <c>;</c> starts a comment.</summary>
        private ref struct Lexer(string line, int lineNo)
        {
            private readonly string _s = line;
            private readonly int _line = lineNo;
            private int _p;

            private static bool IsWord(char c) => char.IsAsciiLetterOrDigit(c) || c is '_' or '.' or '+' or '-';

            private void SkipSpace()
            {
                while (_p < _s.Length && (_s[_p] == ' ' || _s[_p] == '\t')) _p++;
                if (_p < _s.Length && _s[_p] == ';') _p = _s.Length;
            }

            public bool AtEnd { get { SkipSpace(); return _p >= _s.Length; } }

            public HlxAsmException Error(string message) => new(_line, message);

            public bool Peek(char c) { SkipSpace(); return _p < _s.Length && _s[_p] == c; }

            public bool Accept(char c)
            {
                if (!Peek(c)) return false;
                _p++;
                return true;
            }

            public void Expect(char c)
            {
                if (!Accept(c)) throw Error($"expected '{c}'{Found()}");
            }

            public void End()
            {
                if (!AtEnd) throw Error($"unexpected '{_s[_p..]}'");
            }

            private string Found() => _p < _s.Length ? $", found '{_s[_p]}'" : ", found end of line";

            public bool PeekWordStart() { SkipSpace(); return _p < _s.Length && IsWord(_s[_p]); }

            public string PeekWord()
            {
                SkipSpace();
                int e = _p;
                while (e < _s.Length && IsWord(_s[e])) e++;
                return _s[_p..e];
            }

            public string Word()
            {
                var w = PeekWord();
                if (w.Length == 0) throw Error($"expected a word{Found()}");
                _p += w.Length;
                return w;
            }

            public long Int() => ParseInt(Word(), ref this);

            /// <summary>Decimal (signed) or <c>0x</c> hex, the latter read as the raw 64-bit pattern.</summary>
            public static long ParseInt(string s, ref Lexer lx)
            {
                if (s.StartsWith("0x", StringComparison.OrdinalIgnoreCase))
                {
                    if (ulong.TryParse(s.AsSpan(2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var u))
                        return unchecked((long)u);
                }
                else if (long.TryParse(s, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var l))
                {
                    return l;
                }
                throw lx.Error($"bad integer '{s}'");
            }

            public uint Ref()
            {
                Expect('%');
                var v = Int();
                if (v < 0 || v > uint.MaxValue) throw Error($"bad tensor id %{v}");
                return (uint)v;
            }

            public string Str()
            {
                Expect('"');
                var sb = new StringBuilder();
                while (true)
                {
                    if (_p >= _s.Length) throw Error("unterminated string");
                    var c = _s[_p++];
                    if (c == '"') return sb.ToString();
                    if (c != '\\') { sb.Append(c); continue; }
                    if (_p >= _s.Length) throw Error("unterminated escape");
                    var e = _s[_p++];
                    switch (e)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                            if (_p + 4 > _s.Length || !ushort.TryParse(_s.AsSpan(_p, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out var cp))
                                throw Error("bad \\u escape");
                            sb.Append((char)cp);
                            _p += 4;
                            break;
                        default: throw Error($"unknown escape '\\{e}'");
                    }
                }
            }
        }
    }
}
