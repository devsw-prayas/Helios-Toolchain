using System.Buffers.Binary;
using static Helios.Compiler.Hlx.Tests.Programs;

namespace Helios.Compiler.Hlx.Tests
{
    /// <summary>Each test corrupts one field of a valid image and expects the matching H-0700 code.</summary>
    public class HlxVerifierTests
    {
        // ── structure ───────────────────────────────────────────────

        [Fact]
        public void TooSmall() => Expect(new byte[16], "H-0700-0001");

        [Fact]
        public void BadMagic() => Expect(Patch(img => img[0] ^= 0xFF), "H-0700-0002");

        [Fact]
        public void WrongVersion() => Expect(Patch(img => img[4] = 1), "H-0700-0003");

        [Fact]
        public void FileSizeMismatch()
        {
            var img = Base().ToArray();
            Expect([.. img, 0, 0, 0, 0, 0, 0, 0, 0], "H-0700-0004");
        }

        [Fact]
        public void SectionTableMoved() => Expect(Patch(img => W64(img, 16, 40)), "H-0700-0005");

        [Fact]
        public void WrongSectionCount() => Expect(Patch(img => W32(img, 8, 6)), "H-0700-0006");

        [Fact]
        public void SectionKindsOutOfOrder() => Expect(Patch(img => W32(img, Entry(SectionKind.Attrs), 5)), "H-0700-0007");

        [Fact]
        public void SectionPastEnd() => Expect(Patch(img => W64(img, Entry(SectionKind.Consts) + 16, 1 << 20)), "H-0700-0008");

        [Fact]
        public void SectionMisaligned() =>
            Expect(Patch(img => W64(img, Entry(SectionKind.Tensors) + 8, R64(img, Entry(SectionKind.Tensors) + 8) + 4)), "H-0700-0009");

        [Fact]
        public void DefaultDiagnosticFormatsSafely()
        {
            Assert.Equal("", default(HlxDiagnostic).Message);
            Assert.NotNull(default(HlxDiagnostic).ToString());
        }

        [Fact]
        public void SectionSizeCountMismatch() =>
            Expect(Patch(img => W32(img, Entry(SectionKind.Tensors) + 4, 6)), "H-0700-0010");

        [Fact]
        public void SectionsOverlap() =>
            Expect(Patch(img => W64(img, Entry(SectionKind.Code) + 8, R64(img, Entry(SectionKind.Tensors) + 8))), "H-0700-0011");

        [Fact]
        public void ReservedHeaderFieldSet() => Expect(Patch(img => W32(img, 12, 1)), "H-0700-0012");

        // ── tensors ─────────────────────────────────────────────────

        [Fact]
        public void UnknownDtype() => Expect(Patch(img => Tensor(img, 2)[4] = 0x7F), "H-0700-0020");

        [Fact]
        public void DimsPastPool() => Expect(Patch(img => W32(Tensor(img, 2), 8, 1000)), "H-0700-0021");

        [Fact]
        public void NegativeDim() => Expect(Patch(img => BinaryPrimitives.WriteInt64LittleEndian(Sec(img, SectionKind.DimPool), -3)), "H-0700-0022");

        [Fact]
        public void BadNameOffset() => Expect(Patch(img => W32(Tensor(img, 1), 0, 9999)), "H-0700-0023");

        [Fact]
        public void UnknownRole() => Expect(Patch(img => Tensor(img, 0)[7] = 9), "H-0700-0024");

        [Fact]
        public void AliasForward() => Expect(Patch(img => W32(Tensor(img, 0), 20, 3)), "H-0700-0025");

        [Fact]
        public void AliasDtypeMismatch()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [4], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", I64, [4]) { AliasOf = a });
            b.Emit(Op("input"), [a], []);
            b.Emit(Op("relu"), [c], [a]);

            Expect(b.ToArray(), "H-0700-0026");
        }

        [Fact]
        public void AliasNumelMismatch()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [4], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [2, 4]) { AliasOf = a });
            b.Emit(Op("input"), [a], []);
            b.Emit(Op("relu"), [c], [a]);

            Expect(b.ToArray(), "H-0700-0026");
        }

        [Fact]
        public void ConstPastPool() => Expect(Patch(img => W32(Tensor(img, 3), 16, 4096)), "H-0700-0027");

        [Fact]
        public void ConstSizeMismatch() => Expect(Patch(img => W32(Tensor(img, 3), 16, 64)), "H-0700-0028");

        [Fact]
        public void ConstSizeWithoutData() => Expect(Patch(img => W32(Tensor(img, 0), 16, 4)), "H-0700-0029");

        // ── instructions ────────────────────────────────────────────

        [Fact]
        public void UnknownOpcode() => Expect(Patch(img => W32(Inst(img, 4), 0, 0x30000000)), "H-0700-0040");

        [Fact]
        public void OpcodeReservedByteSet() => Expect(Patch(img => Inst(img, 4)[0] = 1), "H-0700-0041");

        [Fact]
        public void OperandsPastPool() => Expect(Patch(img => W32(Inst(img, 4), 4, 500)), "H-0700-0042");

        [Fact]
        public void OperandIdOutOfRange() => Expect(Patch(img => W32(Operand(img, 4, 1), 0, 99)), "H-0700-0043");

        [Fact]
        public void TooFewInputs() => Expect(Patch(img => W16(Inst(img, 2), 8, 1)), "H-0700-0044");

        [Fact]
        public void TooManyOutputs() => Expect(Patch(img => Inst(img, 2)[10] = 2), "H-0700-0045");

        [Fact]
        public void FlagsSet() => Expect(Patch(img => Inst(img, 0)[11] = 1), "H-0700-0046");

        [Fact]
        public void MisalignedAttrOff() => Expect(Patch(img => W32(Inst(img, 2), 12, 4)), "H-0700-0047");

        [Fact]
        public void AttrRecordPastPool() => Expect(Patch(img => W16(Sec(img, SectionKind.Attrs), 0, 3)), "H-0700-0047");

        [Fact]
        public void RequiredAttrMissing()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2, 3], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [6]));
            b.Emit(Op("input"), [a], []);
            b.Emit(Op("reshape"), [c], [a]);

            Expect(b.ToArray(), "H-0700-0048");
        }

        [Fact]
        public void AttrTypeMismatch()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2, 3], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [6]));
            b.Emit(Op("input"), [a], []);
            b.Emit(Op("reshape"), [c], [a], b.BeginAttrs().Int(1, 6).End());

            Expect(b.ToArray(), "H-0700-0049");
        }

        [Fact]
        public void ScalarAttrWithManyElements()
        {
            // softmax.axis is an int: a 2-element record typed Int is malformed for the schema
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2, 3], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [2, 3]));
            b.Emit(Op("input"), [a], []);
            var off = b.BeginAttrs().Ints(1, [0, 1]).End();
            b.Emit(Op("softmax"), [c], [a], off);
            var img = b.ToArray();
            Sec(img, SectionKind.Attrs)[(int)off + 8 + 2] = (byte)Registry.AttrType.Int;

            Expect(img, "H-0700-0049");
        }

        [Fact]
        public void UnknownAttrKey()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2, 3], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [2, 3]));
            b.Emit(Op("input"), [a], []);
            b.Emit(Op("softmax"), [c], [a], b.BeginAttrs().Int(9, 0).End());

            Expect(b.ToArray(), "H-0700-0050");
        }

        [Fact]
        public void DuplicateAttrKey()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2, 3], TensorRole.Input));
            var c = b.AddTensor(new TensorDesc("c", F32, [3, 2]));
            b.Emit(Op("input"), [a], []);
            var off = b.BeginAttrs().Int(1, 0).Int(2, 1).End();
            b.Emit(Op("transpose"), [c], [a], off);
            var img = b.ToArray();
            W16(Sec(img, SectionKind.Attrs), (int)off + 24, 1); // second record's key := 1

            Expect(img, "H-0700-0051");
        }

        // ── strict SSA ──────────────────────────────────────────────

        [Fact]
        public void DefinedTwice()
        {
            // inst 4 (add) now outputs y, which matmul already defined; z is then never defined
            var diags = HlxVerifier.Verify(Patch(img => W32(Operand(img, 4, 0), 0, 2)));

            Assert.Contains(diags, d => d.Code == "H-0700-0060" && d.Instruction == 4);
            Assert.Contains(diags, d => d.Code == "H-0700-0062" && d.Tensor == 4);
        }

        [Fact]
        public void UsedBeforeDefinition() =>
            Expect(Patch(img => W32(Operand(img, 2, 2), 0, 3)), "H-0700-0061"); // matmul reads c before const defines it

        [Fact]
        public void ReadsOwnOutput() =>
            Expect(Patch(img => W32(Operand(img, 4, 1), 0, 4)), "H-0700-0061"); // z = add y, z

        // ── misc ────────────────────────────────────────────────────

        [Fact]
        public void DiagnosticsCarryRegistryMessages()
        {
            var d = HlxVerifier.Verify(Patch(img => img[0] ^= 0xFF)).Single();
            Assert.StartsWith("bad magic", d.Message);
            Assert.Contains("H-0700-0002", d.ToString());
        }

        [Fact]
        public void EveryVerifierCodeIsRegistered()
        {
            var src = File.ReadAllText(Path.Combine(RepoRoot(), "Helios.Compiler.Hlx", "HlxVerifier.cs"))
                    + File.ReadAllText(Path.Combine(RepoRoot(), "Helios.Compiler.Hlx", "HlxReader.cs"));
            var codes = System.Text.RegularExpressions.Regex.Matches(src, "\"(H-0700-\\d{4})\"").Select(m => m.Groups[1].Value).Distinct();

            Assert.All(codes, c => Assert.True(Registry.DiagnosticRegistry.Diagnostics.ContainsKey(c), c));
        }

        [Fact]
        public void RandomCorruptionNeverThrows()
        {
            var clean = Base().ToArray();
            var rng = new Random(1234);
            for (int iter = 0; iter < 2000; iter++)
            {
                var img = (byte[])clean.Clone();
                for (int k = 0; k < 1 + rng.Next(4); k++) img[rng.Next(img.Length)] = (byte)rng.Next(256);
                HlxVerifier.Verify(img); // must report, never throw
            }
            for (int len = 0; len < clean.Length; len += 7) HlxVerifier.Verify(clean.AsSpan(0, len));
        }

        // ── helpers ─────────────────────────────────────────────────

        private static void Expect(byte[] img, string code)
        {
            var diags = HlxVerifier.Verify(img);
            Assert.True(diags.Any(d => d.Code == code), $"expected {code}, got:\n{string.Join("\n", diags)}");
        }

        private static byte[] Patch(Action<byte[]> mutate)
        {
            var img = Base().ToArray();
            Assert.Empty(HlxVerifier.Verify(img));
            mutate(img);
            return img;
        }

        private static int Entry(SectionKind k) => 32 + ((int)k - 1) * 24;
        private static ulong R64(byte[] img, int at) => BinaryPrimitives.ReadUInt64LittleEndian(img.AsSpan(at));
        private static void W64(byte[] img, int at, ulong v) => BinaryPrimitives.WriteUInt64LittleEndian(img.AsSpan(at), v);
        private static void W32(byte[] img, int at, uint v) => BinaryPrimitives.WriteUInt32LittleEndian(img.AsSpan(at), v);
        private static void W32(Span<byte> s, int at, uint v) => BinaryPrimitives.WriteUInt32LittleEndian(s[at..], v);
        private static void W16(Span<byte> s, int at, ushort v) => BinaryPrimitives.WriteUInt16LittleEndian(s[at..], v);

        private static Span<byte> Sec(byte[] img, SectionKind k) =>
            img.AsSpan((int)R64(img, Entry(k) + 8), (int)R64(img, Entry(k) + 16));

        private static Span<byte> Tensor(byte[] img, int id) => Sec(img, SectionKind.Tensors).Slice(id * 24, 24);
        private static Span<byte> Inst(byte[] img, int i) => Sec(img, SectionKind.Code).Slice(i * 16, 16);

        /// <summary>Operand slot k of instruction i (outputs first, then inputs).</summary>
        private static Span<byte> Operand(byte[] img, int i, int k)
        {
            var off = (int)BinaryPrimitives.ReadUInt32LittleEndian(Inst(img, i)[4..]);
            return Sec(img, SectionKind.Operands).Slice((off + k) * 4, 4);
        }

        private static string RepoRoot()
        {
            for (var d = new DirectoryInfo(AppContext.BaseDirectory); d != null; d = d.Parent)
                if (File.Exists(Path.Combine(d.FullName, "Helios.sln"))) return d.FullName;
            throw new InvalidOperationException("repo root not found");
        }
    }
}
