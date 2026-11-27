using System.Buffers.Binary;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx.Tests
{
    public class HlxBuilderTests
    {
        private const byte F32 = 0x00;
        private static OpCode Op(string name) => OpCodeRegistry.OpcodeRegistry[name];

        /// <summary>x = input; w = param; y = matmul(x, w) {transpose_b=1}</summary>
        private static (HlxBuilder b, uint x, uint w, uint y) MatmulProgram()
        {
            var b = new HlxBuilder();
            var x = b.AddTensor(new TensorDesc("x", F32, [4, 64], TensorRole.Input));
            var w = b.AddTensor(new TensorDesc("w", F32, [32, 64], TensorRole.Param));
            var y = b.AddTensor(new TensorDesc("y", F32, [4, 32], TensorRole.Output));
            b.Emit(Op("input"), [x], []);
            b.Emit(Op("param"), [w], []);
            var attrs = b.BeginAttrs().Bool(2, true).End();
            b.Emit(Op("matmul"), [y], [x, w], attrs);
            return (b, x, w, y);
        }

        // ── SSA ─────────────────────────────────────────────────────

        [Fact]
        public void OutputDefinedTwiceThrows()
        {
            var (b, _, _, y) = MatmulProgram();
            var x2 = b.AddTensor(new TensorDesc("x2", F32, [4, 32]));
            b.Emit(Op("input"), [x2], []);

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("relu"), [y], [x2]));
        }

        [Fact]
        public void InputUsedBeforeDefinitionThrows()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));
            var c = b.AddTensor(new TensorDesc("c", F32, [2]));

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("relu"), [c], [a]));
        }

        [Fact]
        public void UndeclaredTensorThrows()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));
            b.Emit(Op("input"), [a], []);

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("relu"), [99], [a]));
            Assert.Throws<HlxSsaException>(() => b.Emit(Op("relu"), [a], [99]));
        }

        [Fact]
        public void InstructionCannotReadItsOwnOutput()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("relu"), [a], [a]));
        }

        [Fact]
        public void DuplicateOutputInOneInstructionThrows()
        {
            var b = new HlxBuilder();
            var src = b.AddTensor(new TensorDesc("src", F32, [4]));
            var p = b.AddTensor(new TensorDesc("p", F32, [2]));
            b.Emit(Op("input"), [src], []);

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("split"), [p, p], [src], b.BeginAttrs().Ints(1, [2, 2]).End()));
        }

        [Fact]
        public void DeclaredButNeverDefinedFailsAtWrite()
        {
            var b = new HlxBuilder();
            b.AddTensor(new TensorDesc("orphan", F32, [2]));

            Assert.Throws<HlxSsaException>(() => b.ToArray());
        }

        [Fact]
        public void FailedEmitLeavesBuilderUnchanged()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));
            var c = b.AddTensor(new TensorDesc("c", F32, [2]));
            b.Emit(Op("input"), [a], []);
            var undefined = b.AddTensor(new TensorDesc("u", F32, [2]));

            Assert.Throws<HlxSsaException>(() => b.Emit(Op("add"), [c], [a, undefined]));
            Assert.Equal(1, b.InstructionCount);

            b.Emit(Op("relu"), [c], [a]); // c is still free to define
            b.Emit(Op("input"), [undefined], []);
            Assert.Equal(3, b.InstructionCount);
        }

        // ── arity ───────────────────────────────────────────────────

        [Fact]
        public void WrongInputCountThrows()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));
            var c = b.AddTensor(new TensorDesc("c", F32, [2]));
            b.Emit(Op("input"), [a], []);

            var e = Assert.Throws<HlxBuildException>(() => b.Emit(Op("add"), [c], [a]));
            Assert.Contains("add", e.Message);
        }

        [Fact]
        public void MarkerOpsTakeNoOutputs()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));

            b.Emit(Op("noop"), [], []);
            Assert.Throws<HlxBuildException>(() => b.Emit(Op("noop"), [a], []));
        }

        [Fact]
        public void VariadicInputsAndOutputsAccepted()
        {
            var b = new HlxBuilder();
            var t = new uint[3];
            for (int i = 0; i < 3; i++)
            {
                t[i] = b.AddTensor(new TensorDesc($"t{i}", F32, [2]));
                b.Emit(Op("input"), [t[i]], []);
            }
            var cat = b.AddTensor(new TensorDesc("cat", F32, [6]));
            b.Emit(Op("concat"), [cat], t);

            var parts = new uint[3];
            for (int i = 0; i < 3; i++) parts[i] = b.AddTensor(new TensorDesc($"p{i}", F32, [2]));
            b.Emit(Op("split"), parts, [cat], b.BeginAttrs().Ints(1, [2, 2, 2]).End());

            Assert.Equal(5, b.InstructionCount);
        }

        [Fact]
        public void OptionalInputsAccepted()
        {
            var b = new HlxBuilder();
            var x = b.AddTensor(new TensorDesc("x", F32, [2, 8]));
            var g = b.AddTensor(new TensorDesc("g", F32, [8]));
            var y1 = b.AddTensor(new TensorDesc("y1", F32, [2, 8]));
            var y2 = b.AddTensor(new TensorDesc("y2", F32, [2, 8]));
            b.Emit(Op("input"), [x], []);
            b.Emit(Op("param"), [g], []);

            b.Emit(Op("layernorm"), [y1], [x]);
            b.Emit(Op("layernorm"), [y2], [x, g]);
        }

        [Fact]
        public void UnknownOpcodeThrows()
        {
            var b = new HlxBuilder();
            Assert.Throws<HlxBuildException>(() => b.Emit(new OpCode(0x30, 0x00), [], []));
        }

        // ── tensors / consts ────────────────────────────────────────

        [Fact]
        public void NegativeDimIsRejected()
        {
            var b = new HlxBuilder();
            Assert.Throws<HlxBuildException>(() => b.AddTensor(new TensorDesc("s", F32, [4, -1])));
        }

        [Fact]
        public void AliasMustNameAnEarlierTensor()
        {
            var b = new HlxBuilder();
            var a = b.AddTensor(new TensorDesc("a", F32, [2]));

            Assert.Throws<HlxBuildException>(() => b.AddTensor(new TensorDesc("b", F32, [2]) { AliasOf = 5 }));
            b.AddTensor(new TensorDesc("b", F32, [2]) { AliasOf = a });
        }

        [Fact]
        public void ConstSizeMustMatchNumelTimesDtype()
        {
            var b = new HlxBuilder();
            var c = b.AddTensor(new TensorDesc("c", F32, [2, 3], TensorRole.Const));

            Assert.Throws<HlxBuildException>(() => b.AddConst(c, new byte[23]));
            Assert.Equal(0u, b.AddConst(c, new byte[24]));
            Assert.Throws<HlxBuildException>(() => b.AddConst(c, new byte[24])); // once only
        }

        [Fact]
        public void ConstsAre8ByteAligned()
        {
            var b = new HlxBuilder();
            var c1 = b.AddTensor(new TensorDesc("c1", 0x04 /* int8 */, [3], TensorRole.Const));
            var c2 = b.AddTensor(new TensorDesc("c2", F32, [], TensorRole.Const));

            Assert.Equal(0u, b.AddConst(c1, [1, 2, 3]));
            Assert.Equal(8u, b.AddConst(c2, new byte[4]));
        }

        // ── attributes ──────────────────────────────────────────────

        [Fact]
        public void AttrBlockLayoutIsKeyedTlv()
        {
            var b = new HlxBuilder();
            var off = b.BeginAttrs().Int(1, -1).Ints(2, [3, 4]).String(3, "hi").End();
            var x = b.AddTensor(new TensorDesc("x", F32, [2]));
            b.Emit(Op("input"), [x], []);

            var img = b.ToArray();
            var attrs = Section(img, SectionKind.Attrs);
            var blk = attrs[(int)off..];

            Assert.Equal(3, BinaryPrimitives.ReadUInt16LittleEndian(blk));
            // record 1: header at 8, i64 payload at 16
            Assert.Equal(1, BinaryPrimitives.ReadUInt16LittleEndian(blk[8..]));
            Assert.Equal((byte)AttrType.Int, blk[10]);
            Assert.Equal(1, blk[11]);
            Assert.Equal(-1L, BinaryPrimitives.ReadInt64LittleEndian(blk[16..]));
            // record 2: header at 24, two i64 at 32
            Assert.Equal(2, BinaryPrimitives.ReadUInt16LittleEndian(blk[24..]));
            Assert.Equal(2, blk[27]);
            Assert.Equal(4L, BinaryPrimitives.ReadInt64LittleEndian(blk[40..]));
            // record 3: header at 48, "hi" at 56, padded to 8
            Assert.Equal((byte)AttrType.String, blk[50]);
            Assert.Equal(2, blk[51]);
            Assert.Equal("hi"u8.ToArray(), blk.Slice(56, 2).ToArray());
            Assert.Equal(64, attrs.Length);
        }

        [Fact]
        public void DuplicateAttrKeyThrows()
        {
            var b = new HlxBuilder();
            var w = b.BeginAttrs().Int(1, 0);
            try
            {
                w.Float(1, 1.0);
                Assert.Fail("expected HlxBuildException");
            }
            catch (HlxBuildException) { }
        }

        [Fact]
        public void EmitWhileAttrBlockOpenThrows()
        {
            var b = new HlxBuilder();
            b.BeginAttrs().Int(1, 0);
            Assert.Throws<HlxBuildException>(() => b.Emit(Op("noop"), [], []));
        }

        [Fact]
        public void AttrOffMustPointAtABlock()
        {
            var b = new HlxBuilder();
            var off = b.BeginAttrs().Int(1, 0).End();

            Assert.Throws<HlxBuildException>(() => b.Emit(Op("noop"), [], [], off + 8));
            b.Emit(Op("noop"), [], [], off);
        }

        // ── writer ──────────────────────────────────────────────────

        [Fact]
        public void HeaderAndSectionTableAreWellFormed()
        {
            var (b, _, _, _) = MatmulProgram();
            var img = b.ToArray();

            Assert.Equal(HlxFormat.Magic, BinaryPrimitives.ReadUInt32LittleEndian(img));
            Assert.Equal("ATOI"u8.ToArray(), img[..4]); // 0x494F5441 as LE bytes
            Assert.Equal(2, img[4]);
            Assert.Equal(1, img[5]);
            Assert.Equal(7u, BinaryPrimitives.ReadUInt32LittleEndian(img.AsSpan(8)));
            Assert.Equal(32ul, BinaryPrimitives.ReadUInt64LittleEndian(img.AsSpan(16)));
            Assert.Equal((ulong)img.Length, BinaryPrimitives.ReadUInt64LittleEndian(img.AsSpan(24)));
            Assert.Equal(0, img.Length % 8);

            ulong prevEnd = 32 + 7 * 24;
            for (int i = 0; i < 7; i++)
            {
                var e = img.AsSpan(32 + i * 24);
                Assert.Equal((uint)(i + 1), BinaryPrimitives.ReadUInt32LittleEndian(e));
                var off = BinaryPrimitives.ReadUInt64LittleEndian(e[8..]);
                var size = BinaryPrimitives.ReadUInt64LittleEndian(e[16..]);
                Assert.Equal(0ul, off % 8);
                Assert.True(off >= prevEnd, $"section {i + 1} overlaps the previous one");
                Assert.True(off + size <= (ulong)img.Length);
                prevEnd = off + size;
            }
        }

        [Fact]
        public void CodeAndOperandsEncodeTheProgram()
        {
            var (b, x, w, y) = MatmulProgram();
            var img = b.ToArray();

            Assert.Equal(3u, Count(img, SectionKind.Code));
            Assert.Equal(3u, Count(img, SectionKind.Tensors));
            Assert.Equal(1u, Count(img, SectionKind.Attrs));

            var code = Section(img, SectionKind.Code);
            var mm = code.Slice(2 * 16, 16);
            Assert.Equal(Op("matmul").Value, BinaryPrimitives.ReadUInt32LittleEndian(mm));
            Assert.Equal(2, BinaryPrimitives.ReadUInt16LittleEndian(mm[8..]));  // n_in
            Assert.Equal(1, mm[10]);                                            // n_out
            Assert.Equal(0u, BinaryPrimitives.ReadUInt32LittleEndian(mm[12..])); // attr_off

            var operandOff = (int)BinaryPrimitives.ReadUInt32LittleEndian(mm[4..]);
            var ops = Section(img, SectionKind.Operands);
            Assert.Equal(y, BinaryPrimitives.ReadUInt32LittleEndian(ops[(operandOff * 4)..])); // outputs first
            Assert.Equal(x, BinaryPrimitives.ReadUInt32LittleEndian(ops[((operandOff + 1) * 4)..]));
            Assert.Equal(w, BinaryPrimitives.ReadUInt32LittleEndian(ops[((operandOff + 2) * 4)..]));

            // the first two instructions have no attributes
            Assert.Equal(HlxLayout.None, BinaryPrimitives.ReadUInt32LittleEndian(code[12..]));
        }

        [Fact]
        public void TensorEntryEncodesNameDimsAndRole()
        {
            var (b, _, w, _) = MatmulProgram();
            var img = b.ToArray();

            var t = Section(img, SectionKind.Tensors).Slice((int)w * 24, 24);
            Assert.Equal(F32, t[4]);
            Assert.Equal(2, t[5]);                         // rank
            Assert.Equal((byte)TensorRole.Param, t[7]);
            Assert.Equal(HlxLayout.None, BinaryPrimitives.ReadUInt32LittleEndian(t[12..])); // const_off
            Assert.Equal(HlxLayout.None, BinaryPrimitives.ReadUInt32LittleEndian(t[20..])); // alias_of

            var dimsOff = (int)BinaryPrimitives.ReadUInt32LittleEndian(t[8..]);
            var dims = Section(img, SectionKind.DimPool);
            Assert.Equal(32L, BinaryPrimitives.ReadInt64LittleEndian(dims[(dimsOff * 8)..]));
            Assert.Equal(64L, BinaryPrimitives.ReadInt64LittleEndian(dims[((dimsOff + 1) * 8)..]));

            var nameOff = (int)BinaryPrimitives.ReadUInt32LittleEndian(t);
            var str = Section(img, SectionKind.StrTab)[nameOff..];
            Assert.Equal(1u, BinaryPrimitives.ReadUInt32LittleEndian(str));
            Assert.Equal((byte)'w', str[4]);
        }

        [Fact]
        public void BuilderIsFrozenAfterWrite()
        {
            var (b, _, _, _) = MatmulProgram();
            var first = b.ToArray();

            Assert.Throws<HlxBuildException>(() => b.AddTensor(new TensorDesc("late", F32, [1])));
            Assert.Throws<HlxBuildException>(() => b.Emit(Op("noop"), [], []));
            Assert.Equal(first, b.ToArray()); // writing again is allowed and identical
        }

        [Fact]
        public void OutputIsDeterministic()
        {
            Assert.Equal(MatmulProgram().b.ToArray(), MatmulProgram().b.ToArray());
        }

        [Fact]
        public void WriteToRejectsSmallBuffer()
        {
            var (b, _, _, _) = MatmulProgram();
            Assert.Throws<ArgumentException>(() => b.WriteTo(new byte[b.ComputeSize() - 1]));
        }

        // ── helpers ─────────────────────────────────────────────────

        private static ReadOnlySpan<byte> Section(byte[] img, SectionKind kind)
        {
            var e = img.AsSpan(32 + ((int)kind - 1) * 24);
            var off = (int)BinaryPrimitives.ReadUInt64LittleEndian(e[8..]);
            var size = (int)BinaryPrimitives.ReadUInt64LittleEndian(e[16..]);
            return img.AsSpan(off, size);
        }

        private static uint Count(byte[] img, SectionKind kind) =>
            BinaryPrimitives.ReadUInt32LittleEndian(img.AsSpan(32 + ((int)kind - 1) * 24 + 4));
    }
}
