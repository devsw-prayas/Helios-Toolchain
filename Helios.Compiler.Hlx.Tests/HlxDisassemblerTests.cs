using Helios.Compiler.Registry;
using static Helios.Compiler.Hlx.Tests.Programs;

namespace Helios.Compiler.Hlx.Tests
{
    public class HlxDisassemblerTests
    {
        private const byte F16 = 0x01;

        /// <summary>
        /// Values with no obvious text spelling: NaN with a payload, -0.0, infinity, subnormals, i64 extremes, a bool
        /// of 2, escaped and unicode strings, unnamed and rank-0 tensors, a layout byte, a zero-size const, consts
        /// attached out of tensor order, and an empty attribute block.
        /// </summary>
        public static HlxBuilder EdgeValues()
        {
            var b = new HlxBuilder();
            var x = b.AddTensor(new TensorDesc("q\"uote\\ \n\t\u0001 → ✓", F32, [2, 3], TensorRole.Input) { Layout = 3 });
            var w = b.AddTensor(new TensorDesc("w", F32, [3, 3], TensorRole.Const));
            var e = b.AddTensor(new TensorDesc("empty", F32, [0, 4], TensorRole.Const));
            var s = b.AddTensor(new TensorDesc("", F32, [], TensorRole.Const));
            var t1 = b.AddTensor(new TensorDesc("", F32, [2, 3]));
            var t2 = b.AddTensor(new TensorDesc("t2", F32, [2, 3]));
            var t3 = b.AddTensor(new TensorDesc("t3", F32, [2, 3]));
            var t4 = b.AddTensor(new TensorDesc("t4", F32, [2, 3]));
            var h = b.AddTensor(new TensorDesc("h", F16, [2, 3]));
            var m = b.AddTensor(new TensorDesc("m", F32, [2, 3]));
            var r = b.AddTensor(new TensorDesc("r", F32, [6], TensorRole.Output) { AliasOf = m });

            // consts in the order s, w, e: the CONSTS pool is not in tensor order
            b.AddConst(s, BitConverter.GetBytes(-0.0f));
            var wData = new byte[36];
            for (int i = 0; i < wData.Length; i++) wData[i] = (byte)(i * 7);
            b.AddConst(w, wData);
            b.AddConst(e, []);

            b.Emit(Op("input"), [x], []);
            b.Emit(Op("const"), [w], []);
            b.Emit(Op("const"), [e], []);
            b.Emit(Op("const"), [s], []);
            b.Emit(Op("leaky_relu"), [t1], [x], b.BeginAttrs().Float(1, BitConverter.Int64BitsToDouble(0x7FF8_0000_DEAD_BEEF)).End());
            b.Emit(Op("leaky_relu"), [t2], [t1], b.BeginAttrs().Float(1, -0.0).End());
            b.Emit(Op("elu"), [t3], [t2], b.BeginAttrs().Float(1, double.NegativeInfinity).End());
            b.Emit(Op("elu"), [t4], [t3], b.BeginAttrs().Float(1, double.Epsilon).End());
            b.Emit(Op("cast"), [h], [t4], b.BeginAttrs().Dtype(1, F16).End());
            b.Emit(Op("matmul"), [m], [x, w], b.BeginAttrs().RawScalar(1, AttrType.Bool, 2).Bool(2, false).End());
            b.Emit(Op("reshape"), [r], [m], b.BeginAttrs().Ints(1, [long.MinValue, long.MaxValue, 0, -1]).End());
            b.Emit(Op("fuse_begin"), [], [], b.BeginAttrs().Int(1, long.MinValue).End());
            b.Emit(Op("fuse_wrap"), [], []);
            b.Emit(Op("debug_op"), [], [h], b.BeginAttrs().String(1, "say \"hi\"\r\n;not a comment").End());
            b.Emit(Op("assert"), [], [s], b.BeginAttrs().End());
            return b;
        }

        public static IEnumerable<object[]> AllWithEdges()
        {
            foreach (var p in Programs.All()) yield return p;
            yield return ["edge"];
        }

        private static byte[] Image(string name) => name == "edge" ? EdgeValues().ToArray() : ByName(name).ToArray();

        [Theory]
        [MemberData(nameof(AllWithEdges))]
        public void DisassembleThenAssembleIsByteIdentical(string program)
        {
            var img = Image(program);
            Assert.True(HlxVerifier.IsValid(img), string.Join("\n", HlxVerifier.Verify(img)));
            var text = HlxDisassembler.Disassemble(img);
            Assert.Equal(img, HlxAssembler.Assemble(text));
        }

        [Theory]
        [MemberData(nameof(AllWithEdges))]
        public void AssembleThenDisassembleIsTextIdentical(string program)
        {
            var text = HlxDisassembler.Disassemble(Image(program));
            Assert.Equal(text, HlxDisassembler.Disassemble(HlxAssembler.Assemble(text)));
            Assert.Equal(text, HlxDisassembler.Disassemble(HlxAssembler.Assemble(text.Replace("\n", "\r\n"))));
        }

        [Fact]
        public void BaseProgramListing()
        {
            Assert.Equal(
                "; helios-dlx hlx 2.1\n" +
                "tensors 5\n" +
                "  %0 input float32[4,64] \"x\"\n" +
                "  %1 param float32[32,64] \"w\"\n" +
                "  %2 temp float32[4,32] \"y\"\n" +
                "  %3 const float32[32] \"c\"\n" +
                "  %4 output float32[4,32] \"z\"\n" +
                "consts 1\n" +
                "  %3 = hex:" + Convert.ToHexString(System.Runtime.InteropServices.MemoryMarshal.AsBytes(Bias32.AsSpan())).ToLowerInvariant() + "\n" +
                "code 5\n" +
                "  %0:float32[4,64] = input\n" +
                "  %1:float32[32,64] = param\n" +
                "  %2:float32[4,32] = matmul %0, %1 {transpose_b=true}\n" +
                "  %3:float32[32] = const\n" +
                "  %4:float32[4,32] = add %2, %3\n",
                HlxDisassembler.Disassemble(Base().ToArray()));
        }

        [Fact]
        public void EdgeValueSpellings()
        {
            var text = HlxDisassembler.Disassemble(EdgeValues().ToArray());
            Assert.Contains("  %0 input float32[2,3] \"q\\\"uote\\\\ \\n\\t\\u0001 → ✓\" layout=3\n", text);
            Assert.Contains("  %3 const float32[]\n", text);
            Assert.Contains("  %10 output float32[6] \"r\" alias=%9\n", text);
            Assert.Contains("consts 3\n  %3 = hex:00000080\n  %1 = hex:", text);
            Assert.Contains("  %2 = hex:\n", text);
            Assert.Contains("leaky_relu %0 {negative_slope=f64(0x7ff80000deadbeef)}", text);
            Assert.Contains("{negative_slope=-0.0}", text);
            Assert.Contains("{alpha=f64(0xfff0000000000000)}", text);
            Assert.Contains("{alpha=5E-324}", text);
            Assert.Contains("= cast %7 {dtype=float16}", text);
            Assert.Contains("= matmul %0, %1 {transpose_a=bool(2), transpose_b=false}", text);
            Assert.Contains("{shape=[-9223372036854775808, 9223372036854775807, 0, -1]}", text);
            Assert.Contains("  fuse_begin {pattern_id=-9223372036854775808}\n  fuse_wrap\n", text);
            Assert.Contains("  debug_op %8 {label=\"say \\\"hi\\\"\\r\\n;not a comment\"}\n", text);
            Assert.Contains("  assert %3 {}\n", text);
        }

        [Fact]
        public void InvalidImageGivesDiagnosticsNotAThrow()
        {
            var img = Base().ToArray();
            img[0] ^= 0xFF;
            Assert.False(HlxDisassembler.TryDisassemble(img, out var text));
            Assert.StartsWith("; helios-dlx hlx: invalid image\n; error H-0700-0002", text);
            Assert.Throws<InvalidDataException>(() => HlxDisassembler.Disassemble(img));
            Assert.False(HlxDisassembler.TryDisassemble([], out _));
        }

        [Fact]
        public void CorruptedImagesNeverThrow()
        {
            var rng = new Random(1234);
            var seed = EdgeValues().ToArray();
            int valid = 0;
            for (int iter = 0; iter < 2000; iter++)
            {
                var img = (byte[])seed.Clone();
                int flips = 1 + rng.Next(4);
                for (int k = 0; k < flips; k++) img[rng.Next(img.Length)] = (byte)rng.Next(256);
                if (rng.Next(8) == 0) Array.Resize(ref img, rng.Next(img.Length));

                if (HlxDisassembler.TryDisassemble(img, out var text))
                {
                    valid++;
                    Assert.Equal(text, HlxDisassembler.Disassemble(HlxAssembler.Assemble(text)));
                }
            }
            Assert.InRange(valid, 1, 1999); // both the valid and the rejected path were exercised
        }

        [Theory]
        [InlineData("tensors 1\n  %0 input float32[1]\nconsts 0\ncode 1\n  %0:float32[1] = nosuch\n", 5, "unknown op 'nosuch'")]
        [InlineData("tensors 2\n  %0 input float32[1]\n", 3, "'tensors' declares 2 entries, found 1")]
        [InlineData("tensors 1\n  %1 input float32[1]\n", 2, "expected %0, got %1")]
        [InlineData("tensors 1\n  %0 input float99[1]\n", 2, "unknown dtype 'float99'")]
        [InlineData("tensors 1\n  %0 input float32[1]\ncode 1\n  %0:float32[1] = input %0\n", 4, "input")]
        [InlineData("tensors 1\n  %0 input float32[1]\ncode 2\n  %0:float32[1] = input\n  %0:float32[1] = input\n", 5, "")]
        [InlineData("tensors 1\n  %0 input float32[1] \"x\n", 2, "unterminated string")]
        [InlineData("tensors 1\n  %0 input float32[2]\nconsts 1\n  %0 = hex:00\n", 4, "")]
        [InlineData("tensors 1\n  %0 input float32[1]\nconsts 1\n  %0 = hex:0\n", 4, "hex digits")]
        [InlineData("tensors 1\n  %0 input float32[1]\ncode 1\n  %0:float32[1] = input {bogus=1}\n", 4, "'bogus' is not an attribute of input")]
        [InlineData("bogus 1\n", 1, "unknown section 'bogus'")]
        public void AssemblerErrorsNameTheLine(string text, int line, string fragment)
        {
            var e = Assert.Throws<HlxAsmException>(() => HlxAssembler.Assemble(text));
            Assert.Equal(line, e.Line);
            Assert.Contains(fragment, e.Message);
        }

        [Fact]
        public void CommentsAndBlankLinesAreIgnored()
        {
            var text = HlxDisassembler.Disassemble(Base().ToArray());
            var commented = "; leading comment\n\n" + text.Replace("\ncode 5\n", "\n\ncode 5   ; five instructions\n");
            Assert.Equal(Base().ToArray(), HlxAssembler.Assemble(commented));
        }
    }
}
