using System.Runtime.InteropServices;
using Helios.Compiler.Registry;
using static Helios.Compiler.Hlx.Tests.Programs;

namespace Helios.Compiler.Hlx.Tests
{
    public class HlxRoundTripTests
    {
        [Theory]
        [MemberData(nameof(Programs.All), MemberType = typeof(Programs))]
        public void BuiltImagesVerifyClean(string program)
        {
            var img = ByName(program).ToArray();
            var diags = HlxVerifier.Verify(img);

            Assert.True(diags.Count == 0, string.Join("\n", diags));
        }

        [Theory]
        [MemberData(nameof(Programs.All), MemberType = typeof(Programs))]
        public void ReadThenRebuildIsByteIdentical(string program)
        {
            var img = ByName(program).ToArray();

            var opened = HlxReader.TryOpen(img, out var r, out var err);
            Assert.True(opened, opened ? "" : err.ToString());
            Assert.Equal(img, Rebuild(r));
        }

        [Fact]
        public void ReaderSeesTheBaseProgram()
        {
            var img = Base().ToArray();
            Assert.True(HlxReader.TryOpen(img, out var r, out _));

            Assert.Equal(5, r.TensorCount);
            Assert.Equal(5, r.InstructionCount);
            Assert.Equal(1, r.ConstCount);

            var w = r.Tensor(1);
            Assert.Equal("w", r.String(w.NameStr));
            Assert.Equal((byte)TensorRole.Param, w.Role);
            Span<long> dims = stackalloc long[2];
            r.ReadDims(w, dims);
            Assert.Equal([32L, 64L], dims.ToArray());

            var c = r.Tensor(3);
            Assert.Equal(Bias32, MemoryMarshal.Cast<byte, float>(r.ConstData(c)).ToArray());

            var mm = r.Instruction(2);
            Assert.Equal(Op("matmul").Value, mm.Opcode);
            Assert.Equal(2u, r.Output(mm, 0));
            Assert.Equal(0u, r.Input(mm, 0));
            Assert.Equal(1u, r.Input(mm, 1));

            var attrs = r.AttrBlock(mm.AttrOff);
            Assert.Equal(1, attrs.Count);
            Assert.True(attrs.MoveNext());
            Assert.Equal(2, attrs.Current.Key);
            Assert.Equal(AttrType.Bool, attrs.Current.Type);
            Assert.Equal(1L, attrs.Current.Int());
            Assert.False(attrs.MoveNext());
        }

        [Fact]
        public void ReaderSeesAliasesAndFloatAttrs()
        {
            var img = AdamStep().ToArray();
            Assert.True(HlxReader.TryOpen(img, out var r, out _));

            Assert.Equal(0u, r.Tensor(6).AliasOf);   // p_out -> p
            Assert.Equal(2u, r.Tensor(7).AliasOf);   // m_out -> m
            Assert.Equal(0, r.Tensor(4).Rank);       // lr is rank-0

            var step = r.Instruction(6);
            Assert.Equal(3, step.NOut);
            Assert.Equal(6, step.NIn);
            var a = r.AttrBlock(step.AttrOff);
            var got = new List<(ushort, double)>();
            foreach (var rec in a) got.Add((rec.Key, rec.Float()));
            Assert.Equal([(1, 0.9), (2, 0.95), (3, 1e-6)], got);
        }

        [Fact]
        public void ReaderSeesUnicodeAndStringAttrs()
        {
            var img = SplitAndMarkers().ToArray();
            Assert.True(HlxReader.TryOpen(img, out var r, out _));

            Assert.Equal("sröß", r.String(r.Tensor(0).NameStr));
            Assert.Equal(HlxLayout.None, r.Tensor(1).NameStr); // unnamed

            var dbg = r.Instruction(5);
            Assert.Equal(0, dbg.NOut);
            var a = r.AttrBlock(dbg.AttrOff);
            Assert.True(a.MoveNext());
            Assert.Equal("flat → ok", a.Current.Str());
        }

        /// <summary>Re-encodes every entry the reader exposes through a fresh builder.</summary>
        private static byte[] Rebuild(HlxReader r)
        {
            var b = new HlxBuilder();
            Span<long> dims = stackalloc long[255];
            for (uint id = 0; id < r.TensorCount; id++)
            {
                var t = r.Tensor(id);
                r.ReadDims(t, dims);
                b.AddTensor(new TensorDesc(r.String(t.NameStr), t.Dtype, dims[..t.Rank], (TensorRole)t.Role)
                {
                    Layout = t.Layout,
                    AliasOf = t.AliasOf == HlxLayout.None ? null : t.AliasOf,
                });
            }
            for (uint id = 0; id < r.TensorCount; id++)
            {
                var t = r.Tensor(id);
                if (t.ConstOff != HlxLayout.None) b.AddConst(id, r.ConstData(t));
            }

            for (int i = 0; i < r.InstructionCount; i++)
            {
                var inst = r.Instruction(i);
                var attrOff = HlxLayout.None;
                if (inst.AttrOff != HlxLayout.None)
                {
                    var w = b.BeginAttrs();
                    foreach (var rec in r.AttrBlock(inst.AttrOff))
                    {
                        switch (rec.Type)
                        {
                            case AttrType.Int: w.Int(rec.Key, rec.Int()); break;
                            case AttrType.Bool: w.Bool(rec.Key, rec.Int() != 0); break;
                            case AttrType.Dtype: w.Dtype(rec.Key, (byte)rec.Int()); break;
                            case AttrType.Float: w.Float(rec.Key, rec.Float()); break;
                            case AttrType.String: w.String(rec.Key, rec.Str()); break;
                            case AttrType.Ints:
                                var li = new long[rec.N];
                                for (int k = 0; k < rec.N; k++) li[k] = rec.Int(k);
                                w.Ints(rec.Key, li);
                                break;
                            case AttrType.Floats:
                                var lf = new double[rec.N];
                                for (int k = 0; k < rec.N; k++) lf[k] = rec.Float(k);
                                w.Floats(rec.Key, lf);
                                break;
                        }
                    }
                    attrOff = w.End();
                }

                var outs = new uint[inst.NOut];
                var ins = new uint[inst.NIn];
                for (int k = 0; k < outs.Length; k++) outs[k] = r.Output(inst, k);
                for (int k = 0; k < ins.Length; k++) ins[k] = r.Input(inst, k);
                var op = new OpCode((byte)(inst.Opcode >> 24), (byte)(inst.Opcode >> 16), (byte)(inst.Opcode >> 8));
                b.Emit(op, outs, ins, attrOff);
            }
            return b.ToArray();
        }
    }
}
