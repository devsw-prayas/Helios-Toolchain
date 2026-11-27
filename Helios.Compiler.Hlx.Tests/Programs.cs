using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx.Tests
{
    /// <summary>Small programs shared by the round-trip and verifier tests.</summary>
    internal static class Programs
    {
        public const byte F32 = 0x00;
        public const byte I64 = 0x07;

        public static OpCode Op(string name) => OpCodeRegistry.OpcodeRegistry[name];

        public static float[] Bias32 => Enumerable.Range(0, 32).Select(i => i * 0.5f).ToArray();

        /// <summary>
        /// Tensors: 0 x, 1 w, 2 y, 3 c, 4 z.
        /// Code: 0 input x | 1 param w | 2 y = matmul x, w {transpose_b} | 3 const c | 4 z = add y, c
        /// </summary>
        public static HlxBuilder Base()
        {
            var b = new HlxBuilder();
            var x = b.AddTensor(new TensorDesc("x", F32, [4, 64], TensorRole.Input));
            var w = b.AddTensor(new TensorDesc("w", F32, [32, 64], TensorRole.Param));
            var y = b.AddTensor(new TensorDesc("y", F32, [4, 32]));
            var c = b.AddTensor(new TensorDesc("c", F32, [32], TensorRole.Const));
            var z = b.AddTensor(new TensorDesc("z", F32, [4, 32], TensorRole.Output));
            b.AddConst(c, System.Runtime.InteropServices.MemoryMarshal.AsBytes(Bias32.AsSpan()));

            b.Emit(Op("input"), [x], []);
            b.Emit(Op("param"), [w], []);
            b.Emit(Op("matmul"), [y], [x, w], b.BeginAttrs().Bool(2, true).End());
            b.Emit(Op("const"), [c], []);
            b.Emit(Op("add"), [z], [y, c]);
            return b;
        }

        /// <summary>One Adam step with aliased state outputs, rank-0 lr/step tensors and float attrs.</summary>
        public static HlxBuilder AdamStep()
        {
            var b = new HlxBuilder();
            var p = b.AddTensor(new TensorDesc("p", F32, [8, 8], TensorRole.Param));
            var g = b.AddTensor(new TensorDesc("g", F32, [8, 8], TensorRole.Grad));
            var m = b.AddTensor(new TensorDesc("m", F32, [8, 8], TensorRole.Param));
            var v = b.AddTensor(new TensorDesc("v", F32, [8, 8], TensorRole.Param));
            var lr = b.AddTensor(new TensorDesc("lr", F32, [], TensorRole.Input));
            var step = b.AddTensor(new TensorDesc("step", I64, [], TensorRole.Input));
            var p2 = b.AddTensor(new TensorDesc("p_out", F32, [8, 8], TensorRole.Output) { AliasOf = p });
            var m2 = b.AddTensor(new TensorDesc("m_out", F32, [8, 8], TensorRole.Output) { AliasOf = m });
            var v2 = b.AddTensor(new TensorDesc("v_out", F32, [8, 8], TensorRole.Output) { AliasOf = v });

            b.Emit(Op("param"), [p], [], b.BeginAttrs().Int(1, 0).End());
            b.Emit(Op("input"), [g], []);
            b.Emit(Op("param"), [m], [], b.BeginAttrs().Int(1, 2).End());
            b.Emit(Op("param"), [v], [], b.BeginAttrs().Int(1, 3).End());
            b.Emit(Op("input"), [lr], []);
            b.Emit(Op("input"), [step], []);
            var attrs = b.BeginAttrs().Float(1, 0.9).Float(2, 0.95).Float(3, 1e-6).End();
            b.Emit(Op("hadx.adam_step"), [p2, m2, v2], [p, g, m, v, lr, step], attrs);
            return b;
        }

        /// <summary>Variadic outputs, list and string attrs, a zero-output marker and a unicode name.</summary>
        public static HlxBuilder SplitAndMarkers()
        {
            var b = new HlxBuilder();
            var src = b.AddTensor(new TensorDesc("sröß", F32, [6, 4], TensorRole.Input));
            var a = b.AddTensor(new TensorDesc("", F32, [2, 4]));
            var c = b.AddTensor(new TensorDesc("c", F32, [4, 4], TensorRole.Output));
            var flat = b.AddTensor(new TensorDesc("flat", F32, [24]));

            b.Emit(Op("input"), [src], []);
            b.Emit(Op("fuse_begin"), [], [], b.BeginAttrs().Int(1, 7).End());
            b.Emit(Op("split"), [a, c], [src], b.BeginAttrs().Ints(1, [2, 4]).Int(2, 0).End());
            b.Emit(Op("fuse_wrap"), [], []);
            b.Emit(Op("reshape"), [flat], [src], b.BeginAttrs().Ints(1, [24]).End());
            b.Emit(Op("debug_op"), [], [flat], b.BeginAttrs().String(1, "flat → ok").End());
            return b;
        }

        public static IEnumerable<object[]> All()
        {
            yield return ["base"];
            yield return ["adam"];
            yield return ["split"];
        }

        public static HlxBuilder ByName(string name) => name switch
        {
            "base" => Base(),
            "adam" => AdamStep(),
            "split" => SplitAndMarkers(),
            _ => throw new ArgumentException(name),
        };
    }
}
