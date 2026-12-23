using Helios.Compiler.Hir;
using Helios.Compiler.Hlx;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Lir
{
    /// <summary>
    /// Writes a graph as a <c>.hlx</c> program, one instruction per node. The nodes of a fused region are emitted together
    /// between <c>fuse_begin</c> and <c>fuse_wrap</c>, where the region's last node stands.
    /// </summary>
    /// <remarks>
    /// The program's results are the tensors with role output, and their ids ascend in return order: they are declared
    /// after all other tensors. A returned value that is itself an input, param or const, or that is returned twice, is
    /// copied with <c>identity</c>, because a tensor has one role.
    /// </remarks>
    public static class HlxEmitter
    {
        /// <param name="g">A graph with nodes in definition-before-use order.</param>
        /// <param name="fusion">The fused regions, or null for the plain program.</param>
        public static HlxBuilder Emit(HirGraph g, FusionPlan? fusion = null) => Emit(g, fusion, null);

        /// <summary>
        /// Emits the program and fills <paramref name="origins"/> with the node each instruction came from, one entry per
        /// instruction; fuse markers and output copies get <see cref="NodeId.None"/>.
        /// </summary>
        public static HlxBuilder Emit(HirGraph g, FusionPlan? fusion, List<NodeId>? origins)
        {
            var b = new HlxBuilder();
            origins?.Clear();
            var ids = new uint[g.ValueCount];
            var outputAt = new int[g.ValueCount];
            Array.Fill(outputAt, -1);
            var outputs = g.Outputs;
            for (int i = 0; i < outputs.Length; i++)
            {
                int v = outputs[i].Index;
                if (outputAt[v] < 0 && RoleOf(g.Op(g.Def(outputs[i]))) == TensorRole.Temp) outputAt[v] = i;
            }

            for (int i = 0; i < g.ValueCount; i++)
            {
                var v = new ValueId(i);
                if (outputAt[i] < 0 && !g.IsDead(g.Def(v))) ids[i] = Declare(b, g, v, RoleOf(g.Op(g.Def(v))), g.Name(v));
            }
            var copies = new List<(uint Id, ValueId Source)>();
            for (int i = 0; i < outputs.Length; i++)
            {
                uint id = Declare(b, g, outputs[i], TensorRole.Output, g.OutputName(i));
                if (outputAt[outputs[i].Index] == i) ids[outputs[i].Index] = id;
                else copies.Add((id, outputs[i]));
            }

            var attrs = new Dictionary<uint, uint> { [HirAttrPool.None] = HlxLayout.None };
            Span<byte> data = stackalloc byte[8];
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                if (g.IsDead(n)) continue;
                if (g.Op(n).Name == "const")
                {
                    var v = g.Result(n);
                    int size = ConstEncoder.Write(g.ConstValue(n), g.TypeOf(v).Dtype, data);
                    b.AddConst(ids[v.Index], data[..size]);
                }
                if (fusion?.RegionOf(n) is not { } region)
                {
                    Node(b, g, n, ids, attrs);
                    origins?.Add(n);
                    continue;
                }
                if (n != region.Root) continue;
                b.Emit(Op("fuse_begin"), [], [], b.BeginAttrs().Int(PatternIdKey, region.Op.Code.Value).End());
                origins?.Add(NodeId.None);
                foreach (var m in region.Nodes)
                {
                    Node(b, g, m, ids, attrs);
                    origins?.Add(m);
                }
                b.Emit(Op("fuse_wrap"), [], []);
                origins?.Add(NodeId.None);
            }
            foreach (var (id, source) in copies)
            {
                b.Emit(Op("identity"), [id], [ids[source.Index]]);
                origins?.Add(NodeId.None);
            }
            return b;
        }


        private static readonly ushort PatternIdKey =
            OpSchemaRegistry.Schemas["fuse_begin"].Attrs.Single(a => a.Name == "pattern_id").Key;

        private static OpCode Op(string name) => OpSchemaRegistry.Schemas[name].Code;

        private static TensorRole RoleOf(OpSchema op) => op.Name switch
        {
            "input" => TensorRole.Input,
            "param" => TensorRole.Param,
            "const" => TensorRole.Const,
            _ => TensorRole.Temp,
        };

        private static uint Declare(HlxBuilder b, HirGraph g, ValueId v, TensorRole role, string? name)
        {
            var t = g.TypeOf(v);
            return b.AddTensor(new TensorDesc(name, (byte)t.Dtype, g.Shapes.Dims(t.Shape), role));
        }

        private static void Node(HlxBuilder b, HirGraph g, NodeId n, uint[] ids, Dictionary<uint, uint> attrs)
        {
            var operands = g.Operands(n);
            var ins = new uint[operands.Length];
            for (int i = 0; i < ins.Length; i++) ins[i] = ids[operands[i].Index];
            var outs = new uint[g.ResultCount(n)];
            for (int i = 0; i < outs.Length; i++) outs[i] = ids[g.Result(n, i).Index];

            uint block = g.AttrOffset(n);
            if (!attrs.TryGetValue(block, out uint offset)) attrs[block] = offset = Attrs(b, g, n);
            b.Emit(g.Op(n).Code, outs, ins, offset);
        }

        private static uint Attrs(HlxBuilder b, HirGraph g, NodeId n)
        {
            var w = b.BeginAttrs();
            foreach (var a in g.NodeAttrs(n))
            {
                switch (a.Type)
                {
                    case AttrType.Int: w.Int(a.Key, a.Int()); break;
                    case AttrType.Bool: w.Bool(a.Key, a.Int() != 0); break;
                    case AttrType.Dtype: w.Dtype(a.Key, (byte)a.Int()); break;
                    case AttrType.Float: w.Float(a.Key, a.Float()); break;
                    case AttrType.String: w.String(a.Key, a.String()); break;
                    case AttrType.Ints:
                        var ints = new long[a.Count];
                        for (int i = 0; i < ints.Length; i++) ints[i] = a.Int(i);
                        w.Ints(a.Key, ints);
                        break;
                    case AttrType.Floats:
                        var floats = new double[a.Count];
                        for (int i = 0; i < floats.Length; i++) floats[i] = a.Float(i);
                        w.Floats(a.Key, floats);
                        break;
                }
            }
            return w.End();
        }
    }
}
