using System.Globalization;
using System.Text;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Text dump of a <see cref="HirGraph"/>, one node per line:
    /// <code>
    /// %3, %4 = chunk %2 {chunks=2, axis=1} : float32[4, 4], float32[4, 4]  ; attn O3
    /// </code>
    /// Inputs, params and named outputs show their name, consts their value. The trailing comment gives the inlining scope and the
    /// <c>#pragma optimize</c> level when there are any. Tombstones print as <c>~nN op</c>. With a fusion plan, the
    /// nodes of a region print together inside <c>fuse name { ... }</c>, where its last node stands.
    /// </summary>
    public static class HirPrinter
    {
        public static string Print(HirGraph g, FusionPlan? fusion = null)
        {
            var sb = new StringBuilder("(hir\n");
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                if (fusion?.RegionOf(n) is not { } region)
                {
                    Node(sb, g, n, "  ");
                    continue;
                }
                if (n != region.Root) continue;
                sb.Append("  fuse ").Append(region.Op.Name).Append(" {\n");
                foreach (var m in region.Nodes) Node(sb, g, m, "    ");
                sb.Append("  }\n");
            }

            sb.Append("  return");
            var outs = g.Outputs;
            for (int i = 0; i < outs.Length; i++)
            {
                sb.Append(i > 0 ? ", " : " ").Append(outs[i]);
                if (g.OutputName(i) is { } name) sb.Append(" \"").Append(name).Append('"');
            }
            return sb.Append(")\n").ToString();
        }

        private static void Node(StringBuilder sb, HirGraph g, NodeId n, string indent)
        {
            var op = g.Op(n);
            sb.Append(indent);
            if (g.IsDead(n))
            {
                sb.Append('~').Append(n).Append(' ').Append(op.Name).Append('\n');
                return;
            }

            int results = g.ResultCount(n);
            for (int r = 0; r < results; r++) sb.Append(r > 0 ? ", " : "").Append(g.Result(n, r));
            if (results > 0) sb.Append(" = ");
            sb.Append(op.Name);

            if (op.Name is "input" or "param" && results == 1 && g.Name(g.Result(n)) is { } name) sb.Append(" \"").Append(name).Append('"');
            if (op.Name == "const") sb.Append(' ').Append(g.ConstValue(n));
            var operands = g.Operands(n);
            for (int k = 0; k < operands.Length; k++) sb.Append(k > 0 ? ", " : " ").Append(operands[k]);
            Attrs(sb, g, n, op);

            if (results > 0) sb.Append(" :");
            for (int r = 0; r < results; r++)
            {
                var t = g.TypeOf(g.Result(n, r));
                sb.Append(r > 0 ? ", " : " ").Append(DtypeRegistry.Name(t.Dtype)).Append(g.Shapes.Format(t.Shape));
            }
            if (g.IsBackward(n)) sb.Append(" bwd");

            string scope = g.Scope(n);
            int opt = g.OptLevel(n);
            if (scope.Length > 0 || opt >= 0)
            {
                sb.Append("  ;");
                if (scope.Length > 0) sb.Append(' ').Append(scope);
                if (opt >= 0) sb.Append(" O").Append(opt);
            }
            sb.Append('\n');
        }

        private static void Attrs(StringBuilder sb, HirGraph g, NodeId n, OpSchema op)
        {
            bool first = true;
            foreach (var a in g.NodeAttrs(n))
            {
                sb.Append(first ? " {" : ", ");
                first = false;
                string? name = null;
                foreach (var spec in op.Attrs)
                    if (spec.Key == a.Key) name = spec.Name;
                sb.Append(name ?? $"#{a.Key}").Append('=');
                switch (a.Type)
                {
                    case AttrType.Int: sb.Append(a.Int()); break;
                    case AttrType.Bool: sb.Append(a.Int() != 0 ? "true" : "false"); break;
                    case AttrType.Dtype: sb.Append(Enum.IsDefined((Dtype)a.Int()) ? DtypeRegistry.Name((Dtype)a.Int()) : a.Int().ToString(CultureInfo.InvariantCulture)); break;
                    case AttrType.Float: sb.Append(Float(a.Float())); break;
                    case AttrType.String: sb.Append('"').Append(a.String()).Append('"'); break;
                    case AttrType.Ints:
                        sb.Append('[');
                        for (int i = 0; i < a.Count; i++) sb.Append(i > 0 ? ", " : "").Append(a.Int(i));
                        sb.Append(']');
                        break;
                    case AttrType.Floats:
                        sb.Append('[');
                        for (int i = 0; i < a.Count; i++) sb.Append(i > 0 ? ", " : "").Append(Float(a.Float(i)));
                        sb.Append(']');
                        break;
                }
            }
            if (!first) sb.Append('}');
        }

        private static string Float(double v)
        {
            var s = v.ToString("R", CultureInfo.InvariantCulture);
            return s.AsSpan().IndexOfAny(".EN") >= 0 || s.Contains("Infinity") ? s : s + ".0";
        }
    }
}
