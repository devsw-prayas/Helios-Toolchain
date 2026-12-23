using Helios.Compiler.Diagnostics;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Hir.Autodiff
{
    /// <summary>
    /// Reverse-mode differentiation of a forward graph. The program must return exactly one rank-0 float value, the
    /// loss, which is seeded with 1. Gradients flow back through every node that lies on a path from a param to the
    /// loss, by the rules in <see cref="GradRules"/>. Each param then gets one extra program output named
    /// <c>&lt;param&gt;.grad</c>, in param order after the loss; a param the loss does not depend on gets zeros. No
    /// optimizer step is generated and inputs get no gradient.
    /// </summary>
    /// <remarks>
    /// Backward nodes are appended to the graph and marked backward. Each takes the scope and source span of the
    /// forward node it differentiates, and its optimize level, unless the node's model declares
    /// <c>backward() = optimize_default(N)</c>, which gives level N. Gradients flow only through float values. An op without a rule on
    /// such a path is an error naming the op.
    /// </remarks>
    public static class Autodiff
    {
        /// <summary>Adds the backward pass to <paramref name="g"/>. False when an error was reported.</summary>
        /// <param name="where">Where to report a program whose result is not a loss, usually the run's backward().</param>
        public static bool Differentiate(HirGraph g, DiagnosticBag diags, SourceLocation where)
        {
            var outputs = g.Outputs;
            if (outputs.Length != 1 || g.Shapes.Dims(g.TypeOf(outputs[0]).Shape).Length != 0 ||
                !DtypeClassRegistry.IsFloat(g.TypeOf(outputs[0]).Dtype))
            {
                diags.Report("H-0600-0027", where, outputs.Length == 1
                    ? $"backward() needs forward() to return a rank-0 float loss, but it returns {Describe(g, outputs[0])}"
                    : $"backward() needs forward() to return one rank-0 float loss, but it returns {outputs.Length} values");
                return false;
            }
            var loss = outputs[0];
            int forwardNodes = g.NodeCount;

            // active: float values that depend on a param; live: values the loss depends on
            var active = new bool[g.ValueCount];
            var live = new bool[g.ValueCount];
            var parms = new List<NodeId>();
            for (int i = 0; i < forwardNodes; i++)
            {
                var n = new NodeId(i);
                if (g.IsDead(n)) continue;
                bool any = g.Op(n).Name == "param";
                if (any) parms.Add(n);
                foreach (var v in g.Operands(n)) any |= active[v.Index];
                if (!any) continue;
                for (int r = 0; r < g.ResultCount(n); r++)
                {
                    var v = g.Result(n, r);
                    active[v.Index] = DtypeClassRegistry.IsFloat(g.TypeOf(v).Dtype);
                }
            }
            live[loss.Index] = true;
            for (int i = forwardNodes - 1; i >= 0; i--)
            {
                var n = new NodeId(i);
                if (g.IsDead(n)) continue;
                bool any = false;
                for (int r = 0; r < g.ResultCount(n); r++) any |= live[g.Result(n, r).Index];
                if (any)
                    foreach (var v in g.Operands(n)) live[v.Index] = true;
            }

            var b = new GradBuilder(g);
            var grads = new ValueId[g.ValueCount];
            Array.Fill(grads, ValueId.None);
            bool Needs(ValueId v) => v.Index < active.Length && active[v.Index] && live[v.Index];
            void Give(ValueId v, ValueId grad)
            {
                var want = g.TypeOf(v);
                if (!b.Dims(grad).SequenceEqual(g.Shapes.Dims(want.Shape)))
                    throw new InvalidOperationException($"gradient of {v} has the wrong shape");
                grad = b.Cast(grad, want.Dtype);
                grads[v.Index] = grads[v.Index].IsNone ? grad : b.Add(grads[v.Index], grad);
            }

            var lossNode = g.Def(loss);
            b.Info = BackwardInfo(g, lossNode);
            grads[loss.Index] = b.Scalar(1, loss);

            var reported = new HashSet<string>(StringComparer.Ordinal);
            bool ok = true;
            for (int i = forwardNodes - 1; i >= 0; i--)
            {
                var n = new NodeId(i);
                if (g.IsDead(n) || g.Op(n).Name == "param") continue;
                var resultGrads = new ValueId[g.ResultCount(n)];
                bool hasGrad = false;
                for (int r = 0; r < resultGrads.Length; r++)
                {
                    resultGrads[r] = grads[g.Result(n, r).Index];
                    hasGrad |= !resultGrads[r].IsNone;
                }
                if (!hasGrad) continue;
                bool needed = false;
                foreach (var v in g.Operands(n)) needed |= Needs(v);
                if (!needed) continue;

                var op = g.Op(n).Name;
                b.Info = BackwardInfo(g, n);
                if (!GradRules.Rules.TryGetValue(op, out var rule))
                {
                    if (reported.Add(op))
                        diags.Report("H-0600-0028", g.Span(n), $"'{op}' has no gradient rule, so backward() cannot differentiate through it");
                    ok = false;
                    continue;
                }
                var c = new GradContext(b, n, resultGrads, Needs, Give);
                rule(c);
                if (c.Unsupported is { } why)
                {
                    diags.Report("H-0600-0028", g.Span(n), $"'{op}' cannot be differentiated here: {why}");
                    ok = false;
                }
            }
            if (!ok) return false;

            foreach (var p in parms)
            {
                var v = g.Result(p);
                b.Info = BackwardInfo(g, p);
                var grad = grads[v.Index].IsNone ? b.ZerosLike(v) : grads[v.Index];
                g.AddOutput(grad, (g.Name(v) ?? v.ToString()) + ".grad");
            }
            return true;
        }

        /// <summary>
        /// The facts of a backward node derived from <paramref name="n"/>: its scope and span, and the model's
        /// <c>optimize_default</c> level if it has one, else the forward node's optimize level.
        /// </summary>
        private static HirNodeInfo BackwardInfo(HirGraph g, NodeId n)
        {
            var info = g.Info(n);
            return info with { Backward = true, OptLevel = info.BackwardLevel >= 0 ? info.BackwardLevel : info.OptLevel };
        }

        private static string Describe(HirGraph g, ValueId v)
        {
            var t = g.TypeOf(v);
            return DtypeRegistry.Name(t.Dtype) + g.Shapes.Format(t.Shape);
        }
    }
}
