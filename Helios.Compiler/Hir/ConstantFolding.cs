using Helios.Compiler.Fir;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Evaluates <c>add</c>, <c>sub</c>, <c>mul</c>, <c>div</c> and <c>neg</c> whose operands are all <c>const</c>
    /// nodes of the result's dtype. Arithmetic is done in that dtype, so the folded value is the one the op would give.
    /// </summary>
    /// <remarks>
    /// Left for the runtime: dtypes with no exact host arithmetic (bfloat16, float8, tf32), integer division, integer
    /// results out of range, and float results that are infinite or NaN.
    /// </remarks>
    public static class ConstantFolding
    {
        /// <summary>Returns the number of nodes folded. New consts go at the end; compact the graph afterwards.</summary>
        public static int Run(HirGraph g, int programLevel, int minLevel)
        {
            int folded = 0;
            int count = g.NodeCount;
            for (int i = 0; i < count; i++)
            {
                var n = new NodeId(i);
                if (g.IsDead(n) || HirPasses.LevelOf(g, n, programLevel) < minLevel) continue;
                if (g.Op(n).Name is not ("add" or "sub" or "mul" or "div" or "neg")) continue;

                var result = g.Result(n);
                var type = g.TypeOf(result);
                var operands = g.Operands(n);
                if (!TryConst(g, operands[0], type, out var a)) continue;
                ScalarValue b = default;
                if (operands.Length > 1 && !TryConst(g, operands[1], type, out b)) continue;
                if (Evaluate(g.Op(n).Name, a, b, type.Dtype) is not { } value) continue;

                var c = g.AddConst(value, type, new HirNodeInfo(g.Scope(n), g.OptLevel(n), g.Span(n), g.IsBackward(n)));
                g.ReplaceAllUses(result, c);
                g.Delete(n);
                folded++;
            }
            return folded;
        }

        private static bool TryConst(HirGraph g, ValueId v, HirType type, out ScalarValue value)
        {
            value = default;
            var d = g.Def(v);
            if (g.Op(d).Name != "const" || g.TypeOf(v) != type) return false;
            value = g.ConstValue(d);
            return true;
        }

        private static ScalarValue? Evaluate(string op, ScalarValue a, ScalarValue b, Dtype dtype)
        {
            switch (dtype)
            {
                case Dtype.Float64: return Finite(Float(op, a.AsFloat, b.AsFloat));
                case Dtype.Float32: return Finite((float)Float(op, (float)a.AsFloat, (float)b.AsFloat));
                // f64 has more than twice the precision of f32 and f16, so rounding its result once more is exact
                case Dtype.Float16: return Finite((double)(Half)Float(op, (double)(Half)a.AsFloat, (double)(Half)b.AsFloat));
                case Dtype.Int8 or Dtype.UInt8 or Dtype.Int16 or Dtype.Int32 or Dtype.Int64:
                    return a.IsInt && (op == "neg" || b.IsInt) ? Int(op, a.Int, b.Int, dtype) : null;
                default: return null;
            }
        }

        private static double Float(string op, double a, double b) => op switch
        {
            "add" => a + b,
            "sub" => a - b,
            "mul" => a * b,
            "div" => a / b,
            _ => -a,
        };

        private static ScalarValue? Finite(double v) => double.IsFinite(v) ? ScalarValue.OfFloat(v) : null;

        private static ScalarValue? Int(string op, long a, long b, Dtype dtype)
        {
            Int128 r;
            switch (op)
            {
                case "add": r = (Int128)a + b; break;
                case "sub": r = (Int128)a - b; break;
                case "mul": r = (Int128)a * b; break;
                case "neg": r = -(Int128)a; break;
                default: return null;
            }
            if (r < long.MinValue || r > long.MaxValue) return null;
            var v = ScalarValue.OfInt((long)r);
            return ScalarCast.Check(v, dtype) is null ? v : null;
        }
    }
}
