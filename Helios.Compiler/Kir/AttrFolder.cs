using Helios.Compiler.Fir;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Kir
{
    /// <summary>
    /// Folds the attributes of an op call in one model instance into the <see cref="OpAttrs"/> that shape and dtype
    /// inference read.
    /// </summary>
    public static class AttrFolder
    {
        /// <summary>
        /// Evaluates every written attribute of <paramref name="call"/> in <paramref name="env"/> and checks it
        /// against its type: an int attribute needs an int, a float one takes either and stores a float, and a bool
        /// one needs 0 or 1. Attributes that were not written keep their schema default. Returns null when any value
        /// fails or a required attribute is missing (both reported); range checks belong to shape inference.
        /// </summary>
        public static OpAttrs? Fold(FirOpCall call, ScalarEnv env)
        {
            var op = call.Op;
            var values = new AttrValue?[op.Attrs.Length];
            var written = new bool[op.Attrs.Length];
            bool ok = true;
            foreach (var attr in call.Attrs)
            {
                int i = IndexOf(op, attr.Spec);
                written[i] = true;
                if (Value(attr, env) is { } v) values[i] = v;
                else ok = false;
            }

            // A required attribute that was not written, or whose value the resolver rejected, was already reported.
            for (int i = 0; i < op.Attrs.Length; i++)
                if (op.Attrs[i].Required && !written[i]) ok = false;

            return ok ? new OpAttrs(op, values) : null;
        }

        private static AttrValue? Value(FirAttr attr, ScalarEnv env)
        {
            var spec = attr.Spec;
            var exprs = attr.Values;
            switch (spec.Type)
            {
                case AttrType.Int or AttrType.Bool:
                {
                    if (Int(spec, exprs[0], env) is not { } i) return null;
                    return spec.Type == AttrType.Int ? AttrValue.Int(i) : AttrValue.Bool(i != 0);
                }
                case AttrType.Float:
                    return Float(exprs[0], env) is { } f ? AttrValue.Float(f) : null;
                case AttrType.Ints:
                {
                    var list = new long[exprs.Length];
                    bool ok = true;
                    for (int i = 0; i < exprs.Length; i++)
                    {
                        if (Int(spec, exprs[i], env) is { } x) list[i] = x;
                        else ok = false;
                    }
                    return ok ? AttrValue.OfInts(list) : null;
                }
                case AttrType.Floats:
                {
                    var list = new double[exprs.Length];
                    bool ok = true;
                    for (int i = 0; i < exprs.Length; i++)
                    {
                        if (Float(exprs[i], env) is { } x) list[i] = x;
                        else ok = false;
                    }
                    return ok ? AttrValue.OfFloats(list) : null;
                }
                default:
                    // The resolver rejects attribute types HDS cannot write, so none reach the FIR.
                    throw new InvalidOperationException($"attribute '{spec.Name}' of type {spec.Type} in the FIR");
            }
        }

        /// <summary>An int, or for a bool attribute 0 or 1. A constant of the wrong type was already reported by the
        /// resolver, so only values that depend on init parameters are reported here.</summary>
        private static long? Int(AttrSpec spec, FirExpr e, ScalarEnv env)
        {
            if (env.Eval(e) is not { } v) return null;
            bool ok = v.IsInt && (spec.Type != AttrType.Bool || v.Int is 0 or 1);
            if (ok) return v.Int;
            if (e is not FirConst)
                env.Report("H-0400-0004", e.Span, spec.Type == AttrType.Bool
                    ? $"attribute '{spec.Name}' is a bool and needs 0 or 1, got {v}"
                    : $"attribute '{spec.Name}' needs an int, got {v}");
            return null;
        }

        private static double? Float(FirExpr e, ScalarEnv env) => env.Eval(e)?.AsFloat;

        private static int IndexOf(OpSchema op, AttrSpec spec)
        {
            var attrs = op.Attrs;
            for (int i = 0; i < attrs.Length; i++)
                if (ReferenceEquals(attrs[i], spec)) return i;
            throw new InvalidOperationException($"attribute '{spec.Name}' is not one of {op.Name}'s");
        }
    }
}
