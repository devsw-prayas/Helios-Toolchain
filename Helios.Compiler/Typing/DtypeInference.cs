using System.Collections.Frozen;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Typing
{
    /// <summary>
    /// Derives an op's output dtypes from its input dtypes, following the op's <see cref="DtypeClass"/> and the
    /// <see cref="DtypeRole"/> of each input. Dtypes are strict: a combination with no row in the class's table is an
    /// error, and nothing is promoted.
    /// </summary>
    /// <remarks>
    /// The output dtype is chosen from the row's allowed outputs: the destination's type hint if there is one, else
    /// the dtype of the first <see cref="DtypeRole.Result"/> input (such as a bias) if allowed, else the row's default.
    /// </remarks>
    public static class DtypeInference
    {
        private static readonly FrozenDictionary<Dtype, string> Names =
            DtypeRegistry.DTypeRegistry.ToFrozenDictionary(kv => (Dtype)kv.Value, kv => kv.Key);

        /// <summary>The dtype's source spelling, e.g. <c>float16</c>.</summary>
        public static string Name(Dtype d) => Names[d];

        /// <summary>
        /// Infers <paramref name="outputCount"/> output dtypes into <paramref name="outputs"/> (cleared first) and the
        /// accumulate dtype, which is null when the op does not accumulate. Returns null on success.
        /// </summary>
        /// <param name="hints">Optional dtype per output, from the destination's type hint; may be shorter than the outputs.</param>
        /// <param name="outputCount">How many outputs the use has; for variadic outputs this comes from shape inference.</param>
        /// <exception cref="InvalidOperationException">The class is <see cref="DtypeClass.Declared"/>, which has no inference.</exception>
        public static TypeCheckError? Infer(OpSchema op, ReadOnlySpan<Dtype> inputs, OpAttrs attrs, ReadOnlySpan<Dtype?> hints,
            int outputCount, List<Dtype> outputs, out Dtype? accumulate)
        {
            outputs.Clear();
            accumulate = null;
            if (op.Dtype == DtypeClass.Declared) throw new InvalidOperationException($"{op.Name}: declared dtypes have no inference");

            var e = CheckFixedRoles(op, inputs);
            if (e is not null || op.Dtype == DtypeClass.None) return e;

            Dtype result;
            Dtype? hint = hints.Length > 0 ? hints[0] : null;
            if (op.Dtype == DtypeClass.FromAttr)
            {
                e = FromAttr(op, attrs, hint, out result);
            }
            else if (op.Dtype == DtypeClass.Index && FirstData(op, inputs.Length, 0) < 0)
            {
                result = Dtype.Int64;
                if (hint is { } h && h != result) e = CannotProduce(op, h, [result]);
            }
            else
            {
                e = FromRows(op, inputs, hint, out result, out accumulate);
            }
            if (e is not null)
            {
                accumulate = null;
                return e;
            }

            e = CheckResultRoles(op, inputs, result);
            if (e is not null)
            {
                accumulate = null;
                return e;
            }

            for (int i = 0; i < outputCount; i++)
            {
                var d = op.Dtype == DtypeClass.TopK && i == 1 ? Dtype.Int64 : result;
                if (i > 0 && i < hints.Length && hints[i] is { } h && h != d)
                {
                    outputs.Clear();
                    accumulate = null;
                    return CannotProduce(op, h, [d]);
                }
                outputs.Add(d);
            }
            return null;
        }

        private static DtypeRole RoleOf(OpSchema op, int input) =>
            op.InputRoles.Length == 0 ? DtypeRole.Any : op.InputRoles[Math.Min(input, op.InputRoles.Length - 1)];

        private static int FirstData(OpSchema op, int count, int skip)
        {
            for (int i = 0; i < count; i++)
                if (RoleOf(op, i) == DtypeRole.Data && skip-- == 0) return i;
            return -1;
        }

        private static string InputName(OpSchema op, int i) => op.Inputs[Math.Min(i, op.Inputs.Length - 1)];

        /// <summary>Roles that do not depend on the chosen output: index, bool, int and float inputs.</summary>
        private static TypeCheckError? CheckFixedRoles(OpSchema op, ReadOnlySpan<Dtype> x)
        {
            for (int i = 0; i < x.Length; i++)
            {
                var d = x[i];
                string? want = RoleOf(op, i) switch
                {
                    DtypeRole.Index when d is not (Dtype.Int32 or Dtype.Int64) => "int32 or int64",
                    DtypeRole.Bool when d != Dtype.Bool => "bool",
                    DtypeRole.Int when !DtypeClassRegistry.IsInt(d) => "an integer dtype",
                    DtypeRole.Float when !DtypeClassRegistry.IsFloat(d) => "a float dtype",
                    _ => null,
                };
                if (want is not null)
                    return new TypeCheckError(TypeCheckError.InvalidDtype, i, null,
                        $"{op.Name}'s {InputName(op, i)} must be {want}, got {Name(d)}");
            }
            return null;
        }

        /// <summary>Result inputs must have the output dtype; a mask may also be bool.</summary>
        private static TypeCheckError? CheckResultRoles(OpSchema op, ReadOnlySpan<Dtype> x, Dtype result)
        {
            for (int i = 0; i < x.Length; i++)
            {
                var role = RoleOf(op, i);
                if (role == DtypeRole.Result && x[i] != result)
                    return new TypeCheckError(TypeCheckError.DtypeMismatch, i, null,
                        $"{op.Name}'s {InputName(op, i)} must match the output dtype {Name(result)}, got {Name(x[i])}");
                if (role == DtypeRole.Mask && x[i] != result && x[i] != Dtype.Bool)
                    return new TypeCheckError(TypeCheckError.DtypeMismatch, i, null,
                        $"{op.Name}'s {InputName(op, i)} must be bool or the output dtype {Name(result)}, got {Name(x[i])}");
            }
            return null;
        }

        /// <summary>The <c>dtype</c> attribute if the op has one, else the hint, else f32. Ops without the attribute
        /// make floats (random values, sinusoidal embeddings).</summary>
        private static TypeCheckError? FromAttr(OpSchema op, OpAttrs attrs, Dtype? hint, out Dtype result)
        {
            if (attrs.Has("dtype"))
            {
                result = (Dtype)attrs.Get("dtype").Ints[0];
                if (hint is { } h && h != result) return CannotProduce(op, h, [result]);
                return null;
            }
            result = hint ?? Dtype.Float32;
            if (!DtypeClassRegistry.IsFloat(result))
                return CannotProduce(op, result, DtypeClassRegistry.Floats);
            return null;
        }

        private static TypeCheckError? FromRows(OpSchema op, ReadOnlySpan<Dtype> x, Dtype? hint, out Dtype result, out Dtype? accumulate)
        {
            result = default;
            accumulate = null;
            int ia = FirstData(op, x.Length, 0);
            if (ia < 0) throw new InvalidOperationException($"{op.Name}: dtype class {op.Dtype} has no data input");
            bool mma = op.Dtype == DtypeClass.Mma;
            int ib = mma ? FirstData(op, x.Length, 1) : ia;
            if (ib < 0) throw new InvalidOperationException($"{op.Name}: Mma needs two data inputs");
            Dtype a = x[ia], b = x[ib];

            // Data inputs past the operand(s) share the first operand's dtype.
            for (int i = 0; i < x.Length; i++)
                if (i != ia && i != ib && RoleOf(op, i) == DtypeRole.Data && x[i] != a)
                    return new TypeCheckError(TypeCheckError.DtypeMismatch, i, null,
                        $"{op.Name}'s {InputName(op, i)} must be {Name(a)} like {InputName(op, ia)}, got {Name(x[i])}");

            if (!DtypeClassRegistry.TryFind(op.Dtype, a, b, out var row))
            {
                string what = mma ? $"{Name(a)} x {Name(b)}" : Name(a);
                int at = mma && DtypeClassRegistry.TryFind(op.Dtype, a, a, out _) ? ib : ia;
                return new TypeCheckError(TypeCheckError.InvalidDtype, at, null, $"{op.Name} does not support {what} inputs");
            }

            if (hint is { } h)
            {
                if (Array.IndexOf(row.Outputs, h) < 0) return CannotProduce(op, h, row.Outputs, a);
                result = h;
            }
            else
            {
                result = row.Outputs[0];
                for (int i = 0; i < x.Length; i++)
                    if (RoleOf(op, i) == DtypeRole.Result)
                    {
                        if (Array.IndexOf(row.Outputs, x[i]) >= 0) result = x[i];
                        break;
                    }
            }
            accumulate = row.Accumulate;
            return null;
        }

        private static TypeCheckError CannotProduce(OpSchema op, Dtype wanted, Dtype[] allowed, Dtype? from = null)
        {
            var list = string.Join(", ", allowed.Select(Name));
            var src = from is { } f ? $" from {Name(f)} inputs" : "";
            return new TypeCheckError(TypeCheckError.InvalidDtype, -1, null,
                $"{op.Name} cannot produce {Name(wanted)}{src}; it can produce {list}");
        }
    }
}
