using Helios.Compiler.Hir;
using Helios.Compiler.Hir.Autodiff;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Tests.Hir
{
    /// <summary>A dense tensor of doubles, row-major.</summary>
    public sealed record Tensor(long[] Dims, double[] Data)
    {
        public static long Numel(ReadOnlySpan<long> dims)
        {
            long n = 1;
            foreach (var d in dims) n *= d;
            return n;
        }

        public double Scalar => Data.Length == 1 ? Data[0] : throw new InvalidOperationException("not a scalar");
    }

    /// <summary>
    /// A slow reference evaluator for HIR graphs, in double precision whatever the dtypes say, for checking gradient
    /// rules against finite differences. Inputs and params are supplied by name; the output shape of every node comes
    /// from its HIR type, so shape-only ops are copies.
    /// </summary>
    public static class HirInterpreter
    {
        public static Tensor[] Run(HirGraph g, IReadOnlyDictionary<string, Tensor> bindings)
        {
            var values = new Tensor?[g.ValueCount];
            for (int i = 0; i < g.NodeCount; i++)
            {
                var n = new NodeId(i);
                if (g.IsDead(n)) continue;
                var ops = g.Operands(n);
                var args = new Tensor[ops.Length];
                for (int k = 0; k < args.Length; k++) args[k] = values[ops[k].Index] ?? throw new InvalidOperationException($"{ops[k]} undefined at n{i}\n{HirPrinter.Print(g)}");
                if (g.ResultCount(n) > 1)
                {
                    // split, chunk, unstack: consecutive pieces along the axis
                    var src = args[0];
                    int axis = GradContext.Axis(Attrs(g, n).Int("axis"), src.Dims.Length);
                    long start = 0;
                    for (int ri = 0; ri < g.ResultCount(n); ri++)
                    {
                        var v = g.Result(n, ri);
                        var rd = g.Shapes.Dims(g.TypeOf(v).Shape).ToArray();
                        long len = rd.Length == src.Dims.Length ? rd[axis] : 1;
                        var piece = Narrow(src, axis, start, len);
                        values[v.Index] = new Tensor(rd, piece.Data);
                        start += len;
                    }
                    continue;
                }
                var result = g.Result(n);
                var dims = g.Shapes.Dims(g.TypeOf(result).Shape).ToArray();
                values[result.Index] = Eval(g, n, args, dims, bindings);
            }
            var outs = g.Outputs;
            var r = new Tensor[outs.Length];
            for (int i = 0; i < r.Length; i++) r[i] = values[outs[i].Index]!;
            return r;
        }

        private static Tensor Eval(HirGraph g, NodeId n, Tensor[] x, long[] dims, IReadOnlyDictionary<string, Tensor> bindings)
        {
            var name = g.Op(n).Name;
            var a = Attrs(g, n);
            switch (name)
            {
                case "input" or "param":
                {
                    var t = bindings[g.Name(g.Result(n))!];
                    if (!t.Dims.AsSpan().SequenceEqual(dims)) throw new InvalidOperationException($"{g.Name(g.Result(n))}: wrong shape");
                    return t;
                }
                case "const":
                {
                    var c = g.ConstValue(n);
                    return new Tensor(dims, [c.IsInt ? c.Int : c.Float]);
                }

                case "identity" or "cast" or "reshape" or "flatten" or "squeeze" or "unsqueeze":
                    return new Tensor(dims, x[0].Data);
                case "expand" or "expand_as":
                    return new Tensor(dims, Broadcast(x[0], dims));

                case "neg": return Map(x[0], v => -v);
                case "abs": return Map(x[0], Math.Abs);
                case "sign": return Map(x[0], v => Math.Sign(v));
                case "exp": return Map(x[0], Math.Exp);
                case "log": return Map(x[0], Math.Log);
                case "sqrt": return Map(x[0], Math.Sqrt);
                case "rsqrt": return Map(x[0], v => 1 / Math.Sqrt(v));
                case "sin": return Map(x[0], Math.Sin);
                case "cos": return Map(x[0], Math.Cos);
                case "tanh": return Map(x[0], Math.Tanh);
                case "erf": return Map(x[0], Erf);
                case "relu": return Map(x[0], v => v > 0 ? v : 0);
                case "sigmoid": return Map(x[0], Sigmoid);
                case "swish": return Map(x[0], v => v * Sigmoid(v));
                case "gelu":
                    return a.Int("approximate") == 0
                        ? Map(x[0], v => 0.5 * v * (1 + Erf(v / Math.Sqrt(2))))
                        : Map(x[0], v => 0.5 * v * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v))));

                case "leaky_relu":
                {
                    double k = a.Get("negative_slope").Floats[0];
                    return Map(x[0], v => v > 0 ? v : k * v);
                }
                case "elu":
                {
                    double al = a.Get("alpha").Floats[0];
                    return Map(x[0], v => v > 0 ? v : al * (Math.Exp(v) - 1));
                }
                case "selu":
                    return Map(x[0], v => 1.0507009873554804934193349852946 * (v > 0 ? v : 1.6732632423543772848170429916717 * (Math.Exp(v) - 1)));
                case "softplus":
                {
                    double beta = a.Get("beta").Floats[0], th = a.Get("threshold").Floats[0];
                    return Map(x[0], v => beta * v > th ? v : Math.Log(1 + Math.Exp(beta * v)) / beta);
                }
                case "softsign": return Map(x[0], v => v / (1 + Math.Abs(v)));
                case "relu6": return Map(x[0], v => Math.Clamp(v, 0, 6));
                case "hardsigmoid": return Map(x[0], v => Math.Clamp(v + 3, 0, 6) / 6);
                case "hardswish": return Map(x[0], v => v * Math.Clamp(v + 3, 0, 6) / 6);
                case "floor": return Map(x[0], Math.Floor);
                case "ceil": return Map(x[0], Math.Ceiling);
                case "round": return Map(x[0], v => Math.Round(v, MidpointRounding.ToEven));
                case "log2": return Map(x[0], Math.Log2);
                case "log10": return Map(x[0], Math.Log10);
                case "tan": return Map(x[0], Math.Tan);
                case "asin": return Map(x[0], Math.Asin);
                case "acos": return Map(x[0], Math.Acos);
                case "atan": return Map(x[0], Math.Atan);
                case "sinh": return Map(x[0], Math.Sinh);
                case "cosh": return Map(x[0], Math.Cosh);
                case "clamp":
                {
                    var lo = Broadcast(x[1], dims);
                    var hi = Broadcast(x[2], dims);
                    var r = new double[lo.Length];
                    for (int i = 0; i < r.Length; i++) r[i] = Math.Min(Math.Max(x[0].Data[i], lo[i]), hi[i]);
                    return new Tensor(dims, r);
                }
                case "eq": return Zip(x, dims, (p, q) => p == q ? 1 : 0);
                case "dot":
                {
                    double sdot = 0;
                    for (int i = 0; i < x[0].Data.Length; i++) sdot += x[0].Data[i] * x[1].Data[i];
                    return new Tensor(dims, [sdot]);
                }
                case "outer": return Build(dims, i => x[0].Data[i[0]] * x[1].Data[i[1]]);

                case "concat" or "stack":
                {
                    int axis = GradContext.Axis(a.Int("axis"), dims.Length);
                    return Build(dims, i =>
                    {
                        long at = i[axis];
                        foreach (var t in x)
                        {
                            long len = name == "stack" ? 1 : t.Dims[axis];
                            if (at < len)
                            {
                                var src = (long[])i.Clone();
                                if (name == "stack") src = [.. src.Take(axis), .. src.Skip(axis + 1)];
                                else src[axis] = at;
                                return At(t, src);
                            }
                            at -= len;
                        }
                        throw new InvalidOperationException("concat index");
                    });
                }
                case "narrow":
                {
                    int axis = GradContext.Axis(a.Int("axis"), dims.Length);
                    long start = a.Int("start");
                    if (start < 0) start += x[0].Dims[axis];
                    return Narrow(x[0], axis, start, a.Int("length"));
                }
                case "slice":
                {
                    var st = a.Ints("starts").ToArray();
                    var ax = a.Ints("axes").ToArray();
                    var step = a.Ints("steps").ToArray();
                    var offset = new long[dims.Length];
                    var stride = Enumerable.Repeat(1L, dims.Length).ToArray();
                    for (int k = 0; k < st.Length; k++)
                    {
                        int axis = ax.Length > 0 ? GradContext.Axis(ax[k], dims.Length) : k;
                        long d = x[0].Dims[axis];
                        offset[axis] = Math.Clamp(st[k] < 0 ? st[k] + d : st[k], 0, d);
                        if (step.Length > 0) stride[axis] = step[k];
                    }
                    return Build(dims, i => At(x[0], [.. i.Select((v, d) => offset[d] + v * stride[d])]));
                }
                case "pad":
                {
                    var pads = a.Ints("pads").ToArray();
                    double fill = a.Get("value").Floats[0];
                    return Build(dims, i =>
                    {
                        var src = new long[i.Length];
                        for (int d = 0; d < i.Length; d++)
                        {
                            src[d] = i[d] - pads[2 * d];
                            if (src[d] < 0 || src[d] >= x[0].Dims[d]) return fill;
                        }
                        return At(x[0], src);
                    });
                }
                case "tile" or "repeat":
                {
                    int lead = dims.Length - x[0].Dims.Length;
                    return Build(dims, i => At(x[0], [.. x[0].Dims.Select((d, k) => i[k + lead] % d)]));
                }
                case "roll":
                {
                    var shifts = a.Ints("shifts").ToArray();
                    var ax = a.Ints("axes").ToArray();
                    if (ax.Length == 0)
                    {
                        var flat = x[0].Data;
                        long sh = ((shifts[0] % flat.Length) + flat.Length) % flat.Length;
                        var r = new double[flat.Length];
                        for (long i = 0; i < r.Length; i++) r[(i + sh) % r.Length] = flat[i];
                        return new Tensor(dims, r);
                    }
                    return Build(dims, i =>
                    {
                        var src = (long[])i.Clone();
                        for (int k = 0; k < ax.Length; k++)
                        {
                            int axis = GradContext.Axis(ax[k], dims.Length);
                            src[axis] = (((i[axis] - shifts[k]) % dims[axis]) + dims[axis]) % dims[axis];
                        }
                        return At(x[0], src);
                    });
                }

                case "add": return Zip(x, dims, (p, q) => p + q);
                case "sub": return Zip(x, dims, (p, q) => p - q);
                case "mul": return Zip(x, dims, (p, q) => p * q);
                case "div": return Zip(x, dims, (p, q) => p / q);
                case "pow": return Zip(x, dims, Math.Pow);
                case "gt": return Zip(x, dims, (p, q) => p > q ? 1 : 0);
                case "ge": return Zip(x, dims, (p, q) => p >= q ? 1 : 0);
                case "lt": return Zip(x, dims, (p, q) => p < q ? 1 : 0);
                case "where":
                {
                    var c = Broadcast(x[0], dims);
                    var p = Broadcast(x[1], dims);
                    var q = Broadcast(x[2], dims);
                    var r = new double[c.Length];
                    for (int i = 0; i < r.Length; i++) r[i] = c[i] != 0 ? p[i] : q[i];
                    return new Tensor(dims, r);
                }
                case "masked_fill":
                {
                    var m = Broadcast(x[1], dims);
                    var r = (double[])x[0].Data.Clone();
                    for (int i = 0; i < r.Length; i++) if (m[i] != 0) r[i] = x[2].Scalar;
                    return new Tensor(dims, r);
                }

                case "matmul" or "batch_matmul":
                    return MatMul(x[0], x[1], a.Bool("transpose_a"), a.Bool("transpose_b"), dims);
                case "transpose":
                {
                    int rank = x[0].Dims.Length;
                    var perm = Enumerable.Range(0, rank).ToArray();
                    int i0 = GradContext.Axis(a.Int("dim0"), rank), i1 = GradContext.Axis(a.Int("dim1"), rank);
                    (perm[i0], perm[i1]) = (perm[i1], perm[i0]);
                    return Permute(x[0], perm);
                }
                case "permute":
                    return Permute(x[0], [.. a.Ints("perm").ToArray().Select(p => GradContext.Axis(p, x[0].Dims.Length))]);

                case "reduce_max" or "reduce_min" or "reduce_l1" or "reduce_l2":
                {
                    var axes = ReduceAxes(a.Ints("axes"), x[0].Dims.Length);
                    var keep = (long[])x[0].Dims.Clone();
                    foreach (var ax in axes) keep[ax] = 1;
                    var acc = new double[Tensor.Numel(keep)];
                    Array.Fill(acc, name switch { "reduce_max" => double.NegativeInfinity, "reduce_min" => double.PositiveInfinity, _ => 0 });
                    ForEach(x[0].Dims, (i, flat) =>
                    {
                        long dst = 0;
                        for (int d = 0; d < keep.Length; d++) dst = dst * keep[d] + (keep[d] == 1 ? 0 : i[d]);
                        double v = x[0].Data[flat];
                        acc[dst] = name switch
                        {
                            "reduce_max" => Math.Max(acc[dst], v),
                            "reduce_min" => Math.Min(acc[dst], v),
                            "reduce_l1" => acc[dst] + Math.Abs(v),
                            _ => acc[dst] + v * v,
                        };
                    });
                    if (name == "reduce_l2") for (int i = 0; i < acc.Length; i++) acc[i] = Math.Sqrt(acc[i]);
                    return new Tensor(dims, acc);
                }
                case "reduce_sum" or "reduce_mean":
                {
                    var axes = ReduceAxes(a.Ints("axes"), x[0].Dims.Length);
                    var s = Sum(x[0], axes);
                    if (name == "reduce_mean")
                    {
                        long count = 1;
                        foreach (var ax in axes) count *= x[0].Dims[ax];
                        for (int i = 0; i < s.Data.Length; i++) s.Data[i] /= count;
                    }
                    return new Tensor(dims, s.Data);
                }
                case "softmax" or "log_softmax":
                {
                    int axis = GradContext.Axis(a.Int("axis"), x[0].Dims.Length);
                    var e = Map(x[0], Math.Exp);
                    var s = Broadcast(Sum(e, [axis]), dims);
                    var r = new double[s.Length];
                    for (int i = 0; i < r.Length; i++) r[i] = name == "softmax" ? e.Data[i] / s[i] : x[0].Data[i] - Math.Log(s[i]);
                    return new Tensor(dims, r);
                }
                case "layernorm" or "rmsnorm":
                {
                    int first = GradContext.Axis(a.Int("axis"), dims.Length);
                    var axes = Enumerable.Range(first, dims.Length - first).ToArray();
                    long count = 1;
                    foreach (var ax in axes) count *= dims[ax];
                    double eps = a.Get("eps").Floats[0];
                    var data = (double[])x[0].Data.Clone();
                    if (name == "layernorm")
                    {
                        var mean = Broadcast(Sum(x[0], axes), dims);
                        for (int i = 0; i < data.Length; i++) data[i] -= mean[i] / count;
                    }
                    var sq = Broadcast(Sum(Map(new Tensor(dims, data), v => v * v), axes), dims);
                    for (int i = 0; i < data.Length; i++) data[i] /= Math.Sqrt(sq[i] / count + eps);
                    if (x.Length > 1)
                    {
                        var gamma = Broadcast(x[1], dims);
                        for (int i = 0; i < data.Length; i++) data[i] *= gamma[i];
                    }
                    if (x.Length > 2)
                    {
                        var beta = Broadcast(x[2], dims);
                        for (int i = 0; i < data.Length; i++) data[i] += beta[i];
                    }
                    return new Tensor(dims, data);
                }
                default:
                    throw new NotSupportedException($"the interpreter has no '{name}'");
            }
        }

        private static OpAttrs Attrs(HirGraph g, NodeId n)
        {
            var op = g.Op(n);
            var values = new Registry.AttrValue?[op.Attrs.Length];
            foreach (var at in g.NodeAttrs(n))
            {
                ushort key = at.Key;
                int i = Array.FindIndex(op.Attrs, s => s.Key == key);
                var ints = new long[at.Type is Registry.AttrType.Float or Registry.AttrType.Floats or Registry.AttrType.String ? 0 : at.Count];
                for (int k = 0; k < ints.Length; k++) ints[k] = at.Int(k);
                var floats = new double[at.Type is Registry.AttrType.Float or Registry.AttrType.Floats ? at.Count : 0];
                for (int k = 0; k < floats.Length; k++) floats[k] = at.Float(k);
                values[i] = new Registry.AttrValue(at.Type, ints, floats, at.Type == Registry.AttrType.String ? at.String() : null);
            }
            return new OpAttrs(op, values);
        }

        /// <summary>Visits every index of <paramref name="dims"/> with its flat offset.</summary>
        private static void ForEach(long[] dims, Action<long[], long> visit)
        {
            var idx = new long[dims.Length];
            long total = Tensor.Numel(dims);
            for (long flat = 0; flat < total; flat++)
            {
                long rem = flat;
                for (int d = dims.Length - 1; d >= 0; d--)
                {
                    idx[d] = rem % dims[d];
                    rem /= dims[d];
                }
                visit(idx, flat);
            }
        }

        /// <summary>A tensor of <paramref name="dims"/> whose element at each index is <paramref name="f"/>(index).</summary>
        private static Tensor Build(long[] dims, Func<long[], double> f)
        {
            var r = new double[Tensor.Numel(dims)];
            ForEach(dims, (i, flat) => r[flat] = f(i));
            return new Tensor(dims, r);
        }

        private static double At(Tensor t, long[] idx)
        {
            long s = 0;
            for (int d = 0; d < t.Dims.Length; d++) s = s * t.Dims[d] + idx[d];
            return t.Data[s];
        }

        private static Tensor Narrow(Tensor t, int axis, long start, long length)
        {
            var dims = (long[])t.Dims.Clone();
            dims[axis] = length;
            return Build(dims, i =>
            {
                var src = (long[])i.Clone();
                src[axis] += start;
                return At(t, src);
            });
        }

        private static double Sigmoid(double v) => 1 / (1 + Math.Exp(-v));

        /// <summary>erf by its Taylor series; |error| below 1e-9 for |x| &lt; 4, and erf is within 2e-8 of ±1 beyond.</summary>
        public static double Erf(double x)
        {
            if (Math.Abs(x) >= 4) return Math.Sign(x);
            double sum = 0, term = x;
            for (int k = 0; k < 200; k++)
            {
                double add = term / (2 * k + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17) break;
                term *= -x * x / (k + 1);
            }
            return 2 / Math.Sqrt(Math.PI) * sum;
        }

        private static Tensor Map(Tensor t, Func<double, double> f)
        {
            var r = new double[t.Data.Length];
            for (int i = 0; i < r.Length; i++) r[i] = f(t.Data[i]);
            return new Tensor(t.Dims, r);
        }

        private static Tensor Zip(Tensor[] x, long[] dims, Func<double, double, double> f)
        {
            var p = Broadcast(x[0], dims);
            var q = Broadcast(x[1], dims);
            var r = new double[p.Length];
            for (int i = 0; i < r.Length; i++) r[i] = f(p[i], q[i]);
            return new Tensor(dims, r);
        }

        /// <summary>Numpy broadcasting of <paramref name="t"/> to <paramref name="dims"/>.</summary>
        public static double[] Broadcast(Tensor t, long[] dims)
        {
            long total = Tensor.Numel(dims);
            var r = new double[total];
            int lead = dims.Length - t.Dims.Length;
            var idx = new long[dims.Length];
            for (long flat = 0; flat < total; flat++)
            {
                long rem = flat;
                for (int d = dims.Length - 1; d >= 0; d--)
                {
                    idx[d] = rem % dims[d];
                    rem /= dims[d];
                }
                long src = 0;
                for (int d = 0; d < t.Dims.Length; d++)
                    src = src * t.Dims[d] + (t.Dims[d] == 1 ? 0 : idx[d + lead]);
                r[flat] = t.Data[src];
            }
            return r;
        }

        /// <summary>Sums over <paramref name="axes"/>, keeping them as 1s.</summary>
        private static Tensor Sum(Tensor t, IReadOnlyCollection<int> axes)
        {
            var outDims = (long[])t.Dims.Clone();
            foreach (var ax in axes) outDims[ax] = 1;
            var r = new double[Tensor.Numel(outDims)];
            var idx = new long[t.Dims.Length];
            for (long flat = 0; flat < t.Data.Length; flat++)
            {
                long rem = flat;
                for (int d = t.Dims.Length - 1; d >= 0; d--)
                {
                    idx[d] = rem % t.Dims[d];
                    rem /= t.Dims[d];
                }
                long dst = 0;
                for (int d = 0; d < outDims.Length; d++) dst = dst * outDims[d] + (outDims[d] == 1 ? 0 : idx[d]);
                r[dst] += t.Data[flat];
            }
            return new Tensor(outDims, r);
        }

        private static int[] ReduceAxes(ReadOnlySpan<long> axes, int rank)
        {
            if (axes.Length == 0) return [.. Enumerable.Range(0, rank)];
            var r = new int[axes.Length];
            for (int i = 0; i < r.Length; i++) r[i] = GradContext.Axis(axes[i], rank);
            return r;
        }

        private static Tensor Permute(Tensor t, int[] perm)
        {
            var dims = perm.Select(p => t.Dims[p]).ToArray();
            var r = new double[t.Data.Length];
            var idx = new long[dims.Length];
            for (long flat = 0; flat < r.Length; flat++)
            {
                long rem = flat;
                for (int d = dims.Length - 1; d >= 0; d--)
                {
                    idx[d] = rem % dims[d];
                    rem /= dims[d];
                }
                var src = new long[dims.Length];
                for (int d = 0; d < dims.Length; d++) src[perm[d]] = idx[d];
                long s = 0;
                for (int d = 0; d < dims.Length; d++) s = s * t.Dims[d] + src[d];
                r[flat] = t.Data[s];
            }
            return new Tensor(dims, r);
        }

        private static Tensor MatMul(Tensor a, Tensor b, bool ta, bool tb, long[] dims)
        {
            int rank = dims.Length;
            if (ta) a = Permute(a, SwapLast(a.Dims.Length));
            if (tb) b = Permute(b, SwapLast(b.Dims.Length));
            long m = a.Dims[^2], k = a.Dims[^1], n = b.Dims[^1];
            var batch = dims[..(rank - 2)];
            var pa = Broadcast(a, [.. batch, m, k]);
            var pb = Broadcast(b, [.. batch, k, n]);
            long count = Tensor.Numel(batch);
            var r = new double[count * m * n];
            for (long bi = 0; bi < count; bi++)
                for (long i = 0; i < m; i++)
                    for (long j = 0; j < n; j++)
                    {
                        double s = 0;
                        for (long q = 0; q < k; q++) s += pa[bi * m * k + i * k + q] * pb[bi * k * n + q * n + j];
                        r[bi * m * n + i * n + j] = s;
                    }
            return new Tensor(dims, r);
        }

        private static int[] SwapLast(int rank)
        {
            var p = Enumerable.Range(0, rank).ToArray();
            (p[^1], p[^2]) = (p[^2], p[^1]);
            return p;
        }
    }
}
