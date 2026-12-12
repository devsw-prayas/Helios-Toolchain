using System.Collections.Immutable;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Syntax;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Kir
{
    /// <summary>
    /// Makes model instances and keeps one per distinct (model, init arguments, named-dim sizes), so identical
    /// instantiations are worked out once. Scalar environments are shared the same way, keyed by (model, init
    /// arguments), and every <see cref="ScalarEnv.Child"/> comes from here.
    /// </summary>
    /// <remarks>
    /// Problems are reported when an instance is first made: a param dim that depends on init arguments and is not a
    /// positive integer (H-0400-0008). Everything the resolver already reported yields a null type here, silently.
    /// </remarks>
    public sealed class KirCache
    {
        private readonly FirProgram _program;
        private readonly DiagnosticBag _diags;
        private readonly Dictionary<Key, ScalarEnv> _envs = [];
        private readonly Dictionary<Key, KirInstance> _instances = [];
        private readonly Dictionary<ScalarEnv, Dictionary<FirDim, long?>> _dimSizes = [];
        private readonly ImmutableArray<NameId>?[] _dimNames;

        public KirCache(FirProgram program, DiagnosticBag diags)
        {
            _program = program;
            _diags = diags;
            _dimNames = new ImmutableArray<NameId>?[program.Models.Length];
        }

        /// <summary>Number of distinct instances made so far.</summary>
        public int Count => _instances.Count;

        /// <summary>The instance the <c>run</c> statement names, or null when the program has no run.</summary>
        public KirInstance? Entry()
        {
            if (_program.Run is not { } run) return null;
            var dims = new KirDim[run.Where.Length];
            int n = 0;
            foreach (var w in run.Where)
                if (w.Value is { } v) dims[n++] = new KirDim(w.Name, v);
            return Instance(run.Model, run.Args, dims.AsSpan(0, n));
        }

        /// <summary>
        /// The instance of model <paramref name="model"/> for these init arguments (already of the parameters' types,
        /// null where one failed) and named-dim sizes. Bindings for names the <c>forward()</c> signature does not use
        /// are ignored.
        /// </summary>
        public KirInstance Instance(int model, ImmutableArray<ScalarValue?> args, ReadOnlySpan<KirDim> bindings)
        {
            var fir = _program.Models[model];
            var names = DimNames(model);
            var values = new long?[names.Length];
            for (int i = 0; i < names.Length; i++)
                foreach (var b in bindings)
                    if (b.Name == names[i]) { values[i] = b.Value; break; }

            var key = new Key(model, args, values);
            if (_instances.TryGetValue(key, out var done)) return done;

            var env = Scalars(model, args);
            var dims = ImmutableArray.CreateBuilder<KirDim>(names.Length);
            for (int i = 0; i < names.Length; i++)
                if (values[i] is { } v) dims.Add(new KirDim(names[i], v));
            var bound = dims.ToImmutable();

            var parameters = new TensorType?[fir.Members.Length];
            for (int i = 0; i < fir.Members.Length; i++)
                if (fir.Members[i] is FirParamMember p) parameters[i] = Resolve(p.Type, env, bound);

            var inputs = new TensorType?[fir.Inputs.Length];
            for (int i = 0; i < fir.Inputs.Length; i++)
                if (fir.Inputs[i].Type is { } t) inputs[i] = Resolve(t, env, bound);

            var inst = new KirInstance(fir, env, bound, parameters, inputs);
            _instances.Add(key, inst);
            return inst;
        }

        /// <summary>The scalar environment of model <paramref name="model"/> for these init arguments, made once.</summary>
        public ScalarEnv Scalars(int model, ImmutableArray<ScalarValue?> args)
        {
            var key = new Key(model, args, []);
            if (_envs.TryGetValue(key, out var env)) return env;
            env = new ScalarEnv(_program, _program.Models[model], args, _diags, this);
            _envs.Add(key, env);
            return env;
        }

        /// <summary>The type of the param held by member <paramref name="member"/> of <paramref name="env"/>'s model,
        /// or null when it cannot be worked out (reported).</summary>
        public TensorType? ParamType(ScalarEnv env, int member) =>
            env.Model.Members[member] is FirParamMember p ? Resolve(p.Type, env, []) : null;

        /// <summary>The size of a dim given by an init parameter or scalar member in <paramref name="env"/>, or null
        /// when it is not a positive integer (reported once).</summary>
        public long? DimSize(ScalarEnv env, FirDim d) => d switch
        {
            FirConstDim c => c.Value > 0 ? c.Value : null,
            FirInitParamDim or FirMemberDim => Size(env, d),
            _ => throw new ArgumentException($"{d.GetType().Name} has no size of its own", nameof(d)),
        };

        /// <summary>
        /// A declared type with every dim made concrete, or null when the dtype is missing or a dim cannot be worked
        /// out. Only a dim that depends on init arguments is reported here; the resolver reported the rest.
        /// </summary>
        private TensorType? Resolve(FirTensorType t, ScalarEnv env, ImmutableArray<KirDim> dims)
        {
            var shape = ImmutableArray.CreateBuilder<long>(t.Dims.Length);
            bool ok = t.Dtype is not null;
            foreach (var d in t.Dims)
            {
                long? size = d switch
                {
                    FirConstDim c => c.Value > 0 ? c.Value : null,
                    FirInitParamDim or FirMemberDim => Size(env, d),
                    FirNamedDim n => Bound(dims, n.Name),
                    _ => throw new InvalidOperationException($"unknown dim {d.GetType().Name}"),
                };
                if (size is { } s) shape.Add(s);
                else ok = false;
            }
            return ok ? new TensorType(t.Dtype!.Value, shape.MoveToImmutable()) : null;
        }

        /// <summary>
        /// The size of a dim given by an init parameter or a scalar member. Memoized per environment, since several
        /// instances (differing only in named dims) share one, and a bad size must be reported once.
        /// </summary>
        private long? Size(ScalarEnv env, FirDim d)
        {
            if (!_dimSizes.TryGetValue(env, out var sizes)) _dimSizes[env] = sizes = [];
            if (sizes.TryGetValue(d, out var done)) return done;

            var v = d is FirInitParamDim p ? env.Arg(p.Index) : env.Member(((FirMemberDim)d).Member);
            long? size = null;
            if (v is { } x) // null: failed and reported
            {
                if (x.IsInt && x.Int > 0) size = x.Int;
                else env.Report("H-0400-0008", d.Span, $"dimension {x} is not a positive integer");
            }
            sizes[d] = size;
            return size;
        }

        private static long? Bound(ImmutableArray<KirDim> dims, NameId name)
        {
            foreach (var b in dims)
                if (b.Name == name) return b.Value;
            return null;
        }

        /// <summary>The named dims of a model's <c>forward()</c> signature, in order of first use.</summary>
        private ImmutableArray<NameId> DimNames(int model)
        {
            if (_dimNames[model] is { } done) return done;
            var names = ImmutableArray.CreateBuilder<NameId>();
            foreach (var p in _program.Models[model].Inputs)
            {
                if (p.Type is not { } t) continue;
                foreach (var d in t.Dims)
                    if (d is FirNamedDim n && !names.Contains(n.Name)) names.Add(n.Name);
            }
            var result = names.ToImmutable();
            _dimNames[model] = result;
            return result;
        }

        private readonly struct Key(int model, ImmutableArray<ScalarValue?> args, long?[] dims) : IEquatable<Key>
        {
            private readonly int _model = model;
            private readonly ImmutableArray<ScalarValue?> _args = args;
            private readonly long?[] _dims = dims;

            public bool Equals(Key o)
            {
                if (_model != o._model || _args.Length != o._args.Length || _dims.Length != o._dims.Length) return false;
                for (int i = 0; i < _args.Length; i++)
                    if (!_args[i].Equals(o._args[i])) return false;
                for (int i = 0; i < _dims.Length; i++)
                    if (_dims[i] != o._dims[i]) return false;
                return true;
            }

            public override bool Equals(object? obj) => obj is Key k && Equals(k);

            public override int GetHashCode()
            {
                var h = new HashCode();
                h.Add(_model);
                foreach (var a in _args) h.Add(a);
                foreach (var d in _dims) h.Add(d);
                return h.ToHashCode();
            }
        }
    }
}
