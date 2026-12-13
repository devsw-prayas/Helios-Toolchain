using System.Collections.Immutable;
using Helios.Compiler.Fir;
using Helios.Compiler.Syntax;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Kir
{
    /// <summary>A named execution dim and its size, as bound by <c>where</c> or by the shapes at a call site.</summary>
    public readonly record struct KirDim(NameId Name, long Value);

    /// <summary>
    /// One instantiation of a model: a FIR model with concrete init arguments and named-dim sizes. It holds no tree of
    /// its own, only side tables over the shared FIR: the scalar environment, and the concrete types of the params and
    /// of the <c>forward()</c> inputs, and, once <see cref="TypeChecker"/> has run, the type of every <c>forward()</c>
    /// expression. Made and cached by <see cref="KirCache"/>.
    /// </summary>
    public sealed class KirInstance
    {
        private readonly TensorType?[] _params;
        private readonly TensorType?[] _inputs;
        private readonly ImmutableArray<TensorType>[] _types;
        private KirInstance?[]? _callees;

        internal KirInstance(FirModel model, ScalarEnv scalars, ImmutableArray<KirDim> dims, TensorType?[] parameters, TensorType?[] inputs)
        {
            Model = model;
            Scalars = scalars;
            Dims = dims;
            _params = parameters;
            _inputs = inputs;
            _types = new ImmutableArray<TensorType>[model.NodeCount];
        }

        internal enum CheckState : byte { Unchecked, Busy, Done }

        internal CheckState State { get; set; }

        /// <summary>The types <c>forward()</c> returns, one per returned value; default until checked or when the
        /// return could not be typed.</summary>
        public ImmutableArray<TensorType> Result { get; internal set; }

        /// <summary>
        /// The types of FIR expression <paramref name="node"/> of <c>forward()</c>: one per output of an op, one for any
        /// other tensor, and one for a scalar operand (the rank-0 constant it becomes). Default when the expression
        /// was not typed, because it failed (reported) or depends on something that did.
        /// </summary>
        public ImmutableArray<TensorType> Types(int node) => _types[node];

        internal void SetTypes(int node, ImmutableArray<TensorType> types) => _types[node] = types;

        /// <summary>The instance that submodel call <paramref name="node"/> of <c>forward()</c> runs, or null when the call
        /// was not typed.</summary>
        public KirInstance? Callee(int node) => _callees?[node];

        internal void SetCallee(int node, KirInstance callee) => (_callees ??= new KirInstance?[Model.NodeCount])[node] = callee;

        public FirModel Model { get; }

        /// <summary>The init arguments and scalar members of this instance.</summary>
        public ScalarEnv Scalars { get; }

        /// <summary>The bound named dims, in order of first use in the <c>forward()</c> signature.</summary>
        public ImmutableArray<KirDim> Dims { get; }

        /// <summary>The type of the param held by member <paramref name="member"/>, or null when it is not a param or
        /// its type could not be worked out (reported).</summary>
        public TensorType? Param(int member) => _params[member];

        /// <summary>The type of <c>forward()</c> input <paramref name="index"/>, or null when it could not be worked out
        /// (reported, or a dim left unbound).</summary>
        public TensorType? Input(int index) => _inputs[index];

        /// <summary>The size bound to named dim <paramref name="name"/>, or null if it is not bound.</summary>
        public long? Dim(NameId name)
        {
            foreach (var d in Dims)
                if (d.Name == name) return d.Value;
            return null;
        }
    }
}
