using Helios.Compiler.Registry;

namespace Helios.Compiler.Typing
{
    /// <summary>
    /// The folded attribute values of one op use. <c>values</c> is aligned with <see cref="OpSchema.Attrs"/>; a null
    /// entry (or a null array) means the attribute was not written and its schema default applies.
    /// </summary>
    public readonly struct OpAttrs(OpSchema op, AttrValue?[]? values)
    {
        private readonly OpSchema _op = op;
        private readonly AttrValue?[]? _values = values;

        /// <summary>Every attribute takes its schema default.</summary>
        public static OpAttrs Defaults(OpSchema op) => new(op, null);

        /// <summary>True when the op's schema declares the attribute.</summary>
        public bool Has(string name) => IndexOf(name) >= 0;

        /// <summary>The written value, else the default. A required attribute without a value is an internal error:
        /// the resolver reports missing attributes before shapes are inferred.</summary>
        public AttrValue Get(string name)
        {
            int i = IndexOf(name);
            if (i < 0) throw new InvalidOperationException($"{_op.Name} has no attribute '{name}'");
            var v = _values is not null && i < _values.Length ? _values[i] : null;
            return v ?? _op.Attrs[i].Default ?? throw new InvalidOperationException($"{_op.Name}.{name} has no value");
        }

        /// <summary>The value written for attribute <paramref name="index"/> of the schema, or null when it takes its default.</summary>
        public AttrValue? Written(int index) => _values is not null && index < _values.Length ? _values[index] : null;

        public OpSchema Op => _op;

        public long Int(string name) => Get(name).Ints[0];
        public bool Bool(string name) => Get(name).Ints[0] != 0;
        public ReadOnlySpan<long> Ints(string name) => Get(name).Ints;

        private int IndexOf(string name)
        {
            var attrs = _op.Attrs;
            for (int i = 0; i < attrs.Length; i++)
                if (attrs[i].Name == name) return i;
            return -1;
        }
    }
}
