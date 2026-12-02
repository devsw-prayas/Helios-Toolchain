using System.Collections.Frozen;
using Helios.Compiler.Registry;

namespace Helios.Compiler.Fir
{
    /// <summary>Which instruction family an op belongs to, from its subset.</summary>
    public enum OpFamily : byte { Base, Fusion, ControlFlow, AutoDiff, Other }

    /// <summary>
    /// Maps the op names HDS source uses to op schemas. Base ops are called by their plain name (<c>matmul</c>).
    /// Extension ops are registered with a namespace (<c>hadx.grad</c>, <c>hfx2.linear_relu</c>) and may be called
    /// either qualified or by the plain name when only one namespace defines it.
    /// </summary>
    public static class OpLookup
    {
        /// <summary>Extension namespaces that may qualify an op name in source.</summary>
        public static readonly FrozenSet<string> Namespaces = new[] { "hfx1", "hfx2", "hfx3", "hcx", "hadx" }.ToFrozenSet(StringComparer.Ordinal);

        // Instructions the compiler generates itself; source never calls them.
        private static readonly FrozenSet<string> Internal = new[] { "input", "param", "const" }.ToFrozenSet(StringComparer.Ordinal);

        // Plain name → schema, or null when more than one namespace defines the name.
        private static readonly FrozenDictionary<string, OpSchema?> Plain = BuildPlain();

        private static FrozenDictionary<string, OpSchema?> BuildPlain()
        {
            var map = new Dictionary<string, OpSchema?>(StringComparer.Ordinal);
            foreach (var (name, schema) in OpSchemaRegistry.Schemas)
            {
                if (Internal.Contains(name)) continue;
                int dot = name.IndexOf('.');
                if (dot < 0)
                {
                    map[name] = schema; // a base name always wins
                    continue;
                }
                var plain = name[(dot + 1)..];
                if (OpSchemaRegistry.Schemas.ContainsKey(plain)) continue;
                map[plain] = map.ContainsKey(plain) ? null : schema;
            }
            return map.ToFrozenDictionary(StringComparer.Ordinal);
        }

        public enum Result : byte { Found, Unknown, Ambiguous }

        /// <summary>Looks up a plain op name such as <c>matmul</c> or <c>grad</c>.</summary>
        public static Result Find(string name, out OpSchema? schema)
        {
            schema = null;
            if (!Plain.TryGetValue(name, out var s)) return Result.Unknown;
            if (s is null) return Result.Ambiguous;
            schema = s;
            return Result.Found;
        }

        /// <summary>Looks up <c>ns.name</c>, e.g. <c>hfx2.add_relu</c>.</summary>
        public static Result FindQualified(string ns, string name, out OpSchema? schema)
        {
            schema = null;
            if (!OpSchemaRegistry.Schemas.TryGetValue(ns + "." + name, out var s)) return Result.Unknown;
            schema = s;
            return Result.Found;
        }

        /// <summary>The namespaces under which a plain name is defined, for the ambiguity message.</summary>
        public static IEnumerable<string> QualifiedNames(string plain)
        {
            foreach (var ns in Namespaces)
                if (OpSchemaRegistry.Schemas.ContainsKey(ns + "." + plain)) yield return ns + "." + plain;
        }

        public static OpFamily FamilyOf(OpCode code) => code.Subset switch
        {
            <= 0x13 => OpFamily.Base,
            >= 0x14 and <= 0x16 => OpFamily.Fusion,
            0x17 => OpFamily.ControlFlow,
            >= 0x20 and <= 0x25 => OpFamily.AutoDiff,
            _ => OpFamily.Other,
        };

        /// <summary>Subset 12 holds the random-number ops.</summary>
        public static bool IsRandom(OpCode code) => code.Subset == 0x12;
    }
}
