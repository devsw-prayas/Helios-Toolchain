using Helios.Compiler.Registry;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// A fusion pattern prepared for matching: its steps over numbered slots, one slot per value. The last step is the
    /// root, whose result is the fused op's output.
    /// </summary>
    public sealed class FusionPattern
    {
        /// <summary><see cref="TransposedB"/> marks a matmul that must have <c>transpose_b</c> set.</summary>
        internal readonly record struct Step(OpSchema Op, int[] Ins, int[] Outs, bool TransposedB);

        /// <summary>
        /// Fused ops whose table expansion does not compute what the op stands for, so bracketing a match would let a
        /// kernel and the fallback disagree.
        /// </summary>
        private static readonly HashSet<string> Unsound = new(StringComparer.Ordinal)
        {
            // expand to plain attention: the mask, window or bias is missing or wrong
            "hfx3.causal_self_attn", "hfx3.flash_attn_causal", "hfx3.sliding_window_attn",
            "hfx3.masked_scaled_dot_attn", "hfx3.flash_attn_masked", "hfx3.alibi_attn",
            // expand without the rotation of feature pairs
            "hfx3.rotary_embed", "hfx3.rotary_attn",
            // declared as reductions, expand to a division by the norm
            "hfx2.l1_norm", "hfx2.l2_norm",
            // a weight is passed where the nested op takes a bias
            "hfx3.ffn_dropout", "hfx3.ffn_swiglu", "hfx3.ffn_geglu",
            // needs a depthwise first step, which the expansion does not say
            "hfx2.separable_conv2d",
        };

        /// <summary>The usable patterns, best first: most base ops, then highest tier, then a specialized
        /// version before the op it stands for (flash_attn before scaled_dot_product_attn), then lowest opcode.</summary>
        public static IReadOnlyList<FusionPattern> All { get; } = Build();

        private FusionPattern(OpSchema op, FusionTier tier, Step[] steps, int slots, int[] inputs, int[] attrSlots)
        {
            Op = op;
            Tier = tier;
            Steps = steps;
            SlotCount = slots;
            Inputs = inputs;
            AttrSlots = attrSlots;
            StepOf = new int[slots];
            Array.Fill(StepOf, -1);
            for (int s = 0; s < steps.Length; s++)
            {
                foreach (int o in steps[s].Outs) StepOf[o] = s;
                if (HirEffects.IsCommutative(steps[s].Op)) CommutativeSteps++;
            }
        }

        public OpSchema Op { get; }
        public FusionTier Tier { get; }

        /// <summary>The optimize level that enables the tier: 2 for HFX-I, 3 for HFX-II, 4 for HFX-III.</summary>
        public int MinLevel => (int)Tier + 2;

        internal Step[] Steps { get; }
        internal int SlotCount { get; }

        /// <summary>The slot of each schema input.</summary>
        internal int[] Inputs { get; }

        /// <summary>Slots the fused op holds as attributes (the attention scale), so a match needs a constant there.</summary>
        internal int[] AttrSlots { get; }

        /// <summary>The step defining each slot, or -1 for a value from outside.</summary>
        internal int[] StepOf { get; }

        internal int CommutativeSteps { get; }

        /// <summary>The op and its steps, with <c>^T</c> for a transposed second operand: <c>hfx1.add_relu: add relu</c>.</summary>
        public override string ToString() =>
            $"{Op.Name}: {string.Join(" ", Steps.Select(s => s.TransposedB ? s.Op.Name + "^T" : s.Op.Name))}";

        private static List<FusionPattern> Build()
        {
            var all = new List<FusionPattern>();
            foreach (var (key, entry) in FusionPatternRegistry.Patterns)
            {
                var op = OpSchemaRegistry.Schemas[key];
                // A draft schema does not settle what the op means. Linear ops take weight[out, in], but expand to a
                // matmul, which takes weight[in, out].
                if (op.Review || op.Shape == ShapeRule.Linear || Unsound.Contains(key)) continue;
                var steps = FusionPatternRegistry.FullExpansions[key];
                if (Compile(op, entry.Tier, steps, foldTranspose: false) is not { } p) continue;
                all.Add(p);
                if (Compile(op, entry.Tier, steps, foldTranspose: true) is { } folded) all.Add(folded);
            }
            all.Sort((a, b) =>
            {
                int c = b.Steps.Length.CompareTo(a.Steps.Length);
                if (c == 0) c = b.Tier.CompareTo(a.Tier);
                if (c == 0) c = IsSpecialized(b.Op).CompareTo(IsSpecialized(a.Op));
                return c != 0 ? c : a.Op.Code.Value.CompareTo(b.Op.Code.Value);
            });
            return all;
        }

        /// <summary>True when the op expands to exactly one other fused op: same result, different kernel.</summary>
        private static bool IsSpecialized(OpSchema op) =>
            FusionPatternRegistry.Patterns[op.Name].ExpSteps is [var only] &&
            FusionPatternRegistry.Patterns.ContainsKey(OpSchemas.ByCode(only.Code).Name);

        /// <summary>
        /// Numbers the names of an expansion. Null when it is not a closed definition of the op: a name that is neither
        /// an input nor an attribute, an input it never reads, or a step the result does not depend on. With
        /// <paramref name="foldTranspose"/>, gives the variant where a transposed second matmul operand is written as
        /// <c>transpose_b</c> instead, or null when there is none.
        /// </summary>
        private static FusionPattern? Compile(OpSchema op, FusionTier tier, ExpansionStep[] expansion, bool foldTranspose)
        {
            var slots = new Dictionary<string, int>(StringComparer.Ordinal);
            int Slot(string name) => slots.TryGetValue(name, out int s) ? s : slots[name] = slots.Count;

            var transposed = new Dictionary<string, string>(StringComparer.Ordinal);
            var steps = new List<Step>();
            var used = new HashSet<string>(StringComparer.Ordinal) { "dst" };
            foreach (var e in expansion)
            {
                var schema = OpSchemas.ByCode(e.Code);
                int outs = FusionPatternRegistry.OutputCount(e);
                if (foldTranspose && schema.Name == "transpose")
                {
                    transposed[e.Operands[0]] = e.Operands[1];
                    continue;
                }
                var ins = e.Operands[outs..];
                bool b = false;
                if (schema.Name == "matmul" && transposed.Remove(ins[1], out var source))
                {
                    ins[1] = source;
                    b = true;
                }
                foreach (var name in ins) used.Add(name);
                steps.Add(new Step(schema, [.. ins.Select(Slot)], [.. e.Operands[..outs].Select(Slot)], b));
            }
            if (foldTranspose && (transposed.Count > 0 || !steps.Any(s => s.TransposedB))) return null;

            var defined = steps.SelectMany(s => s.Outs).ToHashSet();
            var attrSlots = new List<int>();
            foreach (var (name, slot) in slots)
            {
                if (defined.Contains(slot))
                {
                    if (!used.Contains(name)) return null;
                }
                else if (!op.Inputs.Contains(name))
                {
                    if (!op.Attrs.Any(a => a.Name == name)) return null;
                    attrSlots.Add(slot);
                }
            }
            if (op.Outputs.Length != 1 || op.Inputs.Any(i => !slots.ContainsKey(i))) return null;
            return new FusionPattern(op, tier, [.. steps], slots.Count, [.. op.Inputs.Select(i => slots[i])], [.. attrSlots]);
        }

        private static class OpSchemas
        {
            private static readonly Dictionary<uint, OpSchema> Index = OpSchemaRegistry.Schemas.Values.ToDictionary(s => s.Code.Value);
            public static OpSchema ByCode(OpCode code) => Index[code.Value];
        }
    }
}
