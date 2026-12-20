using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Typing;

namespace Helios.Compiler.Hir
{
    /// <summary>
    /// Finds fused ops in a graph, greedily: patterns are tried from largest to smallest, each over all nodes in order,
    /// and a node joins at most one region.
    /// </summary>
    /// <remarks>
    /// A match needs all of these:
    /// <list type="bullet">
    /// <item>the ops and operands of the pattern, in either order for commutative ops;</item>
    /// <item>every result but the last used only inside the region, and not returned by the program;</item>
    /// <item>an optimize level on every node that enables the pattern's tier;</item>
    /// <item>no attribute that the fused op cannot express: one it lacks must have its default value;</item>
    /// <item>the fused op's own shape and dtype rules giving the type the region produces.</item>
    /// </list>
    /// </remarks>
    public sealed class FusionMatcher
    {
        private readonly HirGraph _g;
        private readonly int _programLevel;
        private readonly int[] _regionOf;
        private readonly bool[] _isOutput;
        private readonly List<FusionRegion> _regions = [];

        // the match being tried
        private FusionPattern _p = null!;
        private ValueId[] _slots = [];
        private NodeId[] _nodes = [];
        private int _swaps;
        private readonly Dictionary<string, AttrValue> _attrs = new(StringComparer.Ordinal);

        private FusionMatcher(HirGraph g, int programLevel)
        {
            _g = g;
            _programLevel = programLevel;
            _regionOf = new int[g.NodeCount];
            Array.Fill(_regionOf, -1);
            _isOutput = new bool[g.ValueCount];
            foreach (var o in g.Outputs) _isOutput[o.Index] = true;
        }

        /// <summary>Plans the fusions of <paramref name="g"/>, whose nodes must be in definition-before-use order.</summary>
        public static FusionPlan Run(HirGraph g, int programLevel)
        {
            var m = new FusionMatcher(g, programLevel);
            foreach (var p in FusionPattern.All)
                for (int i = 0; i < g.NodeCount; i++)
                    m.TryRoot(p, new NodeId(i));
            return new FusionPlan(m._regionOf, m._regions);
        }

        private void TryRoot(FusionPattern p, NodeId root)
        {
            if (!Available(p, root) || _g.Op(root) != p.Steps[^1].Op) return;
            _p = p;
            if (_slots.Length < p.SlotCount) _slots = new ValueId[p.SlotCount];
            if (_nodes.Length < p.Steps.Length) _nodes = new NodeId[p.Steps.Length];

            // each bit swaps the operands of one commutative step
            for (_swaps = 0; _swaps < 1 << p.CommutativeSteps; _swaps++)
            {
                Array.Fill(_slots, ValueId.None);
                Array.Fill(_nodes, NodeId.None);
                _attrs.Clear();
                if (!MatchStep(p.Steps.Length - 1, root) || !IsClosed() || !FitsSchema()) continue;

                var nodes = _nodes[..p.Steps.Length];
                Array.Sort(nodes, (a, b) => a.Index.CompareTo(b.Index));
                foreach (var n in nodes) _regionOf[n.Index] = _regions.Count;
                _regions.Add(new FusionRegion(p.Op, nodes));
                return;
            }
        }

        private bool Available(FusionPattern p, NodeId n) =>
            !_g.IsDead(n) && _regionOf[n.Index] < 0 && HirPasses.LevelOf(_g, n, _programLevel) >= p.MinLevel;

        private bool MatchStep(int index, NodeId n)
        {
            var step = _p.Steps[index];
            if (_g.Op(n) != step.Op || !Available(_p, n)) return false;
            var operands = _g.Operands(n);
            if (operands.Length != step.Ins.Length || _g.ResultCount(n) != step.Outs.Length) return false;
            for (int i = 0; i < _p.Steps.Length; i++)
                if (_nodes[i] == n) return false;
            _nodes[index] = n;
            if (!MatchAttrs(step, n)) return false;

            for (int i = 0; i < step.Outs.Length; i++)
            {
                ref var slot = ref _slots[step.Outs[i]];
                if (!slot.IsNone && slot != _g.Result(n, i)) return false;
                slot = _g.Result(n, i);
            }

            bool swap = IsSwapped(index);
            for (int i = 0; i < operands.Length; i++)
            {
                int s = step.Ins[swap ? 1 - i : i];
                var v = operands[i];
                if (!_slots[s].IsNone)
                {
                    if (_slots[s] != v) return false;
                    continue;
                }
                _slots[s] = v;
                if (_p.StepOf[s] >= 0 && !MatchStep(_p.StepOf[s], _g.Def(v))) return false;
            }
            return true;
        }

        private bool IsSwapped(int index)
        {
            if (!HirEffects.IsCommutative(_p.Steps[index].Op)) return false;
            int bit = 0;
            for (int i = 0; i < index; i++)
                if (HirEffects.IsCommutative(_p.Steps[i].Op)) bit++;
            return (_swaps >> bit & 1) != 0;
        }

        // ── Attributes ────────────────────────────────────────────────

        /// <summary>Collects the attributes the fused op shares with this step, and checks the rest are defaults.</summary>
        private bool MatchAttrs(FusionPattern.Step step, NodeId n)
        {
            foreach (var spec in step.Op.Attrs)
            {
                AttrValue? value = null;
                foreach (var a in _g.NodeAttrs(n))
                    if (a.Key == spec.Key) value = Read(a);
                value ??= spec.Default;
                if (value is null) return false;

                if (step.TransposedB && spec.Name == "transpose_b")
                {
                    if (value.Ints[0] == 0) return false;
                    continue;
                }
                if (Find(_p.Op, spec.Name) is { } fused && fused.Type == spec.Type)
                {
                    if (_attrs.TryGetValue(spec.Name, out var other) && !Same(other, value)) return false;
                    _attrs[spec.Name] = value;
                }
                else if (spec.Default is null || !Same(Normalized(spec, spec.Default, n), Normalized(spec, value, n))) return false;
            }
            return true;
        }

        private static AttrSpec? Find(OpSchema op, string name)
        {
            foreach (var a in op.Attrs)
                if (a.Name == name) return a;
            return null;
        }

        /// <summary>A negative axis counted from the front, so -1 and rank-1 compare equal.</summary>
        private AttrValue Normalized(AttrSpec spec, AttrValue v, NodeId n)
        {
            if (spec.Name is not ("axis" or "dim0" or "dim1") || v.Type != AttrType.Int || v.Ints[0] >= 0) return v;
            return AttrValue.Int(v.Ints[0] + _g.Shapes.Rank(_g.TypeOf(_g.Operands(n)[0]).Shape));
        }

        private static bool Same(AttrValue a, AttrValue b) =>
            a.Type == b.Type && a.Str == b.Str && a.Ints.AsSpan().SequenceEqual(b.Ints) && a.Floats.AsSpan().SequenceEqual(b.Floats);

        private static AttrValue Read(HirAttr a)
        {
            if (a.Type == AttrType.String) return AttrValue.String(a.String());
            bool isFloat = a.Type is AttrType.Float or AttrType.Floats;
            var ints = new long[isFloat ? 0 : a.Count];
            var floats = new double[isFloat ? a.Count : 0];
            for (int i = 0; i < ints.Length; i++) ints[i] = a.Int(i);
            for (int i = 0; i < floats.Length; i++) floats[i] = a.Float(i);
            return new AttrValue(a.Type, ints, floats, null);
        }

        // ── Whole-match checks ────────────────────────────────────────

        private bool InMatch(NodeId n) => _nodes.AsSpan(0, _p.Steps.Length).Contains(n);

        /// <summary>Only the root's results leave the region, outside values come from outside, and all agree on forward or backward.</summary>
        private bool IsClosed()
        {
            int root = _p.Steps.Length - 1;
            for (int s = 0; s <= root; s++)
            {
                var n = _nodes[s];
                if (n.IsNone || _g.IsBackward(n) != _g.IsBackward(_nodes[root])) return false;
                if (s == root) continue;
                for (int r = 0; r < _g.ResultCount(n); r++)
                {
                    var v = _g.Result(n, r);
                    if (_isOutput[v.Index]) return false;
                    foreach (var u in _g.Uses(v))
                        if (!InMatch(u.Node)) return false;
                }
            }
            for (int s = 0; s < _p.SlotCount; s++)
                if (_p.StepOf[s] < 0 && InMatch(_g.Def(_slots[s]))) return false;
            foreach (int s in _p.AttrSlots)
                if (_g.Op(_g.Def(_slots[s])).Name != "const") return false;
            return true;
        }

        /// <summary>Types the fused op on the matched operands: it must accept them and give the root's type.</summary>
        private bool FitsSchema()
        {
            var op = _p.Op;
            var shapes = new ImmutableArray<long>[_p.Inputs.Length];
            var dtypes = new Dtype[_p.Inputs.Length];
            for (int i = 0; i < shapes.Length; i++)
            {
                var t = _g.TypeOf(_slots[_p.Inputs[i]]);
                shapes[i] = [.. _g.Shapes.Dims(t.Shape)];
                dtypes[i] = t.Dtype;
            }
            var values = new AttrValue?[op.Attrs.Length];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = _attrs.GetValueOrDefault(op.Attrs[i].Name);
                if (values[i] is null && op.Attrs[i].Required) return false;
            }
            var attrs = new OpAttrs(op, values);
            var result = _g.TypeOf(_g.Result(_nodes[_p.Steps.Length - 1]));

            var outShapes = new List<ImmutableArray<long>>();
            if (ShapeInference.Infer(op, shapes, attrs, outShapes) is not null) return false;
            if (outShapes.Count != 1 || !outShapes[0].AsSpan().SequenceEqual(_g.Shapes.Dims(result.Shape))) return false;
            var outDtypes = new List<Dtype>();
            return DtypeInference.Infer(op, dtypes, attrs, [result.Dtype], 1, outDtypes, out _) is null && outDtypes[0] == result.Dtype;
        }
    }
}
