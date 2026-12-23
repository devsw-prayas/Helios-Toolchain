using Helios.Compiler.Core;
using Helios.Compiler.Fir;
using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Hir
{
    /// <summary>The dtype and interned shape of one HIR value.</summary>
    public readonly record struct HirType(Dtype Dtype, ShapeId Shape);

    /// <summary>
    /// The cold facts recorded for a node: its inlining scope (<c>blocks.3.attn</c>, empty at the top level), the
    /// enclosing <c>#pragma optimize</c> level (-1 outside any region), its source location, whether it belongs to
    /// the backward pass, and the level the generated backward of this node should get (N of the model's
    /// <c>backward() = optimize_default(N)</c>, -1 when the model has none).
    /// </summary>
    public readonly record struct HirNodeInfo(string Scope, int OptLevel, SourceLocation Span, bool Backward = false, int BackwardLevel = -1);

    /// <summary>One use of a value: operand <see cref="Operand"/> of node <see cref="Node"/>.</summary>
    public readonly record struct HirUse(NodeId Node, int Operand);

    /// <summary>
    /// The HGraph HIR of one program: a flat SSA graph of op nodes in struct-of-arrays form. Each node has an
    /// <see cref="OpSchema"/>, an operand range, a contiguous range of result values and an attribute block; each
    /// value has its defining node and result index, a type and a list of uses. Nodes are kept in an order where every
    /// definition comes before its uses.
    /// </summary>
    /// <remarks>
    /// Within a pass the arenas only grow: a deleted node is a tombstone and its handles stay valid.
    /// <see cref="Compact"/> drops tombstones and renumbers, so handles do not survive it. Cold data (scope, optimize
    /// level, source span) sits in side columns that hot passes never read.
    /// </remarks>
    public sealed class HirGraph
    {
        [Flags]
        private enum NodeFlags : byte { None = 0, Dead = 1, Backward = 2 }

        // nodes, hot
        private readonly GrowableArray<OpSchema> _op = new(256);
        private readonly GrowableArray<int> _firstOperand = new(256);
        private readonly GrowableArray<int> _operandCount = new(256);
        private readonly GrowableArray<int> _firstResult = new(256);
        private readonly GrowableArray<int> _resultCount = new(256);
        private readonly GrowableArray<uint> _attrs = new(256);
        private readonly GrowableArray<RegionId> _region = new(256);
        private readonly GrowableArray<NodeFlags> _flags = new(256);

        // nodes, cold
        private readonly GrowableArray<int> _scope = new(256);
        private readonly GrowableArray<int> _optLevel = new(256);
        private readonly GrowableArray<SourceLocation> _span = new(256);
        private readonly GrowableArray<int> _backwardLevel = new(256);

        // values
        private readonly GrowableArray<NodeId> _def = new(256);
        private readonly GrowableArray<int> _resultIndex = new(256);
        private readonly GrowableArray<HirType> _type = new(256);
        private readonly GrowableArray<int> _name = new(256);
        private readonly GrowableArray<int> _useHead = new(256);

        // operand slots; slot s is also use record s in its value's doubly linked use list
        private readonly GrowableArray<ValueId> _operand = new(512);
        private readonly GrowableArray<NodeId> _operandNode = new(512);
        private readonly GrowableArray<int> _useNext = new(512);
        private readonly GrowableArray<int> _usePrev = new(512);

        private readonly GrowableArray<ValueId> _outputs = new(4);
        private readonly GrowableArray<int> _outputNames = new(4);
        private readonly Dictionary<int, ScalarValue> _consts = [];

        private readonly List<string> _strings;
        private readonly Dictionary<string, int> _stringIds;

        public HirGraph() : this(new HirShapePool(), new HirAttrPool(), [""], new() { [""] = 0 }) { }

        private HirGraph(HirShapePool shapes, HirAttrPool attrs, List<string> strings, Dictionary<string, int> stringIds)
        {
            Shapes = shapes;
            Attrs = attrs;
            _strings = strings;
            _stringIds = stringIds;
        }

        public HirShapePool Shapes { get; }
        public HirAttrPool Attrs { get; }

        /// <summary>Nodes, tombstones included.</summary>
        public int NodeCount => _op.Count;

        public int ValueCount => _def.Count;

        public int LiveNodeCount
        {
            get
            {
                int n = 0;
                foreach (var f in _flags.Span) if ((f & NodeFlags.Dead) == 0) n++;
                return n;
            }
        }

        /// <summary>The values the program returns, in order.</summary>
        public ReadOnlySpan<ValueId> Outputs => _outputs.Span;

        public HirType Type(Dtype dtype, ReadOnlySpan<long> dims) => new(dtype, Shapes.Intern(dims));

        // ── Building ──────────────────────────────────────────────────

        /// <summary>
        /// Appends a node and its results. Every operand must already be defined by a live node. Arity is not checked
        /// here; <see cref="HirVerifier"/> does that.
        /// </summary>
        public NodeId AddNode(OpSchema op, ReadOnlySpan<ValueId> operands, ReadOnlySpan<HirType> results, uint attrs, in HirNodeInfo info)
        {
            var node = new NodeId(_op.Count);
            _op.Add(op);
            _firstOperand.Add(_operand.Count);
            _operandCount.Add(operands.Length);
            _firstResult.Add(_def.Count);
            _resultCount.Add(results.Length);
            _attrs.Add(attrs);
            _region.Add(RegionId.Root);
            _flags.Add(info.Backward ? NodeFlags.Backward : NodeFlags.None);
            _scope.Add(Intern(info.Scope));
            _optLevel.Add(info.OptLevel);
            _span.Add(info.Span);
            _backwardLevel.Add(info.BackwardLevel);

            foreach (var v in operands)
            {
                if ((uint)v.Index >= (uint)_def.Count) throw new ArgumentException($"operand {v} is not defined");
                int slot = _operand.Add(v);
                _operandNode.Add(node);
                _useNext.Add(-1);
                _usePrev.Add(-1);
                Link(slot, v);
            }
            for (int i = 0; i < results.Length; i++)
            {
                _def.Add(node);
                _resultIndex.Add(i);
                _type.Add(results[i]);
                _name.Add(0);
                _useHead.Add(-1);
            }
            return node;
        }

        /// <summary>Appends a <c>const</c> node holding <paramref name="value"/> and returns its result.</summary>
        public ValueId AddConst(ScalarValue value, HirType type, in HirNodeInfo info)
        {
            var node = AddNode(OpSchemaRegistry.Schemas["const"], [], [type], HirAttrPool.None, info);
            _consts[node.Index] = value;
            return Result(node);
        }

        /// <summary>Appends a program result; <paramref name="name"/>, if given, names the output tensor.</summary>
        public void AddOutput(ValueId v, string? name = null)
        {
            _outputs.Add(v);
            _outputNames.Add(name is null ? 0 : Intern(name));
        }

        /// <summary>The name given to output <paramref name="i"/> by <see cref="AddOutput"/>, or null.</summary>
        public string? OutputName(int i) => _outputNames[i] == 0 ? null : _strings[_outputNames[i]];

        /// <summary>Gives a value a name, such as the hierarchical name of a param (<c>attn.w_q</c>) or an input.</summary>
        public void SetName(ValueId v, string name) => _name[v.Index] = Intern(name);

        // ── Nodes ─────────────────────────────────────────────────────

        public OpSchema Op(NodeId n) => _op[n.Index];

        public ReadOnlySpan<ValueId> Operands(NodeId n) => _operand.Span.Slice(_firstOperand[n.Index], _operandCount[n.Index]);

        public int ResultCount(NodeId n) => _resultCount[n.Index];

        public ValueId Result(NodeId n, int i = 0)
        {
            if ((uint)i >= (uint)_resultCount[n.Index]) throw new ArgumentOutOfRangeException(nameof(i));
            return new ValueId(_firstResult[n.Index] + i);
        }

        public uint AttrOffset(NodeId n) => _attrs[n.Index];

        public HirAttrPool.Enumerator NodeAttrs(NodeId n) => Attrs.Read(_attrs[n.Index]);

        public RegionId Region(NodeId n) => _region[n.Index];

        public bool IsDead(NodeId n) => (_flags[n.Index] & NodeFlags.Dead) != 0;

        public bool IsBackward(NodeId n) => (_flags[n.Index] & NodeFlags.Backward) != 0;

        /// <summary>The inlining scope, empty for nodes of the entry model.</summary>
        public string Scope(NodeId n) => _strings[_scope[n.Index]];

        /// <summary>The enclosing <c>#pragma optimize</c> level, or -1.</summary>
        public int OptLevel(NodeId n) => _optLevel[n.Index];

        public SourceLocation Span(NodeId n) => _span[n.Index];

        /// <summary>The optimize level for the backward of <paramref name="n"/>, or -1.</summary>
        public int BackwardLevel(NodeId n) => _backwardLevel[n.Index];

        /// <summary>All cold facts of <paramref name="n"/>, to give a node that replaces or derives from it.</summary>
        public HirNodeInfo Info(NodeId n) =>
            new(_strings[_scope[n.Index]], _optLevel[n.Index], _span[n.Index], IsBackward(n), _backwardLevel[n.Index]);

        /// <summary>The value of a <c>const</c> node.</summary>
        public ScalarValue ConstValue(NodeId n) =>
            _consts.TryGetValue(n.Index, out var v) ? v : throw new ArgumentException($"{n} is not a const node");

        // ── Values ────────────────────────────────────────────────────

        public NodeId Def(ValueId v) => _def[v.Index];

        public int ResultIndex(ValueId v) => _resultIndex[v.Index];

        public HirType TypeOf(ValueId v) => _type[v.Index];

        /// <summary>The name given by <see cref="SetName"/>, or null.</summary>
        public string? Name(ValueId v) => _name[v.Index] == 0 ? null : _strings[_name[v.Index]];

        public bool HasUses(ValueId v) => _useHead[v.Index] >= 0;

        public UseEnumerator Uses(ValueId v) => new(this, _useHead[v.Index]);

        public ref struct UseEnumerator
        {
            private readonly HirGraph _g;
            private int _next;

            internal UseEnumerator(HirGraph g, int head)
            {
                _g = g;
                _next = head;
                Current = default;
            }

            public HirUse Current { get; private set; }

            public readonly UseEnumerator GetEnumerator() => this;

            public bool MoveNext()
            {
                if (_next < 0) return false;
                var node = _g._operandNode[_next];
                Current = new HirUse(node, _next - _g._firstOperand[node.Index]);
                _next = _g._useNext[_next];
                return true;
            }
        }

        // ── Rewriting ─────────────────────────────────────────────────

        /// <summary>Makes every use of <paramref name="old"/>, graph outputs included, use <paramref name="replacement"/>.</summary>
        public void ReplaceAllUses(ValueId old, ValueId replacement)
        {
            if (old == replacement) return;
            if (_type[old.Index] != _type[replacement.Index])
                throw new InvalidOperationException($"cannot replace {old} with {replacement}: types differ");
            int slot = _useHead[old.Index];
            while (slot >= 0)
            {
                int next = _useNext[slot];
                _operand[slot] = replacement;
                Link(slot, replacement);
                slot = next;
            }
            _useHead[old.Index] = -1;
            var outs = _outputs.Span;
            for (int i = 0; i < outs.Length; i++)
                if (outs[i] == old) outs[i] = replacement;
        }

        /// <summary>Points operand <paramref name="index"/> of <paramref name="n"/> at <paramref name="v"/>.</summary>
        public void SetOperand(NodeId n, int index, ValueId v)
        {
            if ((uint)index >= (uint)_operandCount[n.Index]) throw new ArgumentOutOfRangeException(nameof(index));
            int slot = _firstOperand[n.Index] + index;
            Unlink(slot);
            _operand[slot] = v;
            Link(slot, v);
        }

        /// <summary>Turns <paramref name="n"/> into a tombstone. Its results must have no uses left.</summary>
        public void Delete(NodeId n)
        {
            if (IsDead(n)) return;
            for (int i = 0; i < _resultCount[n.Index]; i++)
            {
                var r = Result(n, i);
                if (HasUses(r) || _outputs.Span.Contains(r)) throw new InvalidOperationException($"{n} result {r} is still used");
            }
            int first = _firstOperand[n.Index];
            for (int s = first; s < first + _operandCount[n.Index]; s++) Unlink(s);
            _flags[n.Index] |= NodeFlags.Dead;
        }

        /// <summary>
        /// Returns a copy without tombstones, renumbered, with nodes reordered where needed so every definition comes
        /// before its uses. The pools are shared with this graph, which should not be used afterwards.
        /// </summary>
        public HirGraph Compact()
        {
            var g = new HirGraph(Shapes, Attrs, _strings, _stringIds);
            var map = new int[ValueCount];
            Array.Fill(map, -1);
            var buf = new ValueId[8];
            foreach (var n in TopologicalOrder())
            {
                var src = Operands(n);
                if (buf.Length < src.Length) buf = new ValueId[src.Length * 2];
                var mapped = buf.AsSpan(0, src.Length);
                for (int i = 0; i < src.Length; i++) mapped[i] = new ValueId(map[src[i].Index]);
                int first = _firstResult[n.Index], count = _resultCount[n.Index];
                var types = _type.Span.Slice(first, count);
                var copy = g.AddNode(_op[n.Index], mapped, types, _attrs[n.Index], Info(n));
                g._region[copy.Index] = _region[n.Index];
                if (_consts.TryGetValue(n.Index, out var c)) g._consts[copy.Index] = c;
                for (int i = 0; i < count; i++)
                {
                    map[first + i] = g._firstResult[copy.Index] + i;
                    g._name[map[first + i]] = _name[first + i];
                }
            }
            for (int i = 0; i < _outputs.Count; i++)
            {
                g._outputs.Add(new ValueId(map[_outputs[i].Index]));
                g._outputNames.Add(_outputNames[i]);
            }
            return g;
        }

        /// <summary>Live nodes, each after the definitions of its operands; otherwise in their current order.</summary>
        private List<NodeId> TopologicalOrder()
        {
            var order = new List<NodeId>(NodeCount);
            var state = new byte[NodeCount]; // 0 new, 1 on the stack, 2 placed
            var stack = new Stack<(int Node, int Next)>();
            for (int root = 0; root < NodeCount; root++)
            {
                if (state[root] != 0 || IsDead(new NodeId(root))) continue;
                state[root] = 1;
                stack.Push((root, 0));
                while (stack.Count > 0)
                {
                    var (n, k) = stack.Pop();
                    if (k < _operandCount[n])
                    {
                        stack.Push((n, k + 1));
                        int d = _def[_operand[_firstOperand[n] + k].Index].Index;
                        if (state[d] == 1) throw new InvalidOperationException($"cycle through n{d}");
                        if (state[d] == 0)
                        {
                            state[d] = 1;
                            stack.Push((d, 0));
                        }
                        continue;
                    }
                    state[n] = 2;
                    order.Add(new NodeId(n));
                }
            }
            return order;
        }

        // ── Internals ─────────────────────────────────────────────────

        private void Link(int slot, ValueId v)
        {
            int head = _useHead[v.Index];
            _useNext[slot] = head;
            _usePrev[slot] = -1;
            if (head >= 0) _usePrev[head] = slot;
            _useHead[v.Index] = slot;
        }

        private void Unlink(int slot)
        {
            int prev = _usePrev[slot], next = _useNext[slot];
            if (prev >= 0) _useNext[prev] = next;
            else _useHead[_operand[slot].Index] = next;
            if (next >= 0) _usePrev[next] = prev;
            _useNext[slot] = _usePrev[slot] = -1;
        }

        private int Intern(string s)
        {
            if (_stringIds.TryGetValue(s, out int id)) return id;
            id = _strings.Count;
            _strings.Add(s);
            _stringIds[s] = id;
            return id;
        }
    }
}
