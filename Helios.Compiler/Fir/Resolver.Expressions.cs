using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    public sealed partial class Resolver
    {
        // ── Classified entry points ───────────────────────────────────

        /// <summary>An expression that must be a compile-time scalar.</summary>
        private FirExpr Scalar(Expr e)
        {
            var r = Expr(e);
            if (r.Class == FirClass.Scalar || r is FirError) return r;
            Report("H-0300-0056", e.Span, "expected a compile-time scalar, got a tensor");
            return new FirError(NextId(), e.Span, FirClass.Scalar);
        }

        /// <summary>An expression that must be a tensor; <paramref name="what"/> names the position for the message.</summary>
        private FirExpr Tensor(Expr e, string what)
        {
            var r = Expr(e);
            if (r.Class == FirClass.Tensor || r is FirError) return r;
            Report("H-0300-0055", e.Span, $"{what} must be a tensor, got a scalar");
            return new FirError(NextId(), e.Span, FirClass.Tensor);
        }

        private FirClass Guess => _block is BlockKind.Forward or BlockKind.Backward ? FirClass.Tensor : FirClass.Scalar;

        private FirError Fail(TextSpan span, FirClass? cls = null) => new(NextId(), span, cls ?? Guess);

        // ── Expressions ───────────────────────────────────────────────

        private FirExpr Expr(Expr e)
        {
            switch (e)
            {
                case IntLit i:
                    if (Literals.TryInt(Slice(i.Span), out long iv)) return new FirConst(NextId(), i.Span, ScalarValue.OfInt(iv));
                    Report("H-0400-0002", i.Span, "integer literal does not fit in 64 bits");
                    return Fail(i.Span, FirClass.Scalar);

                case FloatLit f:
                    if (Literals.TryFloat(Slice(f.Span), out double fv)) return new FirConst(NextId(), f.Span, ScalarValue.OfFloat(fv));
                    Report("H-0400-0002", f.Span, "float literal is out of range");
                    return Fail(f.Span, FirClass.Scalar);

                case NameExpr n: return Name(n);
                case SelfExpr s:
                    Report("H-0300-0063", s.Span, "'self' is not a value");
                    return Fail(s.Span);
                case MemberExpr m: return Member(m);
                case CallExpr c: return Call(c);
                case BinaryExpr b: return Binary(b);
                case UnaryExpr u: return Unary(u);
                case IndexExpr x:
                {
                    var target = Tensor(x.Target, "an indexed value");
                    if (!Literals.TryInt(Slice(x.Index.Span), out long index))
                    {
                        Report("H-0400-0002", x.Index.Span, "integer literal does not fit in 64 bits");
                        return Fail(x.Span, FirClass.Tensor);
                    }
                    return new FirIndex(NextId(), x.Span, target, index);
                }
                case TupleExpr t:
                    Report("H-0300-0060", t.Span);
                    return Fail(t.Span, FirClass.Tensor);
                default:
                    return Fail(e.Span); // ErrorExpr: already reported
            }
        }

        private FirExpr Name(NameExpr n)
        {
            var name = n.Name.Name;
            switch (_block)
            {
                case BlockKind.Init:
                {
                    int p = InitParamIndex(name);
                    if (p >= 0) return new FirInitParamRef(NextId(), n.Span, p);
                    break;
                }
                case BlockKind.Forward or BlockKind.Backward:
                    if (_localNames.TryGetValue(name, out int local)) return new FirLocalRef(NextId(), n.Span, local);
                    if (_inputs.TryGetValue(name, out int input)) return new FirInputRef(NextId(), n.Span, input);
                    break;
            }

            string where = _block switch
            {
                BlockKind.Init => "init()",
                BlockKind.Run => "run arguments",
                BlockKind.Backward => "backward()",
                _ => "forward()",
            };
            Report("H-0300-0001", n.Span, _block is BlockKind.Init or BlockKind.Run && _modelIds.ContainsKey(name)
                ? $"model '{Text(n.Name)}' is not a value"
                : $"undefined name '{Text(n.Name)}' in {where}");
            return Fail(n.Span);
        }

        // ── self paths ────────────────────────────────────────────────

        /// <summary>The names of <c>self.a.b.c</c>, or null when the chain is not rooted at <c>self</c>.</summary>
        private static List<Identifier>? SelfChain(MemberExpr m)
        {
            var names = new List<Identifier>();
            Expr cur = m;
            while (cur is MemberExpr mm)
            {
                names.Add(mm.Member);
                cur = mm.Target;
            }
            if (cur is not SelfExpr) return null;
            names.Reverse();
            return names;
        }

        /// <summary>
        /// Resolves the members named by <paramref name="names"/>, starting in the current model. Every step but the
        /// last must be a submodel. Returns null when anything fails (reported).
        /// </summary>
        private (FirPath Path, MemberKind Kind)? ResolvePath(List<Identifier> names, TextSpan span)
        {
            if (_block is BlockKind.Run)
            {
                Report("H-0300-0014", span);
                return null;
            }
            var model = _model;
            var steps = ImmutableArray.CreateBuilder<FirPathStep>(names.Count);
            var kind = MemberKind.Scalar;
            for (int k = 0; k < names.Count; k++)
            {
                var id = names[k];
                if (id.IsMissing) return null;
                if (!model.MemberIndex.TryGetValue(id.Name, out int index))
                {
                    Report(k == 0 ? "H-0300-0001" : "H-0300-0003", id.Span,
                        $"model {_names[model.Decl.Name.Name]} has no member '{Text(id)}'");
                    return null;
                }
                if (k == 0 && _block == BlockKind.Init && index >= _members.Count)
                {
                    Report("H-0300-0001", id.Span, $"'self.{Text(id)}' is used before it is declared");
                    return null;
                }
                if (_block is BlockKind.Forward or BlockKind.Backward) _used[model.Id][index] = true;

                var info = model.Members[index];
                steps.Add(new FirPathStep(model.Id, index));
                kind = info.Kind;
                if (k < names.Count - 1)
                {
                    if (info.Kind != MemberKind.Submodel)
                    {
                        Report("H-0300-0013", id.Span, $"'{Text(id)}' is not a submodel");
                        return null;
                    }
                    model = _models[info.Target];
                }
            }
            return (new FirPath(steps.MoveToImmutable()), kind);
        }

        private FirExpr Member(MemberExpr m)
        {
            var chain = SelfChain(m);
            if (chain is null)
            {
                Report("H-0300-0001", m.Span, m.Target is NameExpr ns && OpLookup.Namespaces.Contains(_names[ns.Name.Name])
                    ? $"op '{_names[ns.Name.Name]}.{Text(m.Member)}' is not a value; call it"
                    : "only members of 'self' can be accessed");
                return Fail(m.Span);
            }
            if (ResolvePath(chain, m.Span) is not { } r) return Fail(m.Span);

            switch (r.Kind)
            {
                case MemberKind.Scalar:
                    if (r.Path.Steps.Length == 1 && r.Path.Last.Member < _members.Count
                        && _members[r.Path.Last.Member] is FirScalarMember { Value: FirConst c })
                        return new FirConst(NextId(), m.Span, c.Value);
                    return new FirScalarMemberRef(NextId(), m.Span, r.Path);
                case MemberKind.Param:
                    return new FirParamRef(NextId(), m.Span, r.Path);
                default:
                    Report("H-0300-0063", m.Span, $"submodel 'self.{string.Join('.', chain.Select(Text))}' is not a value; call its forward()");
                    return Fail(m.Span);
            }
        }

        // ── Calls ─────────────────────────────────────────────────────

        private FirExpr Call(CallExpr c)
        {
            switch (c.Callee)
            {
                case NameExpr n:
                {
                    var name = n.Name.Name;
                    var text = _names[name];
                    if (name == _param)
                    {
                        Report(_block == BlockKind.Init ? "H-0300-0065" : "H-0300-0009", c.Span, _block == BlockKind.Init
                            ? "param() must be the whole value of a member: self.w: tensor[...] = param()"
                            : "param() is only allowed in init()");
                        return Fail(c.Span, FirClass.Tensor);
                    }
                    if (_modelIds.ContainsKey(name))
                    {
                        Report("H-0300-0065", c.Span, $"{text}(...) creates a submodel; declare it in init() as self.x = {text}(...)");
                        return Fail(c.Span, FirClass.Tensor);
                    }
                    if (_scalarFuncs.TryGetValue(name, out var func) && c.Args.Length == 1 && c.Args[0].Name is null)
                    {
                        var arg = Expr(c.Args[0].Value);
                        if (arg.Class == FirClass.Scalar) return ScalarCall(func, arg, c.Span);
                        OpLookup.Find(text, out var unary);
                        return Op(unary!, text, c, [arg]);
                    }
                    switch (OpLookup.Find(text, out var schema))
                    {
                        case OpLookup.Result.Found: return Op(schema!, text, c, null);
                        case OpLookup.Result.Ambiguous:
                            Report("H-0300-0064", n.Span, $"'{text}' names more than one op: {string.Join(", ", OpLookup.QualifiedNames(text))}");
                            return Fail(c.Span, FirClass.Tensor);
                        default:
                            Report("H-0300-0051", n.Span, $"unknown op '{text}'");
                            return Fail(c.Span, FirClass.Tensor);
                    }
                }

                case MemberExpr { Target: NameExpr ns } q when OpLookup.Namespaces.Contains(_names[ns.Name.Name]):
                {
                    var full = $"{_names[ns.Name.Name]}.{Text(q.Member)}";
                    if (q.Member.IsMissing || OpLookup.FindQualified(_names[ns.Name.Name], Text(q.Member), out var schema) != OpLookup.Result.Found)
                    {
                        if (!q.Member.IsMissing) Report("H-0300-0051", q.Span, $"unknown op '{full}'");
                        return Fail(c.Span, FirClass.Tensor);
                    }
                    return Op(schema!, full, c, null);
                }

                case MemberExpr m when SelfChain(m) is { } chain:
                    return SubmodelCall(c, chain);

                default:
                    Report("H-0300-0001", c.Callee.Span, "this is not an op or a submodel's forward(); it cannot be called");
                    return Fail(c.Span);
            }
        }

        private FirExpr ScalarCall(ScalarFunc func, FirExpr arg, TextSpan span)
        {
            if (arg is not FirConst c) return arg is FirError ? arg : new FirScalarCall(NextId(), span, func, arg);
            var err = ScalarMath.Call(func, c.Value, out var v);
            if (err == FoldError.None) return new FirConst(NextId(), span, v);
            Report(ScalarMath.Code(err), span);
            return Fail(span, FirClass.Scalar);
        }

        /// <summary><c>self.a.b.forward(args)</c>.</summary>
        private FirExpr SubmodelCall(CallExpr c, List<Identifier> chain)
        {
            if (chain.Count < 2 || chain[^1].Name != _forward)
            {
                if (ResolvePath(chain, c.Callee.Span) is { } whole)
                    Report(whole.Kind == MemberKind.Submodel ? "H-0300-0003" : "H-0300-0013", c.Callee.Span, whole.Kind == MemberKind.Submodel
                        ? $"only forward() can be called on submodel 'self.{string.Join('.', chain.Select(Text))}'"
                        : $"'self.{string.Join('.', chain.Select(Text))}' is not a submodel; it cannot be called");
                return Fail(c.Span, FirClass.Tensor);
            }

            chain.RemoveAt(chain.Count - 1);
            if (ResolvePath(chain, c.Callee.Span) is not { } r) return Fail(c.Span, FirClass.Tensor);
            var shown = "self." + string.Join('.', chain.Select(Text));
            if (r.Kind != MemberKind.Submodel)
            {
                Report("H-0300-0013", c.Callee.Span, $"'{shown}' is not a submodel");
                return Fail(c.Span, FirClass.Tensor);
            }
            if (_block is not (BlockKind.Forward or BlockKind.Backward))
            {
                Report("H-0300-0010", c.Span, $"{shown}.forward() is a tensor computation and cannot appear in init()");
                return Fail(c.Span, FirClass.Scalar);
            }

            // Arguments match the submodel's forward() parameters: positional, then by name.
            var step = r.Path.Last;
            var target = _models[_models[step.Model].Members[step.Member].Target];
            var ps = target.Decl.Forward?.Params ?? [];
            var args = new FirExpr?[ps.Length];
            int positional = 0;
            foreach (var a in c.Args)
            {
                int index = -1;
                if (a.Name is { } kw)
                {
                    for (int i = 0; i < ps.Length; i++)
                        if (ps[i].Name.Name == kw.Name) { index = i; break; }
                    if (index < 0)
                    {
                        Report("H-0300-0052", kw.Span, $"{shown}.forward() has no input '{Text(kw)}'");
                        continue;
                    }
                }
                else index = positional++;

                if (index >= ps.Length)
                {
                    Report("H-0300-0052", a.Span, $"{shown}.forward() takes {ps.Length} input(s), got {c.Args.Length}");
                    continue;
                }
                if (args[index] is not null)
                {
                    Report("H-0300-0052", a.Span, $"input '{Text(ps[index].Name)}' of {shown}.forward() is given twice");
                    continue;
                }
                args[index] = Tensor(a.Value, "a submodel input");
            }

            var built = ImmutableArray.CreateBuilder<FirExpr>(ps.Length);
            for (int i = 0; i < ps.Length; i++)
            {
                if (args[i] is null) Report("H-0300-0052", c.Span, $"missing input '{Text(ps[i].Name)}' for {shown}.forward()");
                built.Add(args[i] ?? Fail(c.Span, FirClass.Tensor));
            }
            return new FirSubmodelCall(NextId(), c.Span, r.Path, built.MoveToImmutable());
        }

        // ── Ops ───────────────────────────────────────────────────────

        /// <summary>Reports an op that is not allowed in the current block. Returns false when it is not.</summary>
        private bool OpAllowed(OpSchema op, string name, TextSpan span)
        {
            var family = OpLookup.FamilyOf(op.Code);
            switch (_block)
            {
                case BlockKind.Forward:
                    if (family == OpFamily.AutoDiff) { Report("H-0300-0011", span, $"HADX op '{name}' in forward()"); return false; }
                    if (family == OpFamily.ControlFlow) { Report("H-0200-0032", span, $"'{name}': HCX control flow is not supported yet"); return false; }
                    return true;
                case BlockKind.Backward:
                    if (family is OpFamily.Base or OpFamily.Fusion)
                    {
                        Report("H-0300-0012", span, $"{(family == OpFamily.Base ? "H-ISA" : "HFX")} op '{name}' in backward(); only HADX ops are allowed");
                        return false;
                    }
                    if (family == OpFamily.ControlFlow) { Report("H-0300-0041", span, $"HCX op '{name}' in backward()"); return false; }
                    return true;
                default:
                    Report("H-0300-0010", span, $"op '{name}' in init(); init() only declares params, submodels and scalars");
                    return false;
            }
        }

        /// <summary>
        /// An op call. Positional arguments are inputs in order; keyword arguments name an input or an attribute.
        /// <paramref name="pre"/> holds inputs already resolved by the caller.
        /// </summary>
        private FirExpr Op(OpSchema op, string name, CallExpr c, ImmutableArray<FirExpr>? pre)
        {
            if (!OpAllowed(op, name, c.Callee.Span)) return Fail(c.Span, _block is BlockKind.Forward or BlockKind.Backward ? FirClass.Tensor : FirClass.Scalar);
            if (OpLookup.IsRandom(op.Code)) _usesRandom = true;

            var inputs = new List<FirExpr?>();
            var attrs = ImmutableArray.CreateBuilder<FirAttr>();
            var seenAttrs = new HashSet<ushort>();
            if (pre is { } given) inputs.AddRange(given);
            else
            {
                foreach (var a in c.Args)
                {
                    if (a.Name is null)
                    {
                        inputs.Add(Expr(a.Value));
                        continue;
                    }
                    var kw = Text(a.Name.Value);
                    int input = Array.IndexOf(op.Inputs, kw);
                    if (input >= 0)
                    {
                        while (inputs.Count <= input) inputs.Add(null);
                        if (inputs[input] is not null) Report("H-0300-0052", a.Span, $"input '{kw}' of '{name}' is given twice");
                        else inputs[input] = Expr(a.Value);
                        continue;
                    }
                    var spec = Array.Find(op.Attrs, s => s.Name == kw);
                    if (spec is null)
                    {
                        Report("H-0300-0053", a.Name.Value.Span, $"op '{name}' has no input or attribute '{kw}'");
                        continue;
                    }
                    if (!seenAttrs.Add(spec.Key))
                    {
                        Report("H-0300-0054", a.Span, $"attribute '{kw}' of '{name}' is given twice");
                        continue;
                    }
                    if (Attr(spec, name, a) is { } attr) attrs.Add(attr);
                }
            }

            foreach (var spec in op.Attrs)
                if (spec.Required && !seenAttrs.Contains(spec.Key))
                    Report("H-0300-0054", c.Span, $"op '{name}' needs attribute '{spec.Name}'");

            int n = inputs.Count;
            int missing = inputs.IndexOf(null);
            if (missing >= 0)
            {
                Report("H-0300-0052", c.Span, $"input '{op.Inputs[missing]}' of '{name}' is missing");
                return Fail(c.Span, FirClass.Tensor);
            }
            if (n < op.MinInputs || (op.MaxInputs != OpSchema.Variadic && n > op.MaxInputs))
            {
                var range = op.MaxInputs == OpSchema.Variadic ? $"at least {op.MinInputs}"
                          : op.MinInputs == op.MaxInputs ? $"{op.MinInputs}" : $"{op.MinInputs} to {op.MaxInputs}";
                Report("H-0300-0052", c.Span, $"'{name}' takes {range} input(s), got {n}");
                return Fail(c.Span, FirClass.Tensor);
            }

            var resolved = ImmutableArray.CreateBuilder<FirExpr>(n);
            bool anyTensor = n == 0;
            foreach (var e in inputs)
            {
                resolved.Add(e!);
                anyTensor |= e!.Class == FirClass.Tensor || e is FirError;
            }
            if (!anyTensor)
            {
                Report("H-0300-0055", c.Span, $"'{name}' needs at least one tensor input");
                return Fail(c.Span, FirClass.Tensor);
            }
            return new FirOpCall(NextId(), c.Span, op, resolved.MoveToImmutable(), attrs.ToImmutable());
        }

        /// <summary>
        /// An attribute value: one scalar, or <c>tuple(...)</c> of scalars for a list attribute. Constant values are
        /// checked against the attribute's type. Returns null when the value cannot be used (reported).
        /// </summary>
        private FirAttr? Attr(AttrSpec spec, string op, Arg a)
        {
            var values = ImmutableArray.CreateBuilder<FirExpr>();
            switch (spec.Type)
            {
                case AttrType.Ints or AttrType.Floats:
                    if (a.Value is TupleExpr t) foreach (var e in t.Elements) values.Add(Scalar(e));
                    else values.Add(Scalar(a.Value));
                    break;
                case AttrType.Int or AttrType.Float or AttrType.Bool:
                    values.Add(Scalar(a.Value));
                    break;
                default:
                    if (a.Value is not ErrorExpr)
                        Report("H-0300-0053", a.Span, $"attribute '{spec.Name}' of '{op}' has type {spec.Type.ToString().ToLowerInvariant()}, which HDS cannot write yet");
                    return null;
            }

            foreach (var v in values)
            {
                if (v is not FirConst c) continue;
                bool ok = spec.Type switch
                {
                    AttrType.Int or AttrType.Ints => c.Value.IsInt,
                    AttrType.Bool => c.Value.IsInt && c.Value.Int is 0 or 1,
                    _ => true,
                };
                if (!ok)
                    Report("H-0400-0004", c.Span, spec.Type == AttrType.Bool
                        ? $"attribute '{spec.Name}' is a bool; write 0 or 1"
                        : $"attribute '{spec.Name}' needs an int, got {c.Value}");
            }
            return new FirAttr(spec, values.ToImmutable(), a.Span);
        }

        // ── Operators ─────────────────────────────────────────────────

        private static string OpName(BinaryOp op) => op switch
        {
            BinaryOp.Add => "add",
            BinaryOp.Sub => "sub",
            BinaryOp.Mul => "mul",
            BinaryOp.Div => "div",
            BinaryOp.MatMul => "matmul",
            BinaryOp.Pow => "pow",
            _ => throw new ArgumentOutOfRangeException(nameof(op)),
        };

        private FirExpr Binary(BinaryExpr b)
        {
            var l = Expr(b.Left);
            var r = Expr(b.Right);
            bool tensor = (l.Class == FirClass.Tensor && l is not FirError) || (r.Class == FirClass.Tensor && r is not FirError);

            if (!tensor)
            {
                if (l is FirError || r is FirError) return Fail(b.Span, FirClass.Scalar);
                if (b.Op == BinaryOp.MatMul)
                {
                    Report("H-0300-0055", b.Span, "'@' needs tensor operands");
                    return Fail(b.Span, FirClass.Scalar);
                }
                if (l is FirConst lc && r is FirConst rc)
                {
                    var err = ScalarMath.Binary(b.Op, lc.Value, rc.Value, out var v);
                    if (err == FoldError.None) return new FirConst(NextId(), b.Span, v);
                    Report(ScalarMath.Code(err), b.Span, err == FoldError.InexactDivision
                        ? $"{lc.Value} / {rc.Value} is not exact; use // for floor division" : null);
                    return Fail(b.Span, FirClass.Scalar);
                }
                return new FirScalarBinary(NextId(), b.Span, b.Op, l, r);
            }

            if (b.Op == BinaryOp.FloorDiv)
            {
                Report("H-0300-0056", b.Span, "'//' is scalar floor division; tensors have no floor division");
                return Fail(b.Span, FirClass.Tensor);
            }
            var name = OpName(b.Op);
            var schema = OpSchemaRegistry.Schemas[name];
            if (!OpAllowed(schema, name, b.Span)) return Fail(b.Span, FirClass.Tensor);
            if (l is FirError || r is FirError) return Fail(b.Span, FirClass.Tensor);
            return new FirOpCall(NextId(), b.Span, schema, [l, r], []);
        }

        private FirExpr Unary(UnaryExpr u)
        {
            var x = Expr(u.Operand);
            if (x is FirError) return Fail(u.Span, x.Class);
            if (x.Class == FirClass.Scalar)
            {
                if (x is not FirConst c) return new FirScalarNeg(NextId(), u.Span, x);
                var err = ScalarMath.Negate(c.Value, out var v);
                if (err == FoldError.None) return new FirConst(NextId(), u.Span, v);
                Report(ScalarMath.Code(err), u.Span);
                return Fail(u.Span, FirClass.Scalar);
            }
            var schema = OpSchemaRegistry.Schemas["neg"];
            if (!OpAllowed(schema, "neg", u.Span)) return Fail(u.Span, FirClass.Tensor);
            return new FirOpCall(NextId(), u.Span, schema, [x], []);
        }
    }
}
