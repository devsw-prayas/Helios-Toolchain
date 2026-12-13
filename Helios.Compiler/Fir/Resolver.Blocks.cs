using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    public sealed partial class Resolver
    {
        private bool _sawRegion;

        /// <summary>
        /// A <c>forward()</c> or custom <c>backward()</c> body. Each assignment defines a new local, so reassigning a
        /// name is SSA renaming; the value is resolved before the name is rebound (<c>x = f(x)</c> reads the old x).
        /// <c>#pragma optimize(N)</c> ... <c>#pragma end</c> regions are flat and tag the statements inside them.
        /// </summary>
        private FirBlock ResolveBlock(ImmutableArray<Stmt> stmts, TextSpan blockSpan)
        {
            _sawRegion = false;
            var result = ImmutableArray.CreateBuilder<FirStmt>();
            int region = -1;
            DirectiveStmt? regionStart = null;
            bool returned = false, reportedAfterReturn = false;

            foreach (var s in stmts)
            {
                if (s is DirectiveStmt d)
                {
                    Pragma(d, ref region, ref regionStart);
                    continue;
                }
                if (returned && !reportedAfterReturn)
                {
                    Report("H-0300-0062", s.Span);
                    reportedAfterReturn = true;
                }

                switch (s)
                {
                    case AssignStmt a:
                    {
                        var value = Tensor(a.Value, "an assignment in forward() or backward()");
                        var locals = ImmutableArray.CreateBuilder<int>(a.Targets.Length);
                        for (int i = 0; i < a.Targets.Length; i++)
                        {
                            var t = a.Targets[i];
                            for (int j = 0; j < i; j++)
                            {
                                if (a.Targets[j].Name != t.Name) continue;
                                Report("H-0300-0074", t.Span, $"'{Text(t)}' is assigned twice in one statement");
                                break;
                            }
                            locals.Add(_locals.Count);
                            _locals.Add(new FirLocal(t.Name, t.Span));
                        }
                        // bound after the value is resolved, so the value reads the old names
                        for (int i = 0; i < a.Targets.Length; i++) _localNames[a.Targets[i].Name] = locals[i];
                        result.Add(new FirAssign(a.Span, region, locals.MoveToImmutable(), value));
                        break;
                    }
                    case ReturnStmt r:
                    {
                        FirExpr value;
                        if (r.Value is TupleExpr t)
                        {
                            var items = ImmutableArray.CreateBuilder<FirExpr>(t.Elements.Length);
                            foreach (var e in t.Elements) items.Add(Tensor(e, "a returned value"));
                            value = new FirTuple(NextId(), t.Span, items.MoveToImmutable());
                        }
                        else value = Tensor(r.Value, "a returned value");
                        result.Add(new FirReturn(r.Span, region, value));
                        returned = true;
                        break;
                    }
                }
            }

            if (regionStart is not null) Report("H-0200-0042", regionStart.Span, "#pragma optimize region has no #pragma end");
            if (!returned) Report("H-0300-0061", new TextSpan(blockSpan.Start, 0), _block == BlockKind.Forward
                ? "forward() has no return statement" : "backward() has no return statement");
            return new FirBlock([.. _locals], result.ToImmutable());
        }

        private void Pragma(DirectiveStmt d, ref int region, ref DirectiveStmt? regionStart)
        {
            if (d.Kind == TokenKind.KdCompiler)
            {
                Report("H-0200-0043", d.Span, "#compiler directives belong at the top of the file");
                return;
            }
            switch (d.Word.Kind)
            {
                case TokenKind.KdOptimize:
                {
                    if (!d.HasArgs || d.Args.Length != 1 || d.Args[0].Kind != TokenKind.KdIntegerLiteral || d.Args[0].Second is not null)
                    {
                        Report("H-0200-0025", d.Span, "expected #pragma optimize(N) with N in 0..4");
                        return;
                    }
                    if (regionStart is not null)
                    {
                        Report("H-0200-0042", d.Span, "#pragma optimize regions do not nest; close the open one with #pragma end first");
                        return;
                    }
                    region = CheckLevel(d.Args[0].First, "H-0300-0018") ?? _options.OptimizeLevel;
                    regionStart = d;
                    _sawRegion = true;
                    return;
                }
                case TokenKind.KdEnd:
                    if (d.HasArgs) Report("H-0200-0041", d.Span, "#pragma end takes no arguments");
                    if (regionStart is null) Report("H-0200-0042", d.Span, "#pragma end without #pragma optimize");
                    region = -1;
                    regionStart = null;
                    return;
                case TokenKind.KdLoopDepth or TokenKind.KdGrow:
                    Report("H-0200-0032", d.Span, $"#pragma {Slice(d.Word.Span)}: HCX control flow is not supported yet");
                    return;
                default:
                    // a missing word was already reported by the parser
                    if (!d.Word.IsMissing) Report("H-0200-0040", d.Word.Span, $"unknown #pragma '{Slice(d.Word.Span)}'");
                    return;
            }
        }
    }
}
