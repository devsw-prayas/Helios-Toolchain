using Helios.Compiler.Registry;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Fir
{
    public sealed partial class Resolver
    {
        /// <summary>
        /// Checks every file's top-level directives and reads the project settings from the entry file (the one with
        /// <c>run</c>). There, <c>#compiler optimize(N)</c> comes first and every directive precedes the includes and
        /// models. Directives that change numerics or memory behaviour are rejected, never ignored.
        /// </summary>
        private void CheckFileDirectives(SourceFileId entry)
        {
            foreach (var file in _project.Files)
            {
                _file = file.Id;
                _src = file.Text.Text;
                var unit = file.Unit;
                foreach (var d in unit.Directives)
                {
                    if (d.Kind == TokenKind.KdPragma)
                        Report("H-0200-0043", d.Span, "#pragma is only allowed inside forward() or backward()");
                    else if (file.Id != entry && !entry.IsNone)
                        Report("H-0200-0043", d.Span, "#compiler directives belong in the file with the run statement");
                }
                if (file.Id == entry) _options = ReadOptions(unit);
            }
        }

        private FirOptions ReadOptions(CompilationUnit unit)
        {
            int firstDecl = int.MaxValue;
            if (unit.Includes.Length > 0) firstDecl = Math.Min(firstDecl, unit.Includes[0].Span.Start);
            if (unit.Models.Length > 0) firstDecl = Math.Min(firstDecl, unit.Models[0].Span.Start);
            if (unit.Run is { } r) firstDecl = Math.Min(firstDecl, r.Span.Start);

            var o = FirOptions.Default;
            var seen = new HashSet<TokenKind>();
            var seenNames = new HashSet<string>(StringComparer.Ordinal);
            DirectiveStmt? optimize = null, mixPrec = null, quantize = null;
            int index = 0, optimizeIndex = -1;

            foreach (var d in unit.Directives)
            {
                if (d.Kind != TokenKind.KdCompiler) continue;
                int position = index++;
                if (d.Span.Start > firstDecl) Report("H-0200-0021", d.Span);
                if (d.Word.IsMissing) continue; // reported by the parser

                var word = Slice(d.Word.Span).ToString();
                if (!seenNames.Add(word))
                {
                    Report("H-0200-0020", d.Span, $"duplicate #compiler {word}");
                    continue;
                }
                seen.Add(d.Word.Kind);

                switch (d.Word.Kind)
                {
                    case TokenKind.KdOptimize:
                        optimize = d;
                        optimizeIndex = position;
                        if (IntArg(d, out long level) && level is >= 0 and <= 4) o = o with { OptimizeLevel = (int)level };
                        else Report("H-0200-0025", d.Span);
                        break;

                    case TokenKind.KdTarget:
                        if (d.Args.Length == 1 && d.Args[0].Second is null && d.Args[0].Kind is TokenKind.KdCpu or TokenKind.KdGpu)
                            o = o with { Target = d.Args[0].Kind == TokenKind.KdCpu ? TargetKind.Cpu : TargetKind.Gpu };
                        else Report("W-0200-0001", d.Span, $"unrecognized target hint '{Slice(d.Span)}', ignoring");
                        break;

                    case TokenKind.KdSeed:
                    {
                        bool ok = d.HasArgs && d.Args.Length is 1 or 2 && d.Args[0].Kind == TokenKind.KdIntegerLiteral && d.Args[0].Second is null
                                  && Literals.TryInt(Slice(d.Args[0].First), out _)
                                  && (d.Args.Length == 1 || (d.Args[1].Second is null && d.Args[1].Kind is TokenKind.KdReplicate or TokenKind.KdJitter or TokenKind.KdHash));
                        if (!ok)
                        {
                            Report("H-0200-0041", d.Span, "expected #compiler seed(N) or seed(N, replicate|jitter|hash)");
                            break;
                        }
                        Literals.TryInt(Slice(d.Args[0].First), out long seed);
                        o = o with { Seed = seed, SeedStrategy = d.Args.Length == 2 ? d.Args[1].Kind : TokenKind.KdError };
                        break;
                    }

                    case TokenKind.KdVerify or TokenKind.KdDebug or TokenKind.KdProfile:
                    {
                        if (!Switch(d, out bool on))
                        {
                            Report("H-0200-0041", d.Span, $"expected #compiler {word} or {word}(on|off)");
                            break;
                        }
                        o = d.Word.Kind switch
                        {
                            TokenKind.KdVerify => o with { Verify = on },
                            TokenKind.KdDebug => o with { Debug = on },
                            _ => o with { Profile = on },
                        };
                        if (d.Word.Kind == TokenKind.KdProfile && on) Report("W-0300-0006", d.Span);
                        break;
                    }

                    case TokenKind.KdMemory:
                        if (d.Args.Length == 1 && d.Args[0].Second is null && d.Args[0].Kind == TokenKind.KdStatic)
                            o = o with { Memory = MemoryMode.Static };
                        else if (d.Args.Length == 1 && d.Args[0].Second is null && d.Args[0].Kind == TokenKind.KdDynamic)
                            Report("H-0300-0059", d.Span, "memory(dynamic) is not supported in this version");
                        else Report("H-0200-0041", d.Span, "expected #compiler memory(static) or memory(dynamic)");
                        break;

                    case TokenKind.KdEnforce:
                        if (d.Args.Length == 1 && d.Args[0].Second is null && d.Args[0].Kind == TokenKind.KdReuse)
                            Report("H-0300-0059", d.Span, "enforce(reuse) is not supported in this version");
                        else Report("H-0200-0041", d.Span, "expected #compiler enforce(reuse)");
                        break;

                    case TokenKind.KdMixPrec:
                        mixPrec = d;
                        if (CheckMixPrec(d)) Report("H-0300-0059", d.Span, "mix_prec is not supported in this version");
                        break;

                    case TokenKind.KdQuantize:
                        quantize = d;
                        if (d.Args.Length == 1 && d.Args[0].Second is null && d.Args[0].Kind is TokenKind.KdInt8 or TokenKind.KdInt4Arg)
                            Report("H-0300-0059", d.Span, "quantize is not supported in this version");
                        else Report("H-0200-0024", d.Span);
                        break;

                    case TokenKind.KdGradClip:
                        Report("H-0300-0059", d.Span, "grad_clip is not supported in this version");
                        break;

                    default:
                        Report("H-0200-0040", d.Word.Span, $"unknown #compiler directive '{word}'");
                        break;
                }
            }

            if (mixPrec is not null && quantize is not null) Report("H-0200-0026", quantize.Span);
            if (optimize is null) Report("H-0200-0018", new TextSpan(0, 0));
            else if (optimizeIndex != 0) Report("H-0200-0019", optimize.Span);
            return o;
        }

        private bool IntArg(DirectiveStmt d, out long value)
        {
            value = 0;
            return d.Args.Length == 1 && d.Args[0].Kind == TokenKind.KdIntegerLiteral && d.Args[0].Second is null
                   && Literals.TryInt(Slice(d.Args[0].First), out value);
        }

        /// <summary><c>word</c> (on) or <c>word(on|off)</c>.</summary>
        private static bool Switch(DirectiveStmt d, out bool on)
        {
            on = true;
            if (!d.HasArgs) return true;
            if (d.Args.Length != 1 || d.Args[0].Second is not null) return false;
            if (d.Args[0].Kind == TokenKind.KdOn) return true;
            on = false;
            return d.Args[0].Kind == TokenKind.KdOff;
        }

        /// <summary><c>mix_prec(lower, higher)</c> with f16 &lt; bf16 &lt; f32 &lt; f64. Returns true when well formed.</summary>
        private bool CheckMixPrec(DirectiveStmt d)
        {
            static int Rank(TokenKind k) => k switch
            {
                TokenKind.KdF16 => 0,
                TokenKind.KdBf16 => 1,
                TokenKind.KdF32 => 2,
                TokenKind.KdF64 => 3,
                _ => -1,
            };
            if (d.Args.Length != 2 || d.Args[0].Second is not null || d.Args[1].Second is not null
                || Rank(d.Args[0].Kind) < 0 || Rank(d.Args[1].Kind) < 0)
            {
                Report("H-0200-0022", d.Span);
                return false;
            }
            if (Rank(d.Args[0].Kind) >= Rank(d.Args[1].Kind))
            {
                Report("H-0200-0023", d.Span);
                return false;
            }
            return true;
        }
    }
}
