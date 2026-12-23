using System.Globalization;
using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Fir;
using Helios.Compiler.Hir;
using Helios.Compiler.Hir.Autodiff;
using Helios.Compiler.Hlx;
using Helios.Compiler.Lexer;
using Helios.Compiler.Lir;
using Helios.Compiler.Project;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Cli
{
    /// <summary>
    /// The helios-c command line. Runs the frontend stages that exist (lex, parse, project loading, and name resolution
    /// with --dump-fir, typing and HIR lowering with --dump-hir, and compiling to <c>.hlx</c> with -o) over one <c>.hds</c> file or a <c>.hdxproj</c> project and prints what was asked for. Diagnostics go to stderr with
    /// caret rendering. Exit codes: 0 no errors, 1 the input has errors, 2 bad usage or an unreadable input.
    /// </summary>
    public static class Driver
    {
        public const int ExitOk = 0;
        public const int ExitErrors = 1;
        public const int ExitUsage = 2;

        public const string Usage =
            "usage: helios-c [options] <file.hds | project.hdxproj>\n" +
            "\n" +
            "options:\n" +
            "  -o <out.hlx>    compile to a .hlx image (with the backward pass when run has backward())\n" +
            "  -g              also write the debug source map <out.hlx>.map (on by default for a project with\n" +
            "                  <EmitDebug>, and with #compiler debug)\n" +
            "  --dump-tokens   print the token stream, one token per line\n" +
            "  --dump-ast      print the syntax tree as an indented S-expression\n" +
            "  --format        print the canonical HDS source\n" +
            "  --dump-fir      resolve names and print the FIR (a .hds file is loaded with its includes)\n" +
            "  --dump-hir      type-check, lower to the flat HIR (submodels inlined) and print it\n" +
            "  --dump-hir-opt  the same, after the graph optimizations the optimize level enables, and with\n" +
            "                  the backward pass when run has backward()\n" +
            "  --dump-fused    the optimized HIR with its fused ops marked (needs optimize level 2 or more)\n" +
            "  -h, --help      show this help\n" +
            "\n" +
            "With no option the input is only checked. Diagnostics are written to stderr.\n";

        [Flags]
        private enum Dumps { None = 0, Tokens = 1, Ast = 2, Format = 4, Fir = 8, Hir = 16, HirOpt = 32, Fused = 64 }

        private const Dumps Resolved = Dumps.Fir | Dumps.Hir | Dumps.HirOpt | Dumps.Fused;

        public static int Run(string[] args, TextWriter stdout, TextWriter stderr)
        {
            var dumps = Dumps.None;
            string? input = null, output = null;
            bool debugMap = false;
            for (int i = 0; i < args.Length; i++)
            {
                var arg = args[i];
                switch (arg)
                {
                    case "-o":
                        if (++i == args.Length)
                        {
                            stderr.Write($"helios-c: -o needs a path\n{Usage}");
                            return ExitUsage;
                        }
                        output = args[i];
                        break;
                    case "-g": debugMap = true; break;
                    case "--dump-tokens": dumps |= Dumps.Tokens; break;
                    case "--dump-ast": dumps |= Dumps.Ast; break;
                    case "--format": dumps |= Dumps.Format; break;
                    case "--dump-fir": dumps |= Dumps.Fir; break;
                    case "--dump-hir": dumps |= Dumps.Hir; break;
                    case "--dump-hir-opt": dumps |= Dumps.HirOpt; break;
                    case "--dump-fused": dumps |= Dumps.Fused; break;
                    case "-h" or "--help": stdout.Write(Usage); return ExitOk;
                    default:
                        if (arg.StartsWith('-'))
                        {
                            stderr.Write($"helios-c: unknown option '{arg}'\n{Usage}");
                            return ExitUsage;
                        }
                        if (input is not null)
                        {
                            stderr.Write($"helios-c: only one input is accepted, got '{input}' and '{arg}'\n");
                            return ExitUsage;
                        }
                        input = arg;
                        break;
                }
            }

            if (input is null)
            {
                stderr.Write(Usage);
                return ExitUsage;
            }

            bool isProject = input.EndsWith(".hdxproj", StringComparison.OrdinalIgnoreCase);
            if ((dumps & Resolved) != 0 || output is not null) return RunResolved(input, isProject, dumps, output, debugMap, stdout, stderr);
            return isProject ? RunProject(input, dumps, stdout, stderr) : RunFile(input, dumps, stdout, stderr);
        }

        private static int RunFile(string path, Dumps dumps, TextWriter stdout, TextWriter stderr)
        {
            SourceText text;
            try
            {
                text = SourceText.FromFile(path);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                stderr.Write($"helios-c: cannot read '{path}': {e.Message}\n");
                return ExitUsage;
            }

            var map = new SourceMap();
            var file = map.Add(text);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Lexer.Lex(text, file, names, diags);
            var unit = Helios.Compiler.Parser.Parser.Parse(text, file, tokens, names, diags);

            Write(stdout, dumps, text, tokens, unit, names, header: null);
            return Report(diags, map, stderr);
        }

        private static int RunProject(string path, Dumps dumps, TextWriter stdout, TextWriter stderr)
        {
            if (!File.Exists(path))
            {
                stderr.Write($"helios-c: cannot read '{path}': file not found\n");
                return ExitUsage;
            }

            var project = ProjectLoader.Load(path);
            foreach (var id in project.CompileOrder)
            {
                var f = project[id];
                Write(stdout, dumps, f.Text, f.Tokens, f.Unit, project.Names, header: f.DisplayPath);
            }
            return Report(project.Diagnostics, project.Sources, stderr);
        }

        /// <summary>Loads a project, or one file with its includes, resolves it, and compiles it when <paramref name="output"/> is set.</summary>
        private static int RunResolved(string path, bool isProject, Dumps dumps, string? output, bool debugMap, TextWriter stdout, TextWriter stderr)
        {
            if (!File.Exists(path))
            {
                stderr.Write($"helios-c: cannot read '{path}': file not found\n");
                return ExitUsage;
            }

            var full = Path.GetFullPath(path);
            var project = isProject ? ProjectLoader.Load(full) : ProjectLoader.LoadFiles(Path.GetDirectoryName(full)!, [Path.GetFileName(full)]);
            if ((dumps & ~Resolved) != 0)
            {
                foreach (var id in project.CompileOrder)
                {
                    var f = project[id];
                    Write(stdout, dumps & ~Resolved, f.Text, f.Tokens, f.Unit, project.Names, header: f.DisplayPath);
                }
            }
            var program = Resolver.Resolve(project);
            if ((dumps & Dumps.Fir) != 0) stdout.Write(EndLine(FirPrinter.Print(program)));
            if (((dumps & (Dumps.Hir | Dumps.HirOpt | Dumps.Fused)) != 0 || output is not null) && HirLowering.Lower(program, project.Diagnostics) is { } hir)
            {
                bool ok = (dumps & Dumps.Hir) == 0 || WriteHir(hir, "lowered", stdout, stderr);
                if (ok && ((dumps & (Dumps.HirOpt | Dumps.Fused)) != 0 || output is not null))
                {
                    int level = program.Options.OptimizeLevel;
                    hir = HirPasses.Optimize(hir, level);
                    var run = program.Run!;
                    if (run.Backward != RunBackwardMode.None)
                    {
                        var where = new SourceLocation(run.File, run.Decl.Backward!.Span);
                        if (Autodiff.Differentiate(hir, project.Diagnostics, where)) hir = HirPasses.Optimize(hir, level);
                        else ok = false;
                    }
                    if (ok && (dumps & Dumps.HirOpt) != 0) ok = WriteHir(hir, "optimized", stdout, stderr);
                    var fusion = ok ? FusionMatcher.Run(hir, level) : null;
                    if (ok && (dumps & Dumps.Fused) != 0) stdout.Write(HirPrinter.Print(hir, fusion));
                    if (ok && output is not null && !project.Diagnostics.HasErrors)
                    {
                        bool map = debugMap || program.Options.Debug || project.Project?.EmitDebug == true;
                        ok = WriteImage(hir, fusion!, output, map ? project : null, stderr);
                    }
                }
                if (!ok)
                {
                    Report(project.Diagnostics, project.Sources, stderr);
                    return ExitErrors;
                }
            }
            return Report(project.Diagnostics, project.Sources, stderr);
        }

        /// <summary>
        /// Writes the image, but only after it passes the verifier; a rejected one is a compiler bug. With
        /// <paramref name="mapFor"/> set, the debug source map goes beside it.
        /// </summary>
        private static bool WriteImage(HirGraph hir, FusionPlan fusion, string output, ParsedProject? mapFor, TextWriter stderr)
        {
            var origins = new List<NodeId>();
            var image = HlxEmitter.Emit(hir, fusion, origins).ToArray();
            var problems = HlxVerifier.Verify(image);
            if (problems.Count > 0)
            {
                stderr.Write("helios-c: internal error: the emitted image is invalid:\n");
                foreach (var p in problems) stderr.Write($"  {p}\n");
                return false;
            }
            try
            {
                File.WriteAllBytes(output, image);
                if (mapFor is not null)
                    File.WriteAllText(output + ".map", DebugSourceMap.Write(hir, origins, mapFor.Sources, mapFor.RootDirectory));
                return true;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                stderr.Write($"helios-c: cannot write '{output}': {e.Message}\n");
                return false;
            }
        }

        /// <summary>Prints a graph and verifies it. A malformed one is a compiler bug: says so and returns false.</summary>
        private static bool WriteHir(HirGraph hir, string what, TextWriter stdout, TextWriter stderr)
        {
            stdout.Write(HirPrinter.Print(hir));
            var problems = HirVerifier.Verify(hir, compacted: true);
            if (problems.Count == 0) return true;
            stderr.Write($"helios-c: internal error: the {what} HIR is malformed:\n");
            foreach (var p in problems) stderr.Write($"  {p}\n");
            return false;
        }

        private static void Write(TextWriter stdout, Dumps dumps, SourceText text, TokenBuffer tokens, CompilationUnit unit,
                                  NameTable names, string? header)
        {
            if (dumps == Dumps.None) return;
            if (header is not null) stdout.Write($"== {header} ==\n");
            if ((dumps & Dumps.Tokens) != 0) stdout.Write(DumpTokens(text, tokens));
            if ((dumps & Dumps.Ast) != 0) stdout.Write(EndLine(AstPrinter.Print(unit, names, text)));
            if ((dumps & Dumps.Format) != 0) stdout.Write(EndLine(HdsFormatter.Format(unit, names, text)));
        }

        private static int Report(DiagnosticBag diags, SourceMap map, TextWriter stderr)
        {
            if (diags.Count > 0)
            {
                stderr.Write(DiagnosticRenderer.RenderAll(diags, map));
                stderr.Write($"\n{Plural(diags.ErrorCount, "error")}, {Plural(diags.WarningCount, "warning")}\n");
            }
            return diags.HasErrors ? ExitErrors : ExitOk;
        }

        /// <summary>One token per line: <c>line:col Kind start+length "text"</c>. Zero-length tokens have no text.</summary>
        public static string DumpTokens(SourceText text, TokenBuffer tokens)
        {
            var sb = new StringBuilder();
            foreach (var t in tokens.AsSpan())
            {
                var (line, col) = text.GetLineCol(t.Start);
                sb.Append(line.ToString(CultureInfo.InvariantCulture)).Append(':').Append(col.ToString(CultureInfo.InvariantCulture))
                  .Append(' ').Append(t.Kind.ToString().AsSpan(2))
                  .Append(' ').Append(t.Start.ToString(CultureInfo.InvariantCulture)).Append('+').Append(t.Length.ToString(CultureInfo.InvariantCulture));
                if (t.Length > 0)
                {
                    sb.Append(" \"");
                    foreach (var c in text.Text.AsSpan(t.Start, t.Length))
                    {
                        switch (c)
                        {
                            case '\n': sb.Append("\\n"); break;
                            case '\r': sb.Append("\\r"); break;
                            case '\t': sb.Append("\\t"); break;
                            case '\\': sb.Append("\\\\"); break;
                            case '"': sb.Append("\\\""); break;
                            default: sb.Append(c); break;
                        }
                    }
                    sb.Append('"');
                }
                sb.Append('\n');
            }
            return sb.ToString();
        }

        private static string EndLine(string s) => s.Length == 0 || s[^1] == '\n' ? s : s + "\n";

        private static string Plural(int n, string word) => n == 1 ? $"1 {word}" : $"{n} {word}s";
    }
}
