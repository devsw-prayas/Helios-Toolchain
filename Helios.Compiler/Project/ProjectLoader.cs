using System.Collections.Immutable;
using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Project
{
    /// <summary>
    /// Loads a project: reads the <c>.hdxproj</c>, lexes and parses every listed file and everything they include,
    /// and orders the files by the include graph. Never throws for bad input; problems go to the project's
    /// <see cref="DiagnosticBag"/>.
    /// <list type="bullet">
    /// <item>Include paths are relative to the including file and must stay inside the project root.</item>
    /// <item>Include cycles are reported with the full path, once per back edge.</item>
    /// </list>
    /// </summary>
    public sealed class ProjectLoader
    {
        private static readonly StringComparison PathComparison =
            OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

        private readonly HdxProjectFile? _project;
        private readonly string _root;          // full path, no trailing separator
        private readonly SourceMap _sources = new();
        private readonly NameTable _names = new();
        private readonly DiagnosticBag _diags;

        private readonly List<string> _display = [];
        private readonly List<TokenBuffer> _tokens = [];
        private readonly List<CompilationUnit> _units = [];
        private readonly List<List<(SourceFileId Target, IncludeDecl Decl)>> _edges = [];

        private ProjectLoader(HdxProjectFile? project, string root, DiagnosticBag diags)
        {
            _project = project;
            _root = Path.TrimEndingDirectorySeparator(Path.GetFullPath(root));
            _diags = diags;
        }

        /// <summary>Loads the project described by a <c>.hdxproj</c> file.</summary>
        public static ParsedProject Load(string projectFilePath)
        {
            var diags = new DiagnosticBag();
            var project = HdxProjectFile.Load(projectFilePath, diags);
            if (project is null)
            {
                var dir = Path.GetDirectoryName(Path.GetFullPath(projectFilePath))!;
                return new ProjectLoader(null, dir, diags).Finish();
            }

            var loader = new ProjectLoader(project, project.ProjectDirectory, diags);
            var listed = project.SourceFiles;
            if (project.EntryPoint.Length > 0 && !Contains(listed, project.EntryPoint)) listed = listed.Add(project.EntryPoint);
            return loader.Run(listed);
        }

        /// <summary>Loads source files given relative to <paramref name="rootDirectory"/>, without a project file.</summary>
        public static ParsedProject LoadFiles(string rootDirectory, IEnumerable<string> files) =>
            new ProjectLoader(null, rootDirectory, new DiagnosticBag()).Run(files);

        private ParsedProject Run(IEnumerable<string> listed)
        {
            foreach (var relative in listed)
            {
                var full = Path.GetFullPath(Path.Combine(_root, relative));
                if (!IsUnderRoot(full))
                {
                    _diags.Report("H-0300-0042", SourceLocation.None, $"source file '{relative}' is outside the project root");
                    continue;
                }
                LoadFile(full, SourceLocation.None, listedAs: relative);
            }

            // Files are parsed in id order; parsing a file can load more files, which get later ids.
            for (int i = 0; i < _sources.Count; i++) ParseFile(new SourceFileId(i));

            return Finish();
        }

        // ── Loading ───────────────────────────────────────────────────

        /// <summary>
        /// The id of the file at <paramref name="fullPath"/>, loading it the first time. Returns
        /// <see cref="SourceFileId.None"/> (reported at <paramref name="from"/>) when it can't be read.
        /// </summary>
        private SourceFileId LoadFile(string fullPath, SourceLocation from, string? listedAs = null)
        {
            if (_sources.TryGetId(fullPath, out var existing)) return existing;

            string text;
            try
            {
                text = File.ReadAllText(fullPath);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                var shown = listedAs ?? Display(fullPath);
                _diags.Report("H-0300-0008", from, listedAs is not null
                    ? $"source file '{shown}' listed in the project was not found"
                    : $"include file '{shown}' not found");
                return SourceFileId.None;
            }

            var id = _sources.Add(new SourceText(fullPath, text));
            _display.Add(Display(fullPath));
            return id;
        }

        private void ParseFile(SourceFileId id)
        {
            var text = _sources[id];
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, id, _names, _diags);
            var unit = Helios.Compiler.Parser.Parser.Parse(text, id, tokens, _names, _diags);
            _tokens.Add(tokens);
            _units.Add(unit);

            var edges = new List<(SourceFileId, IncludeDecl)>();
            _edges.Add(edges);

            var dir = Path.GetDirectoryName(text.Path)!;
            foreach (var include in unit.Includes)
            {
                var where = new SourceLocation(id, include.Span);
                var path = text[include.Path].ToString();
                if (!IsValidIncludePath(path))
                {
                    _diags.Report("H-0300-0045", where, $"invalid include path \"{path}\"");
                    continue;
                }

                var full = Path.GetFullPath(Path.Combine(dir, path));
                if (!IsUnderRoot(full))
                {
                    _diags.Report("H-0300-0042", where, $"include \"{path}\" resolves outside the project root");
                    continue;
                }

                var target = LoadFile(full, where);
                if (target.IsNone) continue;

                bool seen = false;
                foreach (var (t, _) in edges) seen |= t == target;
                if (!seen) edges.Add((target, include));
            }
        }

        /// <summary>The grammar's STRING: <c>[a-zA-Z0-9_./]+ '.hds'</c>, and not absolute.</summary>
        private static bool IsValidIncludePath(string path)
        {
            if (path.Length <= 4 || !path.EndsWith(".hds", StringComparison.Ordinal) || path[0] == '/') return false;
            foreach (char c in path)
                if (!(char.IsAsciiLetterOrDigit(c) || c is '_' or '.' or '/')) return false;
            return true;
        }

        private bool IsUnderRoot(string fullPath) =>
            fullPath.Length > _root.Length + 1
            && fullPath.StartsWith(_root, PathComparison)
            && (fullPath[_root.Length] == Path.DirectorySeparatorChar || fullPath[_root.Length] == Path.AltDirectorySeparatorChar);

        private string Display(string fullPath) => Path.GetRelativePath(_root, fullPath).Replace('\\', '/');

        private static bool Contains(ImmutableArray<string> listed, string path)
        {
            var norm = path.Replace('\\', '/');
            foreach (var p in listed)
                if (string.Equals(p.Replace('\\', '/'), norm, PathComparison)) return true;
            return false;
        }

        // ── Include graph ─────────────────────────────────────────────

        private ImmutableArray<SourceFileId> CompileOrder()
        {
            int n = _units.Count;
            var state = new byte[n];         // 0 unvisited, 1 on the stack, 2 done
            var stack = new List<int>();
            var order = ImmutableArray.CreateBuilder<SourceFileId>(n);

            for (int i = 0; i < n; i++)
                if (state[i] == 0) Visit(i);

            return order.MoveToImmutable();

            void Visit(int u)
            {
                state[u] = 1;
                stack.Add(u);
                foreach (var (target, decl) in _edges[u])
                {
                    int v = target.Value;
                    if (state[v] == 1) ReportCycle(stack, u, v, decl);
                    else if (state[v] == 0) Visit(v);
                }
                stack.RemoveAt(stack.Count - 1);
                state[u] = 2;
                order.Add(new SourceFileId(u));
            }
        }

        private void ReportCycle(List<int> stack, int from, int to, IncludeDecl decl)
        {
            var sb = new StringBuilder("circular include: ");
            for (int i = stack.IndexOf(to); i < stack.Count; i++) sb.Append(_display[stack[i]]).Append(" -> ");
            sb.Append(_display[to]);
            _diags.Report("H-0300-0007", new SourceLocation(new SourceFileId(from), decl.Span), sb.ToString());
        }

        // ── Result ────────────────────────────────────────────────────

        private ParsedProject Finish()
        {
            var files = ImmutableArray.CreateBuilder<ParsedFile>(_units.Count);
            for (int i = 0; i < _units.Count; i++)
            {
                var includes = ImmutableArray.CreateBuilder<SourceFileId>(_edges[i].Count);
                foreach (var (target, _) in _edges[i]) includes.Add(target);
                var id = new SourceFileId(i);
                files.Add(new ParsedFile(id, _display[i], _sources[id], _tokens[i], _units[i], includes.MoveToImmutable()));
            }

            return new ParsedProject(_project, _root, _sources, _names, _diags, files.MoveToImmutable(), CompileOrder());
        }
    }
}
