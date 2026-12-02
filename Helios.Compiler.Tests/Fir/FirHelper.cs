using Helios.Compiler.Fir;
using Helios.Compiler.Project;

namespace Helios.Compiler.Tests.Fir
{
    /// <summary>Loads sources from a temp folder, resolves them, and renders every diagnostic (errors and warnings).</summary>
    internal sealed class FirHelper : IDisposable
    {
        private readonly DirectoryInfo _temp = Directory.CreateTempSubdirectory("helios-fir-");

        public void Dispose() => _temp.Delete(recursive: true);

        public sealed record Result(ParsedProject Project, FirProgram Program)
        {
            public string Messages => FirHelper.Messages(Project);
            public string Codes => string.Join(" ", Project.Diagnostics.InOrder().Select(d => d.Code));
            public string Printed => FirPrinter.Print(Program);
            public FirModel Model(string name) => Program.Models.Single(m => Program.Names[m.Name] == name);
        }

        /// <summary>Resolves files given as (relative path, text); the first is listed first.</summary>
        public Result Resolve(params (string Path, string Text)[] files)
        {
            foreach (var (path, text) in files)
            {
                var full = Path.Combine(_temp.FullName, path);
                Directory.CreateDirectory(Path.GetDirectoryName(full)!);
                File.WriteAllText(full, text.Replace("\r\n", "\n"));
            }
            var project = ProjectLoader.LoadFiles(_temp.FullName, files.Select(f => f.Path));
            return new Result(project, Resolver.Resolve(project));
        }

        /// <summary>One file, main.hds.</summary>
        public Result Resolve(string source) => Resolve(("main.hds", source));

        public static string Messages(ParsedProject p) => string.Concat(p.Diagnostics.InOrder().Select(d =>
        {
            if (d.Location.File.IsNone) return $"{d.Code} {d.Message}\n";
            var f = p[d.Location.File];
            var (line, col) = f.Text.GetLineCol(d.Location.Span.Start);
            return $"{d.Code} {f.DisplayPath}:{line}:{col} {d.Message}\n";
        }));
    }
}
