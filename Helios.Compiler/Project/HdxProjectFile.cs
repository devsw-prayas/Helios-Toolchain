using System.Collections.Immutable;
using System.Xml;
using System.Xml.Linq;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Text;

namespace Helios.Compiler.Project
{
    /// <summary>
    /// A <c>.hdxproj</c> file (Transpiler-Design §3), compiler side. This is a copy of the app's
    /// <c>Helios.Transpiler.Models.HdxProject</c> parsing, kept separate so the compiler never references the WPF
    /// project. Paths are stored as written; <see cref="ResolvePath"/> makes them absolute against the project folder.
    /// </summary>
    public sealed class HdxProjectFile
    {
        public const string RootElement = "HeliosProject";

        public string ProjectFilePath { get; }
        public string ProjectDirectory { get; }

        public string Name { get; init; } = "";
        public string Author { get; init; } = "";
        public string Created { get; init; } = "";
        public string Modified { get; init; } = "";

        public string EntryPoint { get; init; } = "";
        public string OutputPath { get; init; } = "";
        public int OptimizationLevel { get; init; } = 2;
        public bool EmitDebug { get; init; } = true;

        /// <summary>Source files as listed in <c>&lt;Sources&gt;</c>, relative to the project folder, in file order.</summary>
        public ImmutableArray<string> SourceFiles { get; init; } = [];

        public HdxProjectFile(string projectFilePath)
        {
            ProjectFilePath = Path.GetFullPath(projectFilePath);
            ProjectDirectory = Path.GetDirectoryName(ProjectFilePath)!;
        }

        public string ResolvePath(string relative) => Path.GetFullPath(Path.Combine(ProjectDirectory, relative));

        /// <summary>Reads and parses a project file. Returns null and reports H-0300-0046 if it can't be used.</summary>
        public static HdxProjectFile? Load(string path, DiagnosticBag diags)
        {
            string xml;
            try
            {
                xml = File.ReadAllText(path);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                diags.Report("H-0300-0046", SourceLocation.None, $"project file '{path}' could not be read: {e.Message}");
                return null;
            }
            return Parse(xml, path, diags);
        }

        /// <summary>Parses project XML. Returns null and reports H-0300-0046 if the XML or its root is wrong.</summary>
        public static HdxProjectFile? Parse(string xml, string path, DiagnosticBag diags)
        {
            XDocument doc;
            try
            {
                doc = XDocument.Parse(xml);
            }
            catch (XmlException e)
            {
                diags.Report("H-0300-0046", SourceLocation.None, $"project file '{path}' is not valid XML: {e.Message}");
                return null;
            }

            var root = doc.Root;
            if (root is null || root.Name.LocalName != RootElement)
            {
                diags.Report("H-0300-0046", SourceLocation.None, $"project file '{path}' has no <{RootElement}> root element");
                return null;
            }

            var meta = root.Element("Metadata");
            var compiler = root.Element("Compiler");
            var sources = ImmutableArray.CreateBuilder<string>();
            foreach (var file in root.Element("Sources")?.Elements("File") ?? [])
            {
                var p = file.Attribute("path")?.Value;
                if (!string.IsNullOrWhiteSpace(p)) sources.Add(p.Trim());
            }

            return new HdxProjectFile(path)
            {
                Name = meta?.Element("Name")?.Value ?? Path.GetFileNameWithoutExtension(path),
                Author = meta?.Element("Author")?.Value ?? "",
                Created = meta?.Element("Created")?.Value ?? "",
                Modified = meta?.Element("Modified")?.Value ?? "",
                EntryPoint = compiler?.Element("EntryPoint")?.Value ?? "",
                OutputPath = compiler?.Element("OutputPath")?.Value ?? "",
                OptimizationLevel = int.TryParse(compiler?.Element("OptimizationLevel")?.Value, out var level) ? level : 2,
                EmitDebug = !bool.TryParse(compiler?.Element("EmitDebug")?.Value, out var debug) || debug,
                SourceFiles = sources.ToImmutable(),
            };
        }
    }
}
