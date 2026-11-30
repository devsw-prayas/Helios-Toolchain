using System.Runtime.CompilerServices;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Project;

namespace Helios.Compiler.Tests.Project
{
    public class ProjectLoaderTests : IDisposable
    {
        private readonly DirectoryInfo _temp = Directory.CreateTempSubdirectory("helios-loader-");

        public void Dispose() => _temp.Delete(recursive: true);

        /// <summary>Fixtures/&lt;name&gt;/&lt;name&gt;.hdxproj in the test project's source folder.</summary>
        internal static string Fixture(string name, [CallerFilePath] string caller = "")
        {
            for (var d = new DirectoryInfo(Path.GetDirectoryName(caller)!); d != null; d = d.Parent)
                if (d.EnumerateFiles("*.csproj").Any())
                    return Path.Combine(d.FullName, "Fixtures", name, name + ".hdxproj");
            throw new InvalidOperationException("test project folder not found");
        }

        internal static string Messages(ParsedProject p) => string.Concat(
            CompilerMessages.From(p.Diagnostics, p.Sources).Errors.Select(e =>
                $"{e.Code} {(e.File.Length == 0 ? "" : Path.GetRelativePath(p.RootDirectory, e.File).Replace('\\', '/') + $":{e.Line}:{e.Column} ")}{e.Message}\n"));

        private string Write(string relative, string text)
        {
            var path = Path.Combine(_temp.FullName, relative);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, text);
            return path;
        }

        private static string Model(string name) =>
            $"model {name}:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = default\n";

        private static string RunOf(string name) => $"run {name}():\n    forward(x)\n";

        private static string Order(ParsedProject p) => string.Join(" ", p.CompileOrder.Select(id => p[id].DisplayPath));

        // ── The transformer example as a 4-file project────────────────

        [Fact]
        public void TransformerProjectLoadsCleanly()
        {
            var p = ProjectLoader.Load(Fixture("transformer"));

            Assert.Equal("", Messages(p));
            Assert.Equal("Transformer", p.Project!.Name);
            Assert.Equal(["src/attention.hds", "src/ffn.hds", "src/norm.hds", "src/transformer.hds"], p.Files.Select(f => f.DisplayPath));
            Assert.Equal("src/norm.hds src/attention.hds src/ffn.hds src/transformer.hds", Order(p));
        }

        [Fact]
        public void IncludesAreResolvedRelativeToTheIncludingFile()
        {
            var p = ProjectLoader.Load(Fixture("transformer"));
            var transformer = p.Files.Single(f => f.DisplayPath == "src/transformer.hds");

            Assert.Equal(["src/attention.hds", "src/ffn.hds", "src/norm.hds"], transformer.Includes.Select(id => p[id].DisplayPath));
        }

        [Fact]
        public void EveryFileSharesOneNameTable()
        {
            var p = ProjectLoader.Load(Fixture("transformer"));
            var layerNorm = p.Files.Single(f => f.DisplayPath == "src/norm.hds").Unit.Models[0].Name.Name;

            Assert.Equal("LayerNorm", p.Names[layerNorm]);
            Assert.Equal(p.Sources.Count, p.Files.Length);
        }

        // ── Include errors ────────────────────────────────────────────

        [Fact]
        public void CycleIsReportedWithItsFullPath()
        {
            var p = ProjectLoader.Load(Fixture("cycle"));

            Assert.Equal("H-0300-0007 c.hds:1:1 circular include: a.hds -> b.hds -> c.hds -> a.hds\n", Messages(p));
            Assert.Equal(3, p.CompileOrder.Length);
        }

        [Fact]
        public void SelfIncludeIsACycle()
        {
            Write("a.hds", "include \"a.hds\"\n" + Model("A") + RunOf("A"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds"]);

            Assert.Equal("H-0300-0007 a.hds:1:1 circular include: a.hds -> a.hds\n", Messages(p));
        }

        [Fact]
        public void MissingIncludeIsReportedAtTheInclude()
        {
            var p = ProjectLoader.Load(Fixture("missing_include"));

            Assert.Equal("H-0300-0008 main.hds:1:1 include file 'layers/nope.hds' not found\n", Messages(p));
            Assert.Empty(p[p.CompileOrder[0]].Includes);
        }

        [Fact]
        public void MissingListedFileIsReported()
        {
            Write("a.hds", Model("A") + RunOf("A"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds", "gone.hds"]);

            Assert.Equal("H-0300-0008 source file 'gone.hds' listed in the project was not found\n", Messages(p));
            Assert.Single(p.Files);
        }

        [Fact]
        public void IncludeOutsideTheRootIsReported()
        {
            Write("outside.hds", Model("O"));
            Write("proj/src/a.hds", "include \"../../outside.hds\"\n" + Model("A") + RunOf("A"));
            var p = ProjectLoader.LoadFiles(Path.Combine(_temp.FullName, "proj"), ["src/a.hds"]);

            Assert.Equal("H-0300-0042 src/a.hds:1:1 include \"../../outside.hds\" resolves outside the project root\n", Messages(p));
            Assert.Single(p.Files);
        }

        [Fact]
        public void ParentPathsInsideTheRootAreFine()
        {
            Write("lib/norm.hds", Model("N"));
            Write("src/a.hds", "include \"../lib/norm.hds\"\n" + Model("A") + RunOf("A"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["src/a.hds"]);

            Assert.Equal("", Messages(p));
            Assert.Equal("lib/norm.hds src/a.hds", Order(p));
        }

        [Fact]
        public void ListedFileOutsideTheRootIsReported()
        {
            Write("x.hds", Model("X"));
            var p = ProjectLoader.LoadFiles(Path.Combine(_temp.FullName, "proj"), ["../x.hds"]);

            Assert.Equal("H-0300-0042 source file '../x.hds' is outside the project root\n", Messages(p));
        }

        [Theory]
        [InlineData("a b.hds")]
        [InlineData("norm.txt")]
        [InlineData(".hds")]
        [InlineData("/abs/norm.hds")]
        [InlineData("dir\\\\norm.hds")]
        public void InvalidIncludePathIsReported(string path)
        {
            Write("a.hds", $"include \"{path}\"\n" + Model("A") + RunOf("A"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds"]);

            var e = Assert.Single(CompilerMessages.From(p.Diagnostics, p.Sources).Errors);
            Assert.Equal("H-0300-0045", e.Code);
            Assert.NotNull(e.Note);
        }

        // ── Loading rules ─────────────────────────────────────────────

        [Fact]
        public void UnlistedIncludedFilesAreLoaded()
        {
            Write("main.hds", "include \"lib.hds\"\n" + Model("M"));
            Write("lib.hds", Model("L"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["main.hds"]);

            Assert.Equal(["main.hds", "lib.hds"], p.Files.Select(f => f.DisplayPath));
            Assert.Equal("lib.hds main.hds", Order(p));
        }

        [Fact]
        public void UnincludedListedFilesAreStillLoaded()
        {
            Write("a.hds", Model("A") + RunOf("A"));
            Write("b.hds", Model("B"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds", "b.hds"]);

            Assert.Equal("a.hds b.hds", Order(p));
        }

        [Fact]
        public void FileIncludedTwiceIsLoadedOnce()
        {
            Write("a.hds", "include \"lib.hds\"\ninclude \"./lib.hds\"\n" + Model("A") + RunOf("A"));
            Write("b.hds", "include \"lib.hds\"\n" + Model("B"));
            Write("lib.hds", Model("L"));
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds", "b.hds", "lib.hds"]);

            Assert.Equal(3, p.Files.Length);
            Assert.Single(p.Files[0].Includes);
            Assert.Equal("lib.hds a.hds b.hds", Order(p));
        }

        [Fact]
        public void EntryPointIsLoadedEvenIfNotListed()
        {
            Write("main.hds", Model("M"));
            var proj = Write("p.hdxproj", "<HeliosProject><Compiler><EntryPoint>main.hds</EntryPoint></Compiler></HeliosProject>");
            var p = ProjectLoader.Load(proj);

            Assert.Single(p.Files);
        }

        [Fact]
        public void ParseErrorsInAnyFileAreCollected()
        {
            Write("a.hds", "include \"b.hds\"\n" + Model("A") + RunOf("A"));
            Write("b.hds", "model B:\n    init():\n        self.w = $\n");
            var p = ProjectLoader.LoadFiles(_temp.FullName, ["a.hds"]);

            Assert.Contains("H-0100-0001 b.hds:3:18 unexpected character '$'\n", Messages(p));
        }

        [Fact]
        public void BadProjectFileGivesAnEmptyProject()
        {
            var proj = Write("bad.hdxproj", "<nope/>");
            var p = ProjectLoader.Load(proj);

            Assert.Null(p.Project);
            Assert.Empty(p.Files);
            Assert.Equal("H-0300-0046", Assert.Single(p.Diagnostics.InOrder()).Code);
        }

        [Fact]
        public void CompileOrderIsDeterministic()
        {
            var a = ProjectLoader.Load(Fixture("transformer"));
            var b = ProjectLoader.Load(Fixture("transformer"));
            Assert.Equal(Order(a), Order(b));
        }
    }
}
