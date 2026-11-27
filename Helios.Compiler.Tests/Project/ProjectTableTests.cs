using Helios.Compiler.Project;
using static Helios.Compiler.Tests.Project.ProjectLoaderTests;

namespace Helios.Compiler.Tests.Project
{
    /// <summary>The project-wide model table and the single run entry point (plan S3.4).</summary>
    public class ProjectTableTests : IDisposable
    {
        private readonly DirectoryInfo _temp = Directory.CreateTempSubdirectory("helios-tables-");

        public void Dispose() => _temp.Delete(recursive: true);

        private ParsedProject LoadSources(params (string Path, string Text)[] files)
        {
            foreach (var (path, text) in files) File.WriteAllText(Path.Combine(_temp.FullName, path), text);
            return ProjectLoader.LoadFiles(_temp.FullName, files.Select(f => f.Path));
        }

        private static string Model(string name) =>
            $"model {name}:\n    init():\n        self.w = param()\n    forward(x):\n        return x\n    backward() = default\n";

        [Fact]
        public void TransformerModelTableAndEntry()
        {
            var p = ProjectLoader.Load(Fixture("transformer"));

            Assert.Equal(["Attention", "FFN", "LayerNorm", "TransformerBlock"], p.Models.Keys.Select(k => p.Names[k]).Order());
            var attention = p.Models.Single(kv => p.Names[kv.Key] == "Attention").Value;
            Assert.Equal("src/attention.hds", p[attention.File].DisplayPath);

            var run = Assert.NotNull(p.EntryRun);
            Assert.Equal("TransformerBlock", p.Names[run.Decl.Model.Name]);
            Assert.Equal("src/transformer.hds", p[run.File].DisplayPath);
        }

        [Fact]
        public void DuplicateModelPointsAtBothDefinitions()
        {
            var p = ProjectLoader.Load(Fixture("duplicate_model"));

            Assert.Equal("H-0300-0006 b.hds:3:7 model 'Block' is already defined at a.hds:1:7\n", Messages(p));
            var kept = Assert.Single(p.Models).Value;
            Assert.Equal("a.hds", p[kept.File].DisplayPath);
        }

        [Fact]
        public void DuplicateModelInOneFile()
        {
            var p = LoadSources(("a.hds", Model("M") + Model("M") + "run M():\n    forward(x)\n"));
            Assert.Equal("H-0300-0006 a.hds:7:7 model 'M' is already defined at a.hds:1:7\n", Messages(p));
        }

        [Fact]
        public void NoRun()
        {
            var p = ProjectLoader.Load(Fixture("no_run"));

            Assert.Equal("H-0300-0043 project has no run entry point\n", Messages(p));
            Assert.Null(p.EntryRun);
            Assert.NotNull(p.Diagnostics.InOrder()[0].Note);
        }

        [Fact]
        public void TwoRuns()
        {
            var p = ProjectLoader.Load(Fixture("two_runs"));

            Assert.Equal("H-0300-0044 b.hds:8:5 project has more than one run entry point; the first is at a.hds:8:5\n", Messages(p));
            Assert.Equal("a.hds", p[p.EntryRun!.Value.File].DisplayPath);
        }

        [Fact]
        public void RunOfAnUndefinedModel()
        {
            var p = LoadSources(("a.hds", Model("A") + "run Missing():\n    forward(x)\n"));
            Assert.Equal("H-0300-0015 a.hds:7:5 run references undefined model 'Missing'\n", Messages(p));
        }

        [Fact]
        public void RunMayNameAModelFromAnotherFile()
        {
            var p = LoadSources(("lib.hds", Model("Net")), ("main.hds", "include \"lib.hds\"\nrun Net():\n    forward(x)\n"));
            // main.hds has no model of its own, which the parser reports; the run itself resolves.
            Assert.Equal("H-0200-0001 main.hds:4:1 a file must define at least one model\n", Messages(p));
            Assert.NotNull(p.EntryRun);
        }

        [Fact]
        public void EmptyProjectReportsNothingExtra()
        {
            var p = ProjectLoader.LoadFiles(_temp.FullName, []);
            Assert.Equal("", Messages(p));
            Assert.Empty(p.Models);
        }
    }
}
