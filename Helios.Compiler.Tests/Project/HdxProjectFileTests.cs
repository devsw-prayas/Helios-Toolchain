using Helios.Compiler.Diagnostics;
using Helios.Compiler.Project;

namespace Helios.Compiler.Tests.Project
{
    public class HdxProjectFileTests
    {
        private const string Sample = """
            <?xml version="1.0" encoding="utf-8"?>
            <HeliosProject version="1.0">
                <Metadata>
                    <Name>Transformer</Name>
                    <Author>StormWeaver</Author>
                    <Created>2026-03-10</Created>
                    <Modified>2026-03-11</Modified>
                </Metadata>
                <Compiler>
                    <EntryPoint>src/transformer.hds</EntryPoint>
                    <OutputPath>out/transformer.hlx</OutputPath>
                    <OptimizationLevel>3</OptimizationLevel>
                    <EmitDebug>false</EmitDebug>
                </Compiler>
                <Sources>
                    <File path="src/attention.hds" />
                    <File path="src/ffn.hds" />
                    <File path="  " />
                    <File />
                    <File path="src/transformer.hds" />
                </Sources>
            </HeliosProject>
            """;

        [Fact]
        public void ParsesEveryField()
        {
            var diags = new DiagnosticBag();
            var p = HdxProjectFile.Parse(Sample, Path.Combine("C:\\proj", "t.hdxproj"), diags);

            Assert.NotNull(p);
            Assert.Equal(0, diags.Count);
            Assert.Equal("Transformer", p.Name);
            Assert.Equal("StormWeaver", p.Author);
            Assert.Equal("2026-03-10", p.Created);
            Assert.Equal("2026-03-11", p.Modified);
            Assert.Equal("src/transformer.hds", p.EntryPoint);
            Assert.Equal("out/transformer.hlx", p.OutputPath);
            Assert.Equal(3, p.OptimizationLevel);
            Assert.False(p.EmitDebug);
            Assert.Equal(new[] { "src/attention.hds", "src/ffn.hds", "src/transformer.hds" }, p.SourceFiles.ToArray());
        }

        [Fact]
        public void DefaultsWhenSectionsAreMissing()
        {
            var p = HdxProjectFile.Parse("<HeliosProject/>", "C:\\proj\\empty.hdxproj", new DiagnosticBag());

            Assert.NotNull(p);
            Assert.Equal("empty", p.Name);
            Assert.Equal(2, p.OptimizationLevel);
            Assert.True(p.EmitDebug);
            Assert.Empty(p.SourceFiles);
        }

        [Fact]
        public void ResolvesPathsAgainstTheProjectFolder()
        {
            var p = HdxProjectFile.Parse("<HeliosProject/>", "C:\\proj\\a.hdxproj", new DiagnosticBag())!;

            Assert.Equal("C:\\proj", p.ProjectDirectory);
            Assert.Equal(Path.GetFullPath("C:\\proj\\src\\x.hds"), p.ResolvePath("src/x.hds"));
        }

        [Theory]
        [InlineData("<HeliosProject>", "is not valid XML")]
        [InlineData("<Project/>", "has no <HeliosProject> root element")]
        public void BadXmlIsReported(string xml, string message)
        {
            var diags = new DiagnosticBag();
            Assert.Null(HdxProjectFile.Parse(xml, "x.hdxproj", diags));

            var d = Assert.Single(diags.InOrder());
            Assert.Equal("H-0300-0046", d.Code);
            Assert.Contains(message, d.Message);
        }

        [Fact]
        public void MissingFileIsReported()
        {
            var diags = new DiagnosticBag();
            Assert.Null(HdxProjectFile.Load(Path.Combine(Path.GetTempPath(), "helios-no-such-dir", "p.hdxproj"), diags));
            Assert.Equal("H-0300-0046", Assert.Single(diags.InOrder()).Code);
        }

        [Fact]
        public void LoadReadsFromDisk()
        {
            var dir = Directory.CreateTempSubdirectory("helios-proj-");
            try
            {
                var path = Path.Combine(dir.FullName, "t.hdxproj");
                File.WriteAllText(path, Sample);
                var p = HdxProjectFile.Load(path, new DiagnosticBag());
                Assert.Equal(3, p!.SourceFiles.Length);
                Assert.Equal(dir.FullName.TrimEnd(Path.DirectorySeparatorChar), p.ProjectDirectory);
            }
            finally
            {
                dir.Delete(recursive: true);
            }
        }
    }
}
