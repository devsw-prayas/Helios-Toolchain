using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Text
{
    public class SourceMapTests
    {
        [Fact]
        public void IdsAreDenseInLoadOrder()
        {
            var map = new SourceMap();
            var a = map.Add(new SourceText("a.hds", "x"));
            var b = map.Add(new SourceText("b.hds", "y"));

            Assert.Equal(0, a.Value);
            Assert.Equal(1, b.Value);
            Assert.Equal(2, map.Count);
            Assert.Equal("y", map[b].Text);
            Assert.Equal([a, b], map.Files.Select(f => f.Id));
        }

        [Fact]
        public void SamePathTwiceIsAnInternalError()
        {
            var map = new SourceMap();
            map.Add(new SourceText("src/a.hds", "x"));

            Assert.Throws<InvalidOperationException>(() => map.Add(new SourceText("src/./a.hds", "x")));
        }

        [Fact]
        public void LookupNormalizesPaths()
        {
            var map = new SourceMap();
            var id = map.Add(new SourceText(Path.Combine("src", "layers", "norm.hds"), ""));

            Assert.True(map.TryGetId(Path.Combine("src", "x", "..", "layers", "norm.hds"), out var found));
            Assert.Equal(id, found);
            Assert.False(map.TryGetId("other.hds", out _));
        }

        [Fact]
        public void GetOrLoadReadsOnce()
        {
            var dir = Directory.CreateTempSubdirectory("helios-map-");
            try
            {
                var file = Path.Combine(dir.FullName, "m.hds");
                File.WriteAllText(file, "model M:\n");
                var map = new SourceMap();

                var first = map.GetOrLoad(file);
                File.WriteAllText(file, "changed");
                var second = map.GetOrLoad(file);

                Assert.Equal(first, second);
                Assert.Equal(1, map.Count);
                Assert.Equal("model M:\n", map[first].Text);
            }
            finally
            {
                dir.Delete(recursive: true);
            }
        }

        [Fact]
        public void LocationMapsToLineCol()
        {
            var map = new SourceMap();
            var id = map.Add(new SourceText("a.hds", "ab\ncd"));

            Assert.Equal((2, 2), map.GetLineCol(new SourceLocation(id, new TextSpan(4, 1))));
        }

        [Fact]
        public void UnknownIdThrows()
        {
            var map = new SourceMap();
            Assert.Throws<ArgumentOutOfRangeException>(() => map[SourceFileId.None]);
            Assert.Throws<ArgumentOutOfRangeException>(() => map[new SourceFileId(0)]);
        }
    }
}
