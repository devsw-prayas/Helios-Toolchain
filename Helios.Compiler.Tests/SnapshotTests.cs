using Xunit.Sdk;

namespace Helios.Compiler.Tests
{
    public class SnapshotTests : IDisposable
    {
        private readonly DirectoryInfo _dir = Directory.CreateTempSubdirectory("helios-snap-");
        private string File(string name) => Path.Combine(_dir.FullName, "Snapshots", name);

        public void Dispose() => _dir.Delete(recursive: true);

        [Fact]
        public void UpdateWritesThenMatchPasses()
        {
            var path = File("A.B.txt");
            Snapshot.MatchFile("line 1\nline 2\n", path, update: true);

            Assert.True(System.IO.File.Exists(path));
            Snapshot.MatchFile("line 1\nline 2\n", path, update: false);
        }

        [Fact]
        public void LineEndingsAreNormalized()
        {
            var path = File("A.Crlf.txt");
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            System.IO.File.WriteAllText(path, "a\r\nb\r\n");

            Snapshot.MatchFile("a\nb\n", path, update: false);
            Snapshot.MatchFile("a\r\nb\r\n", path, update: false);
        }

        [Fact]
        public void MismatchReportsFirstDifferentLine()
        {
            var path = File("A.Diff.txt");
            Snapshot.MatchFile("same\nold\ntail", path, update: true);

            var e = Assert.Throws<XunitException>(() => Snapshot.MatchFile("same\nnew\ntail", path, update: false));
            Assert.Contains("line 2", e.Message);
            Assert.Contains("expected: old", e.Message);
            Assert.Contains("actual:   new", e.Message);
        }

        [Fact]
        public void ExtraOutputIsAMismatch()
        {
            var path = File("A.Extra.txt");
            Snapshot.MatchFile("a", path, update: true);

            var e = Assert.Throws<XunitException>(() => Snapshot.MatchFile("a\nb", path, update: false));
            Assert.Contains("<end of file>", e.Message);
        }

        [Fact]
        public void MissingSnapshotFailsWithHint()
        {
            var e = Assert.Throws<XunitException>(() => Snapshot.MatchFile("x", File("A.Missing.txt"), update: false));
            Assert.Contains(Snapshot.UpdateVariable, e.Message);
        }

        [Fact]
        public void PathIsUnderTheProjectSnapshotsFolder()
        {
            var path = Snapshot.PathFor(ThisFile(), "Some");

            Assert.Equal("SnapshotTests.Some.txt", Path.GetFileName(path));
            Assert.Equal("Snapshots", Path.GetFileName(Path.GetDirectoryName(path)));
            Assert.True(System.IO.File.Exists(Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(path))!, "Helios.Compiler.Tests.csproj")));
        }

        private static string ThisFile([System.Runtime.CompilerServices.CallerFilePath] string f = "") => f;
    }
}
