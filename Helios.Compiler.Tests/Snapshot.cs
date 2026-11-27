using System.Runtime.CompilerServices;
using Xunit.Sdk;

namespace Helios.Compiler.Tests
{
    /// <summary>
    /// Golden-text assertions. <c>Snapshot.Match(actual)</c> compares against
    /// <c>Snapshots/&lt;Class&gt;.&lt;Test&gt;.txt</c> in the test project. Run with
    /// <c>HELIOS_UPDATE_SNAPSHOTS=1</c> to (re)write the files instead of comparing.
    /// Line endings are normalized to <c>\n</c> on both sides, so git's CRLF conversion never causes a mismatch.
    /// </summary>
    public static class Snapshot
    {
        public const string UpdateVariable = "HELIOS_UPDATE_SNAPSHOTS";

        public static void Match(string actual, [CallerFilePath] string callerFile = "", [CallerMemberName] string test = "")
        {
            var update = Environment.GetEnvironmentVariable(UpdateVariable) == "1";
            MatchFile(actual, PathFor(callerFile, test), update);
        }

        /// <summary>Snapshots/&lt;Class&gt;.&lt;Test&gt;.txt under the project folder that contains the caller's source file.</summary>
        public static string PathFor(string callerFile, string test)
        {
            var cls = Path.GetFileNameWithoutExtension(callerFile);
            var dir = Path.GetDirectoryName(callerFile)!;
            for (var d = new DirectoryInfo(dir); d != null; d = d.Parent)
            {
                if (d.EnumerateFiles("*.csproj").Any()) { dir = d.FullName; break; }
            }
            return Path.Combine(dir, "Snapshots", $"{cls}.{test}.txt");
        }

        public static void MatchFile(string actual, string path, bool update)
        {
            actual = Normalize(actual);
            if (update)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                File.WriteAllText(path, actual);
                return;
            }

            if (!File.Exists(path))
                throw new XunitException($"snapshot missing: {path}\nrun the tests with {UpdateVariable}=1 to create it");

            var expected = Normalize(File.ReadAllText(path));
            if (expected == actual) return;

            var e = expected.Split('\n');
            var a = actual.Split('\n');
            int line = 0;
            while (line < e.Length && line < a.Length && e[line] == a[line]) line++;
            throw new XunitException(
                $"snapshot mismatch: {path}\n" +
                $"first difference at line {line + 1}\n" +
                $"  expected: {(line < e.Length ? e[line] : "<end of file>")}\n" +
                $"  actual:   {(line < a.Length ? a[line] : "<end of file>")}\n" +
                $"run the tests with {UpdateVariable}=1 to accept the new output");
        }

        private static string Normalize(string s) => s.Replace("\r\n", "\n").Replace('\r', '\n');
    }
}
