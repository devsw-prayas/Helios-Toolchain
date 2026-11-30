using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;

namespace Helios.Compiler.Registry.Tests
{
    /// <summary>
    /// HDS error codes are a public contract (tools and docs quote them), so they are locked in DiagnosticCodes.lock.
    /// A new code must be appended to the lock file; an existing one may be reworded but never removed or renumbered.
    /// </summary>
    public class DiagnosticCodeStabilityTests
    {
        private static readonly Regex CodeShape = new(@"^[HW]-(0100|0200|0300|0400|0500|0600|0700)-\d{4}$", RegexOptions.CultureInvariant);

        private static string[] Locked([CallerFilePath] string self = "")
        {
            var path = Path.Combine(Path.GetDirectoryName(self)!, "DiagnosticCodes.lock");
            return File.ReadAllLines(path).Where(l => l.Length > 0 && l[0] != '#').ToArray();
        }

        [Fact]
        public void EveryCodeHasTheStageBlockShape()
        {
            foreach (var code in DiagnosticRegistry.Diagnostics.Keys)
                Assert.True(CodeShape.IsMatch(code), $"{code} is not H|W-<stage>-NNNN");
        }

        [Fact]
        public void NoLockedCodeWasRemoved()
        {
            var missing = Locked().Where(c => !DiagnosticRegistry.Diagnostics.ContainsKey(c)).ToArray();
            Assert.True(missing.Length == 0, "removed or renumbered codes: " + string.Join(", ", missing));
        }

        [Fact]
        public void EveryCodeIsLocked()
        {
            var locked = Locked().ToHashSet(StringComparer.Ordinal);
            var unlocked = DiagnosticRegistry.Diagnostics.Keys.Where(c => !locked.Contains(c)).Order(StringComparer.Ordinal).ToArray();
            Assert.True(unlocked.Length == 0, "append these to DiagnosticCodes.lock: " + string.Join(", ", unlocked));
        }

        [Fact]
        public void LockFileHasNoDuplicates()
        {
            var lines = Locked();
            Assert.Equal(lines.Length, lines.Distinct(StringComparer.Ordinal).Count());
        }

        [Fact]
        public void NewCodesAreAppendedWithinTheirBlock()
        {
            // Within one stage block the lock lists codes in increasing number, so a later line never takes a lower slot.
            var last = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var code in Locked())
            {
                var block = code[..6];
                var n = int.Parse(code.AsSpan(7), System.Globalization.CultureInfo.InvariantCulture);
                if (last.TryGetValue(block, out var prev)) Assert.True(n > prev, $"{code} is out of order in {block}");
                last[block] = n;
            }
        }

        [Fact]
        public void EveryNoteBelongsToARegisteredCode()
        {
            foreach (var code in DiagnosticRegistry.Notes.Keys)
                Assert.True(DiagnosticRegistry.Diagnostics.ContainsKey(code), $"note for unregistered {code}");
        }

        [Fact]
        public void EveryMessageIsNonEmpty()
        {
            foreach (var (code, message) in DiagnosticRegistry.Diagnostics)
                Assert.False(string.IsNullOrWhiteSpace(message), code);
        }
    }
}
