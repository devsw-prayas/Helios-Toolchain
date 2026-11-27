using Helios.Compiler.Diagnostics;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Diagnostics
{
    public class DiagnosticBagTests
    {
        private static SourceLocation At(int file, int start) => new(new SourceFileId(file), new TextSpan(start, 1));

        [Fact]
        public void MessageAndSeverityComeFromTheRegistry()
        {
            var bag = new DiagnosticBag();
            var e = bag.Report("H-0100-0001", At(0, 3));
            var w = bag.Report("W-0300-0001", At(0, 5));

            Assert.Equal("unexpected character", e.Message);
            Assert.Equal(DiagnosticSeverity.Error, e.Severity);
            Assert.Equal(DiagnosticSeverity.Warning, w.Severity);
            Assert.Equal(1, bag.ErrorCount);
            Assert.Equal(1, bag.WarningCount);
            Assert.True(bag.HasErrors);
        }

        [Fact]
        public void NoteIsAttachedWhenRegistered()
        {
            var bag = new DiagnosticBag();

            Assert.Equal("precision hierarchy is f16 < bf16 < f32 < f64", bag.Report("H-0200-0023", At(0, 0)).Note);
            Assert.Null(bag.Report("H-0100-0001", At(0, 0)).Note);
        }

        [Fact]
        public void MessageOverrideKeepsCodeAndNote()
        {
            var bag = new DiagnosticBag();
            var d = bag.Report("H-0200-0006", At(0, 0), "expected NAME got ':'");

            Assert.Equal("H-0200-0006", d.Code);
            Assert.Equal("expected NAME got ':'", d.Message);
        }

        [Fact]
        public void UnregisteredCodeIsAnInternalError()
        {
            var bag = new DiagnosticBag();

            Assert.Throws<InvalidOperationException>(() => bag.Report("H-0100-9999", At(0, 0)));
            Assert.Equal(0, bag.Count);
        }

        [Fact]
        public void WarningsAloneAreNotErrors()
        {
            var bag = new DiagnosticBag();
            bag.Report("W-0200-0001", At(0, 0));

            Assert.False(bag.HasErrors);
        }

        [Fact]
        public void OrderIsFileThenOffsetThenInsertion()
        {
            var bag = new DiagnosticBag();
            bag.Report("H-0100-0003", At(1, 4));  // 0
            bag.Report("H-0100-0001", At(0, 9));  // 1
            bag.Report("H-0100-0002", At(0, 2));  // 2
            bag.Report("H-0100-0004", At(1, 4));  // 3: same position as 0, reported later
            bag.Report("H-0100-0007", SourceLocation.None); // 4: no file sorts first

            Assert.Equal(["H-0100-0007", "H-0100-0002", "H-0100-0001", "H-0100-0003", "H-0100-0004"],
                         bag.InOrder().Select(d => d.Code));
        }

        [Fact]
        public void OrderIsDeterministic()
        {
            DiagnosticBag Make()
            {
                var b = new DiagnosticBag();
                for (int i = 0; i < 200; i++) b.Report(i % 2 == 0 ? "H-0100-0001" : "W-0300-0001", At(i % 3, (i * 37) % 50));
                return b;
            }

            Assert.Equal(Make().InOrder(), Make().InOrder());
        }

        [Fact]
        public void AddRangeMergesCounts()
        {
            var a = new DiagnosticBag();
            var b = new DiagnosticBag();
            a.Report("W-0300-0001", At(0, 0));
            b.Report("H-0100-0001", At(0, 0));
            b.Report("H-0100-0002", At(0, 1));
            a.AddRange(b);

            Assert.Equal(3, a.Count);
            Assert.Equal(2, a.ErrorCount);
        }

        [Theory]
        [InlineData("H-0100-0001", DiagnosticSeverity.Error)]
        [InlineData("W-0400-0001", DiagnosticSeverity.Warning)]
        public void SeverityFromPrefix(string code, DiagnosticSeverity expected) =>
            Assert.Equal(expected, DiagnosticBag.SeverityOf(code));

        [Fact]
        public void CodeWithoutPrefixThrows() =>
            Assert.Throws<InvalidOperationException>(() => DiagnosticBag.SeverityOf("X-0100-0001"));
    }
}
