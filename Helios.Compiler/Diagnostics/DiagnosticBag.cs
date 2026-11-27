using Helios.Compiler.Registry;
using Helios.Compiler.Text;

namespace Helios.Compiler.Diagnostics
{
    /// <summary>
    /// Append-only collection of diagnostics for one compilation. Stages report here and keep going; they never
    /// throw for user errors. <see cref="InOrder"/> sorts deterministically by (file, offset, insertion).
    /// </summary>
    public sealed class DiagnosticBag
    {
        private readonly List<Diagnostic> _items = [];

        public int Count => _items.Count;
        public int ErrorCount { get; private set; }
        public int WarningCount => _items.Count - ErrorCount;
        public bool HasErrors => ErrorCount > 0;

        /// <summary>Reports a registered code using its registry message.</summary>
        public Diagnostic Report(string code, SourceLocation location) => Report(code, location, null);

        /// <summary>
        /// Reports a registered code. <paramref name="message"/> replaces the registry text when the stage has a
        /// more specific wording (e.g. naming the token found). The note always comes from the registry.
        /// </summary>
        /// <exception cref="InvalidOperationException">The code is not in DiagnosticRegistry, which is an internal error.</exception>
        public Diagnostic Report(string code, SourceLocation location, string? message)
        {
            if (!DiagnosticRegistry.Diagnostics.TryGetValue(code, out var registered))
                throw new InvalidOperationException($"diagnostic code {code} is not registered");

            var severity = SeverityOf(code);
            DiagnosticRegistry.Notes.TryGetValue(code, out var note);
            var d = new Diagnostic(code, severity, location, message ?? registered, note);
            _items.Add(d);
            if (severity == DiagnosticSeverity.Error) ErrorCount++;
            return d;
        }

        /// <summary>Appends every diagnostic of another bag, keeping its insertion order.</summary>
        public void AddRange(DiagnosticBag other)
        {
            foreach (var d in other._items)
            {
                _items.Add(d);
                if (d.IsError) ErrorCount++;
            }
        }

        /// <summary>
        /// Sorted by file id, then span start, then insertion order. Diagnostics without a file sort first.
        /// The result is the same for the same input every time.
        /// </summary>
        public Diagnostic[] InOrder()
        {
            var keyed = new (int File, int Start, int Seq)[_items.Count];
            for (int i = 0; i < _items.Count; i++)
                keyed[i] = (_items[i].Location.File.Value, _items[i].Location.Span.Start, i);
            Array.Sort(keyed);

            var result = new Diagnostic[keyed.Length];
            for (int i = 0; i < keyed.Length; i++) result[i] = _items[keyed[i].Seq];
            return result;
        }

        /// <summary><c>H-</c> codes are errors, <c>W-</c> codes are warnings.</summary>
        public static DiagnosticSeverity SeverityOf(string code) => code switch
        {
            ['H', '-', ..] => DiagnosticSeverity.Error,
            ['W', '-', ..] => DiagnosticSeverity.Warning,
            _ => throw new InvalidOperationException($"diagnostic code {code} has no severity prefix"),
        };
    }
}
