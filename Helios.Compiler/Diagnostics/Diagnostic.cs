using Helios.Compiler.Text;

namespace Helios.Compiler.Diagnostics
{
    public enum DiagnosticSeverity : byte
    {
        Error,
        Warning,
    }

    /// <summary>One reported problem. <see cref="Code"/> is a DiagnosticRegistry key (e.g. H-0100-0001).</summary>
    /// <param name="Note">Optional hint, taken from DiagnosticRegistry.Notes when the code has one.</param>
    public readonly record struct Diagnostic(
        string Code,
        DiagnosticSeverity Severity,
        SourceLocation Location,
        string Message,
        string? Note)
    {
        public bool IsError => Severity == DiagnosticSeverity.Error;

        public override string ToString() =>
            $"{(IsError ? "error" : "warning")} {Code} {Location}: {Message}" + (Note is null ? "" : $" (note: {Note})");
    }
}
