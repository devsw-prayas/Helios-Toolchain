using Helios.Compiler.Registry;

namespace Helios.Compiler.Hlx
{
    /// <summary>One verifier finding. <see cref="Code"/> is an H-0700 entry in DiagnosticRegistry.</summary>
    /// <param name="Instruction">Index in CODE, or -1.</param>
    /// <param name="Tensor">SSA id, or -1.</param>
    public readonly record struct HlxDiagnostic(string Code, string Detail, int Instruction = -1, int Tensor = -1)
    {
        public string Message =>
            Code is null ? "" : DiagnosticRegistry.Diagnostics.TryGetValue(Code, out var m) ? m : Code;

        public override string ToString()
        {
            var where = Instruction >= 0 ? $" [inst {Instruction}]" : Tensor >= 0 ? $" [%{Tensor}]" : "";
            return $"{Code}{where}: {Message} ({Detail})";
        }
    }
}
