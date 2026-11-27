using Helios.Compiler.Text;

namespace Helios.Compiler.Diagnostics
{
    /// <summary>An error as shown to the user (Transpiler-Design §9). Built from a <see cref="Diagnostic"/>.</summary>
    public sealed class CompilerError
    {
        public string Code { get; }     // e.g. "H-0300-0009"
        public string Stage { get; }    // e.g. "resolver"
        public string File { get; }
        public int Line { get; }        // 1-based, 0 when the location has no file
        public int Column { get; }      // 1-based, 0 when the location has no file
        public string Message { get; }
        public string? Note { get; }    // optional hint

        internal CompilerError(string code, string stage, string file, int line, int column, string message, string? note)
        {
            Code = code;
            Stage = stage;
            File = file;
            Line = line;
            Column = column;
            Message = message;
            Note = note;
        }

        public override string ToString() => CompilerMessages.Format("error", Code, Stage, File, Line, Column, Message, Note);
    }

    /// <summary>A warning as shown to the user. Same shape as <see cref="CompilerError"/>.</summary>
    public sealed class CompilerWarning
    {
        public string Code { get; }
        public string Stage { get; }
        public string File { get; }
        public int Line { get; }
        public int Column { get; }
        public string Message { get; }
        public string? Note { get; }

        internal CompilerWarning(string code, string stage, string file, int line, int column, string message, string? note)
        {
            Code = code;
            Stage = stage;
            File = file;
            Line = line;
            Column = column;
            Message = message;
            Note = note;
        }

        public override string ToString() => CompilerMessages.Format("warning", Code, Stage, File, Line, Column, Message, Note);
    }

    public static class CompilerMessages
    {
        /// <summary>Stage name from the code's SSSS block (spec §13 stage codes).</summary>
        public static string StageOf(string code) => code.Length >= 6 ? code.AsSpan(2, 4) switch
        {
            "0100" => "lexer",
            "0200" => "parser",
            "0300" => "resolver",
            "0400" => "scalar folder",
            "0500" => "emitter",
            "0600" => "type checker",
            "0700" => "hlx verifier",
            _ => "unknown",
        } : "unknown";

        /// <summary>Splits a bag into user-facing errors and warnings, in <see cref="DiagnosticBag.InOrder"/> order.</summary>
        public static (List<CompilerError> Errors, List<CompilerWarning> Warnings) From(DiagnosticBag bag, SourceMap map)
        {
            var errors = new List<CompilerError>(bag.ErrorCount);
            var warnings = new List<CompilerWarning>(bag.WarningCount);
            foreach (var d in bag.InOrder())
            {
                string file = "";
                int line = 0, col = 0;
                if (!d.Location.File.IsNone)
                {
                    var text = map[d.Location.File];
                    file = text.Path;
                    (line, col) = text.GetLineCol(d.Location.Span.Start);
                }

                var stage = StageOf(d.Code);
                if (d.IsError) errors.Add(new CompilerError(d.Code, stage, file, line, col, d.Message, d.Note));
                else warnings.Add(new CompilerWarning(d.Code, stage, file, line, col, d.Message, d.Note));
            }
            return (errors, warnings);
        }

        internal static string Format(string kind, string code, string stage, string file, int line, int col, string message, string? note)
        {
            var where = file.Length == 0 ? "" : $" {file}:{line}:{col}";
            return $"{kind} {code} [{stage}]{where}: {message}" + (note is null ? "" : $"\n  note: {note}");
        }
    }
}
