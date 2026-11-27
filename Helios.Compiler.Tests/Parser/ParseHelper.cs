using Helios.Compiler.Diagnostics;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Parser
{
    internal sealed record ParseResult(SourceText Source, NameTable Names, DiagnosticBag Diagnostics, string Printed)
    {
        public string Codes => string.Join(" ", Diagnostics.InOrder().Select(d => d.Code));

        public string Messages => ParseHelper.Messages(Source, Diagnostics);

        public CompilationUnit? Tree { get; init; }
    }

    internal static class ParseHelper
    {
        private static readonly SourceFileId File = new(0);

        public static ParseResult Expr(string source)
        {
            var text = new SourceText("test.hds", source);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, File, names, diags);
            var e = Helios.Compiler.Parser.Parser.ParseExpression(text, File, tokens, names, diags);
            return new ParseResult(text, names, diags, AstPrinter.PrintExpr(e, names, text));
        }

        public static ParseResult Unit(string source)
        {
            var text = new SourceText("test.hds", source.Replace("\r\n", "\n"));
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, File, names, diags);
            var unit = Helios.Compiler.Parser.Parser.Parse(text, File, tokens, names, diags);
            return new ParseResult(text, names, diags, AstPrinter.Print(unit, names, text)) { Tree = unit };
        }

        /// <summary>Messages of every diagnostic, with line:col, one per line.</summary>
        public static string Messages(SourceText source, DiagnosticBag diags) =>
            string.Concat(diags.InOrder().Select(d =>
            {
                var (line, col) = source.GetLineCol(d.Location.Span.Start);
                return $"{d.Code} {line}:{col} {d.Message}\n";
            }));
    }
}
