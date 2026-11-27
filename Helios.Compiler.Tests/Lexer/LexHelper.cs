using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Lexer
{
    internal sealed record LexResult(SourceText Source, TokenBuffer Tokens, DiagnosticBag Diagnostics, NameTable Names)
    {
        /// <summary>Kinds without the "Kd" prefix, space separated: "Name Equals Name NewLine EoF".</summary>
        public string Kinds
        {
            get
            {
                var sb = new StringBuilder();
                foreach (var t in Tokens.AsSpan())
                {
                    if (sb.Length > 0) sb.Append(' ');
                    sb.Append(t.Kind.ToString().AsSpan(2));
                }
                return sb.ToString();
            }
        }

        /// <summary>Diagnostic codes in bag order, space separated.</summary>
        public string Codes => string.Join(" ", Diagnostics.InOrder().Select(d => d.Code));

        public string Text(in Token t) => Source.Text.Substring(t.Start, t.Length);

        /// <summary>Golden dump: one token per line as <c>Kind start+length "text"</c>, then the diagnostics.</summary>
        public string Dump()
        {
            var sb = new StringBuilder();
            foreach (var t in Tokens.AsSpan())
            {
                sb.Append(t.Kind).Append(' ').Append(t.Start).Append('+').Append(t.Length);
                if (t.Length > 0) sb.Append(" \"").Append(Escape(Text(t))).Append('"');
                sb.Append('\n');
            }
            foreach (var d in Diagnostics.InOrder())
            {
                var (line, col) = Source.GetLineCol(d.Location.Span.Start);
                sb.Append($"{d.Code} {line}:{col} {d.Message}\n");
            }
            return sb.ToString();
        }

        private static string Escape(string s) => s.Replace("\\", "\\\\").Replace("\r", "\\r").Replace("\n", "\\n").Replace("\t", "\\t");
    }

    internal static class LexHelper
    {
        public static LexResult Lex(string source)
        {
            var text = new SourceText("test.hds", source);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new SourceFileId(0), names, diags);
            return new LexResult(text, tokens, diags, names);
        }

        public static void AssertWellFormed(TokenBuffer tokens)
        {
            Assert.True(tokens.Count > 0);
            Assert.Equal(TokenKind.KdEoF, tokens[tokens.Count - 1].Kind);
            int depth = 0, prevEnd = 0;
            for (int i = 0; i < tokens.Count; i++)
            {
                var t = tokens[i];
                if (t.Kind == TokenKind.KdIndent) depth++;
                if (t.Kind == TokenKind.KdDedent) depth--;
                Assert.True(depth >= 0, $"dedent below zero at token {i}");
                Assert.True(t.Start >= prevEnd, $"token {i} overlaps the previous one");
                Assert.True(t.Kind != TokenKind.KdEoF || i == tokens.Count - 1, "EOF before the end");
                prevEnd = t.End;
            }
            Assert.Equal(0, depth);
        }
    }
}
