using System.Text;
using Helios.Compiler.Text;

namespace Helios.Compiler.Diagnostics
{
    /// <summary>
    /// Renders diagnostics as text with the offending source line and a caret underline:
    /// <code>
    /// error[H-0200-0016]: unexpected token in block
    ///  --> model.hds:3:9
    ///   |
    /// 3 |         pass
    ///   |         ^^^^
    ///   = note: ...
    /// </code>
    /// Tabs are shown as <see cref="TabWidth"/> spaces in both the line and the underline, so the caret stays aligned.
    /// A span that runs past its first line is underlined to the end of that line. An empty span gets one caret.
    /// </summary>
    public static class DiagnosticRenderer
    {
        public const int TabWidth = 4;

        /// <summary>Every diagnostic of the bag in <see cref="DiagnosticBag.InOrder"/> order, separated by blank lines.</summary>
        public static string RenderAll(DiagnosticBag bag, SourceMap map)
        {
            var sb = new StringBuilder();
            foreach (var d in bag.InOrder())
            {
                if (sb.Length > 0) sb.Append('\n');
                Append(sb, d, d.Location.File.IsNone ? null : map[d.Location.File]);
            }
            return sb.ToString();
        }

        /// <summary>Every diagnostic of a single-file compilation. Diagnostics of other files are rendered without source.</summary>
        public static string RenderAll(DiagnosticBag bag, SourceText text, SourceFileId file)
        {
            var sb = new StringBuilder();
            foreach (var d in bag.InOrder())
            {
                if (sb.Length > 0) sb.Append('\n');
                Append(sb, d, d.Location.File == file ? text : null);
            }
            return sb.ToString();
        }

        public static string Render(in Diagnostic d, SourceText? text)
        {
            var sb = new StringBuilder();
            Append(sb, d, text);
            return sb.ToString();
        }

        private static void Append(StringBuilder sb, in Diagnostic d, SourceText? text)
        {
            sb.Append(d.IsError ? "error" : "warning").Append('[').Append(d.Code).Append("]: ").Append(d.Message).Append('\n');

            if (text is null)
            {
                if (d.Note is not null) sb.Append(" = note: ").Append(d.Note).Append('\n');
                return;
            }

            var span = d.Location.Span;
            int start = Math.Clamp(span.Start, 0, text.Length);
            var (line, col) = text.GetLineCol(start);
            var lineSpan = text.GetLineSpan(line);
            var lineText = text.GetLineText(line);

            // Underline [start, end) clipped to this line; at least one caret. A span starting on the line break
            // (or between \r and \n) puts the caret just past the last character.
            int caretFrom = Math.Min(start - lineSpan.Start, lineText.Length);
            int caretTo = Math.Clamp(span.End - lineSpan.Start, caretFrom, lineText.Length);

            var gutter = line.ToString(System.Globalization.CultureInfo.InvariantCulture);
            var pad = new string(' ', gutter.Length);

            sb.Append(pad).Append("--> ").Append(text.Path).Append(':').Append(line).Append(':').Append(col).Append('\n');
            sb.Append(pad).Append(" |\n");
            sb.Append(gutter).Append(" | ");
            AppendExpanded(sb, lineText);
            sb.Append('\n');

            sb.Append(pad).Append(" | ");
            int lead = VisualWidth(lineText[..caretFrom]);
            int width = Math.Max(1, VisualWidth(lineText[caretFrom..caretTo]));
            sb.Append(' ', lead).Append('^', width).Append('\n');

            if (d.Note is not null) sb.Append(pad).Append(" = note: ").Append(d.Note).Append('\n');
        }

        private static void AppendExpanded(StringBuilder sb, ReadOnlySpan<char> s)
        {
            foreach (var c in s)
                if (c == '\t') sb.Append(' ', TabWidth);
                else sb.Append(c);
        }

        private static int VisualWidth(ReadOnlySpan<char> s)
        {
            int w = 0;
            foreach (var c in s) w += c == '\t' ? TabWidth : 1;
            return w;
        }
    }
}
