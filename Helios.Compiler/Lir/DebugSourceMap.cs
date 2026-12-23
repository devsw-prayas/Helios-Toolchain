using System.Globalization;
using System.Text;
using Helios.Compiler.Hir;
using Helios.Compiler.Text;

namespace Helios.Compiler.Lir
{
    /// <summary>
    /// Writes the debug source map that goes beside a <c>.hlx</c> image: for each instruction, the source position it was
    /// lowered from. The image itself carries no debug data.
    /// </summary>
    /// <remarks>
    /// The format is UTF-8 text, one record per line, fields separated by single spaces:
    /// <code>
    /// helios-srcmap 1
    /// file &lt;id&gt; &lt;path&gt;
    /// &lt;instr&gt; &lt;file&gt; &lt;line&gt; &lt;col&gt; [b] [&lt;scope&gt;]
    /// </code>
    /// <c>file</c> records come first, numbered from 0 in order of first use; a path is relative to the root directory
    /// with <c>/</c> separators, and runs to the end of the line. Instruction records follow in ascending instruction
    /// index. Line and column are 1-based. <c>b</c> marks an instruction of the backward pass. The scope is the
    /// submodel instance path (<c>blocks.0.attn</c>) and is left out at the top level. Instructions with no source
    /// position, such as fuse markers, have no record.
    /// </remarks>
    public static class DebugSourceMap
    {
        public const string Header = "helios-srcmap 1";

        /// <param name="g">The graph the image was emitted from.</param>
        /// <param name="origins">The node of each instruction, as <see cref="HlxEmitter.Emit(HirGraph, FusionPlan?, List{NodeId}?)"/> filled it.</param>
        /// <param name="sources">The files the node spans point into.</param>
        /// <param name="rootDirectory">Paths are written relative to this directory.</param>
        public static string Write(HirGraph g, IReadOnlyList<NodeId> origins, SourceMap sources, string rootDirectory)
        {
            var fileIds = new Dictionary<int, int>();
            var files = new StringBuilder();
            var records = new StringBuilder();
            for (int i = 0; i < origins.Count; i++)
            {
                var n = origins[i];
                if (n.IsNone) continue;
                var loc = g.Span(n);
                if (loc.File.IsNone || loc.File.Value >= sources.Count) continue;
                if (!fileIds.TryGetValue(loc.File.Value, out int fid))
                {
                    fileIds[loc.File.Value] = fid = fileIds.Count;
                    files.Append("file ").Append(fid.ToString(CultureInfo.InvariantCulture)).Append(' ')
                         .Append(DisplayPath(sources[loc.File].Path, rootDirectory)).Append('\n');
                }
                var (line, col) = sources.GetLineCol(loc);
                records.Append(i.ToString(CultureInfo.InvariantCulture)).Append(' ')
                       .Append(fid.ToString(CultureInfo.InvariantCulture)).Append(' ')
                       .Append(line.ToString(CultureInfo.InvariantCulture)).Append(' ')
                       .Append(col.ToString(CultureInfo.InvariantCulture));
                if (g.IsBackward(n)) records.Append(" b");
                var scope = g.Scope(n);
                if (scope.Length > 0) records.Append(' ').Append(scope);
                records.Append('\n');
            }
            return new StringBuilder(Header.Length + files.Length + records.Length + 1)
                .Append(Header).Append('\n').Append(files).Append(records).ToString();
        }

        private static string DisplayPath(string path, string root)
        {
            if (path.Length == 0 || root.Length == 0) return path.Replace('\\', '/');
            var rel = Path.GetRelativePath(root, path);
            return rel.Replace('\\', '/');
        }
    }
}
