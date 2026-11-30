using System.Text;
using Helios.Compiler.Tests;

namespace Helios.Compiler.Benchmarks
{
    /// <summary>Benchmark inputs built from the grammar's Full Example, scaled by repeating its models under new names.</summary>
    internal static class Corpus
    {
        /// <summary>The Full Example repeated <paramref name="copies"/> times, each copy's models renamed, ending with one run.</summary>
        public static string Build(int copies)
        {
            var src = TestSources.FullExample;
            int runAt = src.IndexOf("\nrun ", StringComparison.Ordinal);
            var body = runAt < 0 ? src : src[..(runAt + 1)];
            var tail = runAt < 0 ? "" : src[(runAt + 1)..];

            var sb = new StringBuilder(src.Length * copies);
            for (int i = 0; i < copies; i++)
            {
                var copy = i == 0 ? body : body
                    .Replace("model Attention", $"model Attention{i}")
                    .Replace("model FFN", $"model FFN{i}")
                    .Replace("model TransformerBlock", $"model TransformerBlock{i}");
                if (i > 0) copy = copy.Replace("include \"layers/norm.hds\"\n", "");
                sb.Append(copy);
            }
            return sb.Append(tail).ToString();
        }
    }
}
