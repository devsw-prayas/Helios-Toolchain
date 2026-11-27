using Helios.Compiler.Registry;

namespace Helios.Compiler.Lexer
{
    /// <summary>
    /// Span-keyed keyword lookup for the lexer, built once from <see cref="KeywordRegistry"/>. Buckets are keyed by
    /// (length, first char), so a lookup compares against one or two candidates and never allocates.
    /// <c>compiler</c> and <c>pragma</c> are left out: they are keywords only directly after <c>#</c>.
    /// </summary>
    internal static class KeywordTable
    {
        private const int MaxLength = 31;

        private static readonly (string Word, TokenKind Kind)[]?[] Buckets = Build();

        private static int Key(int length, char first) => (length << 7) | first;

        private static (string, TokenKind)[]?[] Build()
        {
            var lists = new List<(string, TokenKind)>?[(MaxLength + 1) << 7];
            foreach (var (word, kind) in KeywordRegistry.TokenRegistry)
            {
                if (kind is TokenKind.KdCompiler or TokenKind.KdPragma) continue;
                if (word.Length > MaxLength || word[0] >= 128)
                    throw new InvalidOperationException($"keyword '{word}' does not fit the lexer table");
                (lists[Key(word.Length, word[0])] ??= []).Add((word, kind));
            }

            var buckets = new (string, TokenKind)[]?[lists.Length];
            for (int i = 0; i < lists.Length; i++) buckets[i] = lists[i]?.ToArray();
            return buckets;
        }

        /// <summary>The keyword kind of <paramref name="word"/>, or <see cref="TokenKind.KdName"/> if it is not a keyword.</summary>
        public static TokenKind Lookup(ReadOnlySpan<char> word)
        {
            if (word.Length == 0 || word.Length > MaxLength || word[0] >= 128) return TokenKind.KdName;
            var bucket = Buckets[Key(word.Length, word[0])];
            if (bucket is null) return TokenKind.KdName;
            foreach (var (w, kind) in bucket)
                if (word.SequenceEqual(w)) return kind;
            return TokenKind.KdName;
        }
    }
}
