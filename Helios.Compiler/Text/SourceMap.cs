namespace Helios.Compiler.Text
{
    /// <summary>
    /// Owns every source file loaded into one compilation and hands out their <see cref="SourceFileId"/>s in load order.
    /// Ids are dense, so they double as indexes for per-file side tables. A path is loaded at most once; paths are
    /// compared after <see cref="Path.GetFullPath(string)"/> normalization, case-insensitively on Windows.
    /// </summary>
    public sealed class SourceMap
    {
        private static readonly StringComparer PathComparer =
            OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;

        private readonly List<SourceText> _files = [];
        private readonly Dictionary<string, SourceFileId> _byPath = new(PathComparer);

        public int Count => _files.Count;

        public SourceText this[SourceFileId id] =>
            id.IsNone || id.Value >= _files.Count
                ? throw new ArgumentOutOfRangeException(nameof(id), id, null)
                : _files[id.Value];

        /// <summary>Adds an already-read file. Adding a path twice is an internal error.</summary>
        public SourceFileId Add(SourceText text)
        {
            var key = Normalize(text.Path);
            if (_byPath.ContainsKey(key)) throw new InvalidOperationException($"'{text.Path}' is already loaded");

            var id = new SourceFileId(_files.Count);
            _files.Add(text);
            _byPath.Add(key, id);
            return id;
        }

        /// <summary>Returns the id of a loaded path, or reads the file from disk and adds it.</summary>
        public SourceFileId GetOrLoad(string path) =>
            TryGetId(path, out var id) ? id : Add(SourceText.FromFile(Path.GetFullPath(path)));

        public bool TryGetId(string path, out SourceFileId id) => _byPath.TryGetValue(Normalize(path), out id);

        public (int Line, int Column) GetLineCol(SourceLocation loc) => this[loc.File].GetLineCol(loc.Span.Start);

        public IEnumerable<(SourceFileId Id, SourceText Text)> Files
        {
            get
            {
                for (int i = 0; i < _files.Count; i++) yield return (new SourceFileId(i), _files[i]);
            }
        }

        private static string Normalize(string path) => Path.GetFullPath(path);
    }
}
