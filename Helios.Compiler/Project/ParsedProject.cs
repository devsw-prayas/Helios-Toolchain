using System.Collections.Frozen;
using System.Collections.Immutable;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Project
{
    /// <summary>One source file of a project: its text, tokens, syntax tree and the files it includes.</summary>
    public sealed class ParsedFile(
        SourceFileId id, string displayPath, SourceText text, TokenBuffer tokens, CompilationUnit unit,
        ImmutableArray<SourceFileId> includes)
    {
        public SourceFileId Id { get; } = id;

        /// <summary>The path relative to the project root, with '/' separators, as shown in messages.</summary>
        public string DisplayPath { get; } = displayPath;

        public SourceText Text { get; } = text;
        public TokenBuffer Tokens { get; } = tokens;
        public CompilationUnit Unit { get; } = unit;

        /// <summary>Files this one includes that were found and loaded, in include order, without duplicates.</summary>
        public ImmutableArray<SourceFileId> Includes { get; } = includes;
    }

    /// <summary>A model and the file that defines it.</summary>
    public readonly record struct ModelEntry(ModelDecl Decl, SourceFileId File);

    /// <summary>The project's one <c>run</c> statement and the file it is in.</summary>
    public readonly record struct RunEntry(RunDecl Decl, SourceFileId File);

    /// <summary>
    /// Every file of a project lexed and parsed, plus the include graph's compile order (S3). The whole project
    /// compiles as one unit: every listed file is loaded even if nothing includes it.
    /// </summary>
    public sealed class ParsedProject(
        HdxProjectFile? project, string rootDirectory, SourceMap sources, NameTable names, DiagnosticBag diagnostics,
        ImmutableArray<ParsedFile> files, ImmutableArray<SourceFileId> compileOrder,
        FrozenDictionary<NameId, ModelEntry> models, RunEntry? entryRun)
    {
        /// <summary>The project file, or null when it could not be loaded or the files were given directly.</summary>
        public HdxProjectFile? Project { get; } = project;

        public string RootDirectory { get; } = rootDirectory;
        public SourceMap Sources { get; } = sources;
        public NameTable Names { get; } = names;
        public DiagnosticBag Diagnostics { get; } = diagnostics;

        /// <summary>Indexed by <see cref="SourceFileId.Value"/>, in load order.</summary>
        public ImmutableArray<ParsedFile> Files { get; } = files;

        /// <summary>Every file once, included files before the files that include them; ties broken by load order.</summary>
        public ImmutableArray<SourceFileId> CompileOrder { get; } = compileOrder;

        /// <summary>
        /// Every model in the project by name. Models are global to the project; on a duplicate name the first
        /// definition in load order is kept and the others are reported.
        /// </summary>
        public FrozenDictionary<NameId, ModelEntry> Models { get; } = models;

        /// <summary>The project's single <c>run</c> statement, or null when there are none (reported).</summary>
        public RunEntry? EntryRun { get; } = entryRun;

        public ParsedFile this[SourceFileId id] => Files[id.Value];
    }
}
