using BenchmarkDotNet.Attributes;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Benchmarks
{
    /// <summary>
    /// Lexer and parser throughput over the transformer example scaled by <see cref="Copies"/> (1 copy ≈ 2.5 KB, 100 copies
    /// ≈ 250 KB). Lex and LexAndParse start from source text; Parse starts from a pre-lexed token buffer, so it times
    /// the parser alone.
    /// </summary>
    [MemoryDiagnoser]
    public class FrontendBenchmarks
    {
        private static readonly SourceFileId File = new(0);

        private SourceText _text = null!;
        private TokenBuffer _tokens = null!;
        private NameTable _names = null!;

        [Params(1, 100)]
        public int Copies { get; set; }

        [GlobalSetup]
        public void Setup()
        {
            _text = new SourceText("bench.hds", Corpus.Build(Copies));
            _names = new NameTable();
            var diags = new DiagnosticBag();
            _tokens = Lexer.Lexer.Lex(_text, File, _names, diags);
            Helios.Compiler.Parser.Parser.Parse(_text, File, _tokens, _names, diags);
            if (diags.Count > 0) throw new InvalidOperationException("benchmark corpus has diagnostics: " + string.Join("; ", diags.InOrder()));
        }

        [Benchmark]
        public int Lex() => Lexer.Lexer.Lex(_text, File, new NameTable(), new DiagnosticBag()).Count;

        [Benchmark]
        public CompilationUnit Parse() => Helios.Compiler.Parser.Parser.Parse(_text, File, _tokens, _names, new DiagnosticBag());

        [Benchmark]
        public CompilationUnit LexAndParse()
        {
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Lexer.Lexer.Lex(_text, File, names, diags);
            return Helios.Compiler.Parser.Parser.Parse(_text, File, tokens, names, diags);
        }
    }
}
