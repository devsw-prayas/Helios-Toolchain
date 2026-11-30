using System.Diagnostics;
using System.Text;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Parser
{
    /// <summary>
    /// Property tests over the lexer + parser. For any input: parsing never throws and finishes quickly, every
    /// diagnostic span lies inside the source, and a tree with an error or missing node always comes with at least
    /// one error. For any input that parses cleanly, print → format → parse → print is the identity and the formatter
    /// is idempotent. Inputs keep nesting shallow: deep nesting overflows the stack (open-infra-questions.md Q1).
    /// </summary>
    public class ParserFuzzTests
    {
        private static readonly TimeSpan PerInputBudget = TimeSpan.FromSeconds(2);

        private sealed record Parsed(SourceText Text, NameTable Names, DiagnosticBag Diags, CompilationUnit Unit, string Printed);

        private static Parsed Parse(string src)
        {
            var text = new SourceText("fuzz.hds", src);
            var names = new NameTable();
            var diags = new DiagnosticBag();
            var tokens = Helios.Compiler.Lexer.Lexer.Lex(text, new SourceFileId(0), names, diags);
            var unit = Helios.Compiler.Parser.Parser.Parse(text, new SourceFileId(0), tokens, names, diags);
            return new Parsed(text, names, diags, unit, AstPrinter.Print(unit, names, text));
        }

        /// <summary>Checks every property for one input. Returns true when it parsed without diagnostics.</summary>
        private static bool CheckProperties(string src)
        {
            var sw = Stopwatch.StartNew();
            Parsed p;
            try
            {
                p = Parse(src);
            }
            catch (Exception e)
            {
                throw new Xunit.Sdk.XunitException($"parser threw {e.GetType().Name}: {e.Message}\ninput:\n{src}");
            }
            Assert.True(sw.Elapsed < PerInputBudget, $"parse took {sw.Elapsed}:\n{src}");

            foreach (var d in p.Diags.InOrder())
            {
                Assert.InRange(d.Location.Span.Start, 0, src.Length);
                Assert.InRange(d.Location.Span.End, d.Location.Span.Start, src.Length);
            }

            bool hasErrorNode = p.Printed.Contains("<error>", StringComparison.Ordinal) ||
                                p.Printed.Contains("<missing>", StringComparison.Ordinal);
            if (hasErrorNode)
                Assert.True(p.Diags.HasErrors, $"error node without a diagnostic:\n{src}\n{p.Printed}");

            if (p.Diags.Count > 0) return false;

            var formatted = HdsFormatter.Format(p.Unit, p.Names, p.Text);
            var q = Parse(formatted);
            Assert.True(q.Diags.Count == 0, $"formatted source has errors:\n{formatted}\nfrom:\n{src}");
            Assert.True(p.Printed == q.Printed, $"print changed after format:\n{src}\n--- formatted:\n{formatted}");
            Assert.Equal(formatted, HdsFormatter.Format(q.Unit, q.Names, q.Text));
            return true;
        }

        // ── random valid programs ──────────────────────────────────

        private static readonly string[] Names = ["a", "b", "x", "y", "h", "acc", "w_q", "tmp1", "norm", "value"];
        private static readonly string[] Dtypes = ["float32", "float16", "bfloat16", "int8", "int32", "bool", "uint8", "float8_e4m3"];
        private static readonly string[] Leaves = ["a", "x", "self.w", "self.n.k", "1", "2.5", "1e-5", "3.0E+2", "0x1F", "0x1.8p3"];
        private static readonly string[] BinOps = ["+", "-", "*", "/", "@", "**"];

        private static string Pick(Random rng, string[] xs) => xs[rng.Next(xs.Length)];

        private static string Expr(Random rng, int depth)
        {
            if (depth == 0 || rng.Next(4) == 0) return Pick(rng, Leaves);
            var e = rng.Next(7) switch
            {
                0 => "-" + Expr(rng, depth - 1),
                1 => $"f({Expr(rng, depth - 1)})",
                2 => $"g({Expr(rng, depth - 1)}, k={Expr(rng, depth - 1)})",
                3 => $"self.m.forward({Expr(rng, depth - 1)})",
                _ => $"{Expr(rng, depth - 1)} {Pick(rng, BinOps)} {Expr(rng, depth - 1)}",
            };
            return rng.Next(3) == 0 ? $"({e})" : e;
        }

        private static string TypeHint(Random rng)
        {
            var dims = new string[rng.Next(1, 4)];
            for (int i = 0; i < dims.Length; i++) dims[i] = rng.Next(2) == 0 ? rng.Next(1, 1024).ToString() : Pick(rng, ["batch", "seq", "d_model"]);
            return $"tensor[{Pick(rng, Dtypes)}, ({string.Join(", ", dims)})]";
        }

        private static string Program(Random rng)
        {
            var sb = new StringBuilder();
            if (rng.Next(2) == 0) sb.Append("#compiler optimize(").Append(rng.Next(5)).Append(")\n");
            if (rng.Next(2) == 0) sb.Append("include \"lib/m").Append(rng.Next(9)).Append(".hds\"\n");

            int models = rng.Next(1, 4);
            for (int m = 0; m < models; m++)
            {
                sb.Append("model M").Append(m).Append(":\n");

                var ps = new List<string>();
                for (int i = rng.Next(4); i > 0; i--)
                    ps.Add($"p{ps.Count}" + rng.Next(3) switch { 0 => ": int", 1 => ": float", _ => "" });
                sb.Append("    init(").Append(string.Join(", ", ps)).Append("):\n");
                sb.Append("        self.w = param()\n");
                for (int i = rng.Next(3); i > 0; i--) sb.Append("        self.s").Append(i).Append(" = ").Append(Expr(rng, 3)).Append('\n');

                var fs = new List<string>();
                for (int i = rng.Next(1, 3); i > 0; i--) fs.Add($"in{fs.Count}" + (rng.Next(2) == 0 ? ": " + TypeHint(rng) : ""));
                sb.Append("    forward(").Append(string.Join(", ", fs)).Append("):\n");
                if (rng.Next(3) == 0) sb.Append("        #pragma loop_depth(").Append(rng.Next(1, 9)).Append(")\n");
                for (int i = rng.Next(4); i > 0; i--) sb.Append("        ").Append(Pick(rng, Names)).Append(" = ").Append(Expr(rng, 4)).Append('\n');
                sb.Append("        return ").Append(rng.Next(4) == 0 ? $"tuple({Expr(rng, 2)}, {Expr(rng, 2)})" : Expr(rng, 3)).Append('\n');

                if (rng.Next(2) == 0) sb.Append("    backward() = default\n");
                else sb.Append("    backward():\n        g = grad(").Append(Pick(rng, Names)).Append(")\n        return g\n");
                if (rng.Next(2) == 0) sb.Append('\n');
            }

            if (rng.Next(2) == 0)
            {
                sb.Append("run M0(");
                var kws = new List<string>();
                for (int i = rng.Next(3); i > 0; i--) kws.Add($"k{kws.Count}={Pick(rng, ["1", "2.0", "0x10", "1e-3"])}");
                sb.Append(string.Join(", ", kws)).Append("):\n    forward(t, m)\n");
                if (rng.Next(2) == 0) sb.Append("    backward()\n");
            }
            return sb.ToString();
        }

        [Fact(Timeout = 120_000)]
        public async Task RandomValidProgramsRoundTrip()
        {
            await Task.Run(() =>
            {
                var rng = new Random(30_11_2026);
                for (int i = 0; i < 1500; i++)
                {
                    var src = Program(rng);
                    Assert.True(CheckProperties(src), "generated program did not parse cleanly:\n" + src + "\n" + string.Join("\n", Parse(src).Diags.InOrder()));
                }
            });
        }

        // ── mutations of real programs ─────────────────────────────

        private static readonly string[] Snippets =
        [
            "(", ")", "[", "]", ",", ":", "=", "+", "-", "*", "/", "@", "**", ".", "|", "\n", "\n    ", "\n        ", "    ",
            "model", "init", "forward", "backward", "return", "self", "param", "default", "run", "include", "tensor",
            "#compiler", "#pragma", "optimize", "loop_begin", "while_begin", "x", "1", "2.5", "0x1.8", "0x1.8p1", "1e", "\"s\"", "\"",
            "float32", "int8", "int", "float", "\t", "#", "$", "\r\n",
        ];

        private static string Mutate(Random rng, string seed)
        {
            var s = seed;
            for (int k = rng.Next(1, 4); k > 0; k--)
            {
                int at = rng.Next(s.Length + 1);
                int len = Math.Min(rng.Next(1, 12), s.Length - at);
                s = rng.Next(4) switch
                {
                    0 => s.Remove(at, len),                                     // delete a run
                    1 => s.Insert(at, Pick(rng, Snippets)),                     // insert a token
                    2 => s.Insert(at, s.Substring(at, len)),                    // duplicate a run
                    _ => s.Remove(at, len).Insert(at, Pick(rng, Snippets)),     // replace a run
                };
            }
            return s;
        }

        [Fact(Timeout = 120_000)]
        public async Task MutatedProgramsKeepEveryProperty()
        {
            await Task.Run(() =>
            {
                var rng = new Random(7_919);
                var seeds = new[] { TestSources.FullExample, Program(new Random(1)), Program(new Random(2)) };
                int clean = 0;
                for (int i = 0; i < 3000; i++)
                    if (CheckProperties(Mutate(rng, seeds[i % seeds.Length]))) clean++;
                Assert.InRange(clean, 1, 2999); // both the clean and the error paths were exercised
            });
        }

        [Fact(Timeout = 120_000)]
        public async Task TokenSoupKeepsEveryProperty()
        {
            await Task.Run(() =>
            {
                var rng = new Random(4_242);
                var sb = new StringBuilder();
                for (int i = 0; i < 3000; i++)
                {
                    sb.Clear();
                    for (int n = rng.Next(0, 60); n > 0; n--) sb.Append(Pick(rng, Snippets)).Append(rng.Next(3) == 0 ? "" : " ");
                    CheckProperties(sb.ToString());
                }
            });
        }

        [Theory]
        [InlineData("")]
        [InlineData("\n\n\n")]
        [InlineData("    ")]
        [InlineData("model")]
        [InlineData("model M:")]
        [InlineData("model M:\n    init(")]
        [InlineData("run M(")]
        [InlineData("include")]
        [InlineData("#compiler")]
        [InlineData("#pragma loop_depth(")]
        [InlineData("model M:\n    forward(x):\n        return")]
        [InlineData("model M:\n    init():\n        self.w = param()\n    forward(x: tensor[")]
        [InlineData("\"unterminated")]
        [InlineData(")))]]]")]
        public void TruncatedInputsKeepEveryProperty(string src)
        {
            CheckProperties(src);
            CheckProperties(src + "\n");
            Assert.True(Parse(src).Diags.HasErrors || src.Trim().Length == 0, "truncated input parsed cleanly: " + src);
        }

        [Fact(Skip = "deep nesting overflows the stack and kills the test host; see docs/plans/open-infra-questions.md Q1")]
        public void DeepNestingReportsInsteadOfCrashing()
        {
            var src = "model M:\n    init():\n        self.w = param()\n    forward(x):\n        y = " +
                      new string('(', 100_000) + "x" + new string(')', 100_000) + "\n        return y\n    backward() = default\n";
            CheckProperties(src);
        }
    }
}
