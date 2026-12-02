using System.Collections.Immutable;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Tests.Syntax
{
    public class AstPrinterTests
    {
        private readonly NameTable _names = new();
        private readonly SourceText _src = new("t.hds", "512 1.5");
        private static readonly TextSpan S = default;

        private Identifier Id(string name) => new(_names.Intern(name), S);
        private NameExpr N(string name) => new(Id(name));

        [Fact]
        public void Expressions()
        {
            var call = new CallExpr(
                new MemberExpr(new MemberExpr(new SelfExpr(S), Id("norm"), S), Id("forward"), S),
                [new Arg(null, N("x"), S), new Arg(Id("eps"), new FloatLit(new TextSpan(4, 3)), S)],
                S);
            var e = new BinaryExpr(BinaryOp.Add,
                new UnaryExpr(UnaryOp.Neg, new BinaryExpr(BinaryOp.Pow, N("a"), new IntLit(new TextSpan(0, 3)), S), S),
                call, S);

            Assert.Equal("(+ (neg (** a 512)) (call (. (. self norm) forward) x (kw eps 1.5)))",
                         AstPrinter.PrintExpr(e, _names, _src));
        }

        [Fact]
        public void TupleAndError()
        {
            var t = new TupleExpr([N("q"), new ErrorExpr(S)], S);
            Assert.Equal("(tuple q <error>)", AstPrinter.PrintExpr(t, _names, _src));
        }

        [Fact]
        public void EveryBinaryOperator()
        {
            foreach (var (op, text) in new[] { (BinaryOp.Add, "+"), (BinaryOp.Sub, "-"), (BinaryOp.Mul, "*"),
                                               (BinaryOp.Div, "/"), (BinaryOp.MatMul, "@"), (BinaryOp.Pow, "**"),
                                               (BinaryOp.FloorDiv, "//") })
                Assert.Equal($"({text} a b)", AstPrinter.PrintExpr(new BinaryExpr(op, N("a"), N("b"), S), _names, _src));
        }

        [Fact]
        public void ModelWithEveryBlockShape()
        {
            var init = new InitBlock(
                [new ScalarParam(Id("heads"), ScalarTypeName.Int, S), new ScalarParam(Id("eps"), ScalarTypeName.None, S)],
                [new InitStmt(Id("w"), null, new CallExpr(N("param"), [], S), S)],
                S);
            var fwd = new ForwardBlock(
                [new TensorParam(Id("x"), new TypeHint(TokenKind.KdFloat32, [new NameDim(Id("batch")), new IntDim(new TextSpan(0, 3))], S), S),
                 new TensorParam(Id("y"), null, S)],
                [new AssignStmt(Id("q"), N("x"), S), new ReturnStmt(N("q"), S)],
                S);
            var model = new ModelDecl(Id("M"), init, fwd, new BackwardBlock(BackwardMode.Default, null, [], S), S);
            var empty = new ModelDecl(Id("E"), null, null, new BackwardBlock(BackwardMode.Custom, null, [], S), S);
            var unit = new CompilationUnit(new SourceFileId(0), [], [], [model, empty], null, S);

            Assert.Equal(
                "(unit\n" +
                "  (model M\n" +
                "    (init (params heads:int eps)\n" +
                "      (set self.w (call param)))\n" +
                "    (forward (params (x (tensor float32 batch 512)) y)\n" +
                "      (assign q x)\n" +
                "      (return q))\n" +
                "    (backward default))\n" +
                "  (model E\n" +
                "    (init <missing>)\n" +
                "    (forward <missing>)\n" +
                "    (backward)))\n",
                AstPrinter.Print(unit, _names, _src));
        }

        [Fact]
        public void IncludeDirectiveAndRun()
        {
            var src = new SourceText("t.hds", "\"a/b.hds\" #pragma end 7");
            var run = new RunDecl(Id("M"), [new Arg(Id("d"), new IntLit(new TextSpan(22, 1)), S)], [], [N("tokens")], new RunBackward(true, S), S);
            var unit = new CompilationUnit(new SourceFileId(0),
                [new DirectiveStmt(TokenKind.KdPragma, new DirectiveWord(TokenKind.KdEnd, new TextSpan(18, 3)), false, [], 1, 2, new TextSpan(10, 11))],
                [new IncludeDecl(new TextSpan(1, 7), S)],
                [], run, S);

            Assert.Equal(
                "(unit\n" +
                "  (directive \"#pragma end\")\n" +
                "  (include \"a/b.hds\")\n" +
                "  (run M (kw d 7)\n" +
                "    (forward tokens)\n" +
                "    (backward default)))\n",
                AstPrinter.Print(unit, _names, src));
        }

        [Fact]
        public void EmptyUnit() =>
            Assert.Equal("(unit)\n", AstPrinter.Print(new CompilationUnit(new SourceFileId(0), [], [], [], null, S), _names, _src));

        [Fact]
        public void DtypeText()
        {
            Assert.Equal("bfloat16", AstPrinter.DtypeText(TokenKind.KdBFloat16));
            Assert.Equal("float8_e4m3", AstPrinter.DtypeText(TokenKind.KdFloat8E4M3));
        }
    }
}
