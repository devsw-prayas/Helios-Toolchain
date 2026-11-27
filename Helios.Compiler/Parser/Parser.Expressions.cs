using System.Collections.Immutable;
using Helios.Compiler.Diagnostics;
using Helios.Compiler.Lexer;
using Helios.Compiler.Registry;
using Helios.Compiler.Syntax;
using Helios.Compiler.Syntax.Ast;
using Helios.Compiler.Text;

namespace Helios.Compiler.Parser
{
    public sealed partial class Parser
    {
        // ── Expressions ───────────────────────────────────────────────
        //
        // Precedence, loosest to tightest (plan §1, settled):
        //   1  + -          binary, left
        //   2  * / @        binary, left
        //   3  -            unary prefix
        //   4  **           binary, right; its right side may be unary, so 2**-1 = 2**(-1) and -a**2 = -(a**2)
        //   5  f(...)  .x   postfix, left
        // '(' expr ')' groups. It is not in hds_grammar.md, but without it the table above cannot express (a+b)*c.

        /// <summary>
        /// Parses one expression from a whole token buffer, which must hold nothing else. For tests and tools.
        /// </summary>
        public static Expr ParseExpression(SourceText text, SourceFileId file, TokenBuffer tokens, NameTable names, DiagnosticBag diags)
        {
            var p = new Parser(text, file, tokens, names, diags);
            var e = p.ParseExpr();
            p.EndOfLine();
            if (!p.At(TokenKind.KdEoF)) p.ErrorAtCurrent("H-0200-0016", $"unexpected {p.Describe(p.Current)} after expression");
            return e;
        }

        private Expr ParseExpr() => ParseAdditive();

        private Expr ParseAdditive()
        {
            int start = Current.Start;
            var left = ParseMultiplicative();
            while (true)
            {
                BinaryOp op;
                if (At(TokenKind.KdPlus)) op = BinaryOp.Add;
                else if (At(TokenKind.KdMinus)) op = BinaryOp.Sub;
                else return left;
                Advance();
                var right = ParseMultiplicative();
                left = new BinaryExpr(op, left, right, SpanFrom(start));
            }
        }

        private Expr ParseMultiplicative()
        {
            int start = Current.Start;
            var left = ParseUnary();
            while (true)
            {
                BinaryOp op;
                if (At(TokenKind.KdStar)) op = BinaryOp.Mul;
                else if (At(TokenKind.KdSlash)) op = BinaryOp.Div;
                else if (At(TokenKind.KdMatmul)) op = BinaryOp.MatMul;
                else return left;
                Advance();
                var right = ParseUnary();
                left = new BinaryExpr(op, left, right, SpanFrom(start));
            }
        }

        private Expr ParseUnary()
        {
            if (!At(TokenKind.KdMinus)) return ParsePower();
            int start = Advance().Start;
            var operand = ParseUnary();
            return new UnaryExpr(UnaryOp.Neg, operand, SpanFrom(start));
        }

        private Expr ParsePower()
        {
            int start = Current.Start;
            var left = ParsePostfix();
            if (!Accept(TokenKind.KdStarStar)) return left;
            var right = ParseUnary(); // right-associative through ParseUnary → ParsePower
            return new BinaryExpr(BinaryOp.Pow, left, right, SpanFrom(start));
        }

        private Expr ParsePostfix()
        {
            int start = Current.Start;
            var e = ParsePrimary();
            while (true)
            {
                if (At(TokenKind.KdDot))
                {
                    Advance();
                    if (!AtWord)
                    {
                        ErrorAtCurrent("H-0200-0006", $"expected member name after '.', got {Describe(Current)}");
                        return new MemberExpr(e, new Identifier(NameId.None, new TextSpan(Current.Start, 0)), SpanFrom(start));
                    }
                    e = new MemberExpr(e, TakeIdentifier(), SpanFrom(start));
                }
                else if (At(TokenKind.KdLParen))
                {
                    var args = ParseArgs();
                    e = new CallExpr(e, args, SpanFrom(start));
                }
                else return e;
            }
        }

        private Expr ParsePrimary()
        {
            ref readonly var t = ref Current;
            switch (t.Kind)
            {
                case TokenKind.KdIntegerLiteral:
                    return new IntLit(Advance().Span);
                case TokenKind.KdFloatingLiteral:
                    return new FloatLit(Advance().Span);
                case TokenKind.KdSelf:
                    return new SelfExpr(Advance().Span);
                case TokenKind.KdTuple:
                    return ParseTuple();
                case TokenKind.KdLParen:
                {
                    Advance();
                    var inner = ParseExpr();
                    Expect(TokenKind.KdRParen, "')'");
                    return inner;
                }
                default:
                    if (AtName) return new NameExpr(TakeIdentifier());
                    ErrorAtCurrent("H-0200-0010", $"expected expression, got {Describe(t)}");
                    return new ErrorExpr(new TextSpan(t.Start, 0));
            }
        }

        /// <summary><c>tuple '(' expr (',' expr)+ ')'</c>.</summary>
        private Expr ParseTuple()
        {
            int start = Advance().Start;
            var items = ImmutableArray.CreateBuilder<Expr>();
            if (Expect(TokenKind.KdLParen, "'(' after tuple", "H-0200-0012"))
            {
                if (!At(TokenKind.KdRParen))
                {
                    do items.Add(ParseExpr());
                    while (Accept(TokenKind.KdComma));
                }
                Expect(TokenKind.KdRParen, "')'");
            }
            var span = SpanFrom(start);
            if (items.Count < 2) Error("H-0200-0012", span, "tuple needs at least two elements");
            return new TupleExpr(items.ToImmutable(), span);
        }

        /// <summary><c>'(' (arg (',' arg)*)? ')'</c>; arg is <c>expr</c> or <c>NAME '=' expr</c>, keywords last.</summary>
        private ImmutableArray<Arg> ParseArgs()
        {
            Advance(); // '('
            var args = ImmutableArray.CreateBuilder<Arg>();
            if (Accept(TokenKind.KdRParen)) return args.ToImmutable();

            bool sawKeyword = false;
            do
            {
                int start = Current.Start;
                if (AtName && PeekKind(1) == TokenKind.KdEquals)
                {
                    var name = TakeIdentifier();
                    Advance(); // '='
                    var value = ParseExpr();
                    args.Add(new Arg(name, value, SpanFrom(start)));
                    sawKeyword = true;
                }
                else
                {
                    var value = ParseExpr();
                    var span = SpanFrom(start);
                    if (sawKeyword) Error("H-0200-0031", span);
                    args.Add(new Arg(null, value, span));
                }
            } while (Accept(TokenKind.KdComma));

            Expect(TokenKind.KdRParen, "')' or ','");
            return args.ToImmutable();
        }
    }
}
