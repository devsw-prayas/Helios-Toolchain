using System.Collections.Immutable;
using System.Runtime.CompilerServices;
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
        // Precedence, loosest to tightest:
        //   1  + -          binary, left
        //   2  * / // @     binary, left
        //   3  -            unary prefix
        //   4  **           binary, right; its right side may be unary, so 2**-1 = 2**(-1) and -a**2 = -(a**2)
        //   5  f(...)  .x  [N]  postfix, left
        // '(' expr ')' groups; without it the table above cannot express (a+b)*c.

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

        /// <summary>
        /// Deepest an expression may nest, counting both parser nesting (parentheses, call arguments, tuple items) and
        /// the height of the tree built (operators, calls, member access). Past it the parser reports H-0200-0039 and
        /// skips the rest of the line, so neither the parser nor any later tree walk can overflow the stack.
        /// </summary>
        public const int MaxExpressionDepth = 1024;

        private int _exprNesting;


        /// <summary>Reports H-0200-0039 once and skips to the end of the logical line, leaving its NEWLINE.</summary>
        private ErrorExpr TooDeep(int at)
        {
            Error("H-0200-0039", new TextSpan(at, 0));
            while (Kind is not (TokenKind.KdNewLine or TokenKind.KdEoF or TokenKind.KdDedent or TokenKind.KdIndent)) Advance();
            return new ErrorExpr(new TextSpan(at, 0));
        }

        /// <summary>
        /// Returns <paramref name="e"/>, or an error once its tree is deeper than the limit. <paramref name="at"/> is the
        /// token that added the level (the operator, '.', or '(' of a call); it defaults to the node's start, which is
        /// that token for prefix forms (unary minus, the left operand of '**', tuple).
        /// </summary>
        private Expr Checked(Expr e, int at = -1) => e.Depth > MaxExpressionDepth ? TooDeep(at < 0 ? e.Span.Start : at) : e;

        /// <summary>
        /// One expression. Levels 1 and 2 (<c>+ -</c> over <c>* / @</c>, both left-associative) run in one loop, so a
        /// long chain costs no stack. <c>term</c> is the multiplicative run being built and <c>sum</c> the additive one;
        /// nodes are created in the same order, with the same spans, as plain recursion. A parenthesised operand costs
        /// three frames (ParseExpr → ParseUnary → ParsePostfix), which keeps 1024 levels well inside a 1 MB stack.
        /// </summary>
        private Expr ParseExpr()
        {
            // The stack check is a backstop for callers on small-stack threads; on a normal thread the limit trips first.
            if (_exprNesting >= MaxExpressionDepth || !RuntimeHelpers.TryEnsureSufficientExecutionStack())
                return TooDeep(Current.Start);
            _exprNesting++;

            int sumStart = Current.Start;
            Expr? sum = null;
            var sumOp = BinaryOp.Add;
            int sumOpAt = -1; // the + or - that will join sum and term

            int termStart = sumStart;
            var term = ParseUnary();
            while (true)
            {
                BinaryOp op;
                if (At(TokenKind.KdStar)) op = BinaryOp.Mul;
                else if (At(TokenKind.KdSlash)) op = BinaryOp.Div;
                else if (At(TokenKind.KdSlashSlash)) op = BinaryOp.FloorDiv;
                else if (At(TokenKind.KdMatmul)) op = BinaryOp.MatMul;
                else if (At(TokenKind.KdPlus) || At(TokenKind.KdMinus))
                {
                    var next = At(TokenKind.KdPlus) ? BinaryOp.Add : BinaryOp.Sub;
                    int opPos = _pos;
                    int opAt = Current.Start;
                    sum = sum is null ? term : Checked(new BinaryExpr(sumOp, sum, term, SpanFrom(sumStart)), sumOpAt);
                    if (_pos != opPos) // too deep: the rest of the line was skipped and sum is the error
                    {
                        _exprNesting--;
                        return sum;
                    }
                    sumOp = next;
                    sumOpAt = opAt;
                    Advance();
                    termStart = Current.Start;
                    term = ParseUnary();
                    continue;
                }
                else break;

                int mulAt = Advance().Start;
                var right = ParseUnary();
                term = Checked(new BinaryExpr(op, term, right, SpanFrom(termStart)), mulAt);
            }

            _exprNesting--;
            return sum is null ? term : Checked(new BinaryExpr(sumOp, sum, term, SpanFrom(sumStart)), sumOpAt);
        }

        /// <summary>
        /// Levels 3 and 4: <c>unary := '-' unary | power</c>, <c>power := postfix ('**' unary)?</c>. Read iteratively
        /// as segments <c>'-'* postfix</c> joined by <c>**</c>, then folded right to left, so <c>-a**2</c> is
        /// <c>-(a**2)</c> and <c>2**-1</c> is <c>2**(-1)</c>, with no recursion per minus sign or per <c>**</c>.
        /// </summary>
        private Expr ParseUnary()
        {
            if (!At(TokenKind.KdMinus))
            {
                int start = Current.Start;
                var first = ParsePostfix();
                if (!At(TokenKind.KdStarStar)) return first; // the common case: no allocation
                return ParsePowerChain(start, first);
            }
            return ParsePowerChain(-1, null);
        }

        private Expr ParsePowerChain(int firstStart, Expr? first)
        {
            // segment i: minus signs at Minus[MinusFrom[i] .. MinusFrom[i + 1]), operand Operand[i] starting at OperandStart[i]
            var minus = new List<int>();
            var minusFrom = new List<int>();
            var operands = new List<Expr>();
            var operandStart = new List<int>();

            if (first is not null)
            {
                minusFrom.Add(0);
                operands.Add(first);
                operandStart.Add(firstStart);
                if (!Accept(TokenKind.KdStarStar)) throw new InvalidOperationException("power chain without '**'");
            }

            while (true)
            {
                minusFrom.Add(minus.Count);
                while (At(TokenKind.KdMinus)) minus.Add(Advance().Start);
                operandStart.Add(Current.Start);
                operands.Add(ParsePostfix());
                if (!Accept(TokenKind.KdStarStar)) break;
            }
            minusFrom.Add(minus.Count);

            // Every node of the chain ends at the last token read, as in the recursive grammar.
            int n = operands.Count - 1;
            Expr r = operands[n];
            for (int i = n; ; i--)
            {
                for (int m = minusFrom[i + 1] - 1; m >= minusFrom[i]; m--)
                    r = Checked(new UnaryExpr(UnaryOp.Neg, r, SpanFrom(minus[m])));
                if (i == 0) return r;
                r = Checked(new BinaryExpr(BinaryOp.Pow, operands[i - 1], r, SpanFrom(operandStart[i - 1])));
            }
        }

        private Expr ParsePostfix()
        {
            int start = Current.Start;
            Expr e;
            if (At(TokenKind.KdLParen))
            {
                // '(' expr ')' grouping, inline rather than in ParsePrimary to save a frame per nesting level
                Advance();
                e = ParseExpr();
                Expect(TokenKind.KdRParen, "')'");
            }
            else e = ParsePrimary();

            while (true)
            {
                if (At(TokenKind.KdDot))
                {
                    int dotAt = Advance().Start;
                    if (!AtWord)
                    {
                        ErrorAtCurrent("H-0200-0006", $"expected member name after '.', got {Describe(Current)}");
                        return Checked(new MemberExpr(e, new Identifier(NameId.None, new TextSpan(Current.Start, 0)), SpanFrom(start)), dotAt);
                    }
                    e = Checked(new MemberExpr(e, TakeIdentifier(), SpanFrom(start)), dotAt);
                }
                else if (At(TokenKind.KdLParen))
                {
                    // Same as ParseArgs, read here so a nested call costs no extra frame per level.
                    int callAt = Advance().Start;
                    var args = ImmutableArray.CreateBuilder<Arg>();
                    if (!Accept(TokenKind.KdRParen))
                    {
                        bool sawKeyword = false;
                        do
                        {
                            int argStart = Current.Start;
                            var name = ArgName();
                            args.Add(MakeArg(name, ParseExpr(), argStart, ref sawKeyword));
                        } while (Accept(TokenKind.KdComma));
                        Expect(TokenKind.KdRParen, "')' or ','");
                    }
                    e = Checked(new CallExpr(e, args.ToImmutable(), SpanFrom(start)), callAt);
                }
                else if (At(TokenKind.KdLBracket)) e = ParseIndex(e, start);
                else return e;
            }
        }

        /// <summary>
        /// <c>'[' INT ']'</c> after <paramref name="target"/>. Kept out of <see cref="ParsePostfix"/> so the frame that
        /// every nesting level pays for stays small. A bad index skips to its <c>]</c> on the same line.
        /// </summary>
        [MethodImpl(MethodImplOptions.NoInlining)]
        private Expr ParseIndex(Expr target, int start)
        {
            int indexAt = Advance().Start;
            if (!At(TokenKind.KdIntegerLiteral))
            {
                ErrorAtCurrent("H-0200-0044", $"expected a non-negative integer literal index, got {Describe(Current)}");
                int depth = 0;
                while (!At(TokenKind.KdNewLine) && !At(TokenKind.KdEoF) && !At(TokenKind.KdDedent))
                {
                    if (At(TokenKind.KdLBracket) || At(TokenKind.KdLParen)) depth++;
                    else if (At(TokenKind.KdRBracket) || At(TokenKind.KdRParen))
                    {
                        if (depth == 0) { Accept(TokenKind.KdRBracket); break; }
                        depth--;
                    }
                    Advance();
                }
                return new ErrorExpr(SpanFrom(start));
            }
            var index = new IntLit(Advance().Span);
            Expect(TokenKind.KdRBracket, "']'");
            return Checked(new IndexExpr(target, index, SpanFrom(start)), indexAt);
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
                default: // '(' is handled by ParsePostfix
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
            return Checked(new TupleExpr(items.ToImmutable(), span));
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
                var name = ArgName();
                args.Add(MakeArg(name, ParseExpr(), start, ref sawKeyword));
            } while (Accept(TokenKind.KdComma));

            Expect(TokenKind.KdRParen, "')' or ','");
            return args.ToImmutable();
        }

        /// <summary>
        /// Consumes <c>NAME '='</c> and returns the name when the argument is a keyword argument. Any word may name a
        /// keyword argument, keywords included (<c>param(init=zeros)</c>): before '=' it cannot start an expression.
        /// </summary>
        private Identifier? ArgName()
        {
            if (!AtWord || PeekKind(1) != TokenKind.KdEquals) return null;
            var name = TakeIdentifier();
            Advance(); // '='
            return name;
        }

        /// <summary>Builds one argument; a positional argument after a keyword one is H-0200-0031.</summary>
        private Arg MakeArg(Identifier? name, Expr value, int start, ref bool sawKeyword)
        {
            var span = SpanFrom(start);
            if (name is not null) sawKeyword = true;
            else if (sawKeyword) Error("H-0200-0031", span);
            return new Arg(name, value, span);
        }
    }
}
