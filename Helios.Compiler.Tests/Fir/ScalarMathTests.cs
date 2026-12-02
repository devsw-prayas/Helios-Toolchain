using Helios.Compiler.Fir;
using Helios.Compiler.Syntax.Ast;

namespace Helios.Compiler.Tests.Fir
{
    public class ScalarMathTests
    {
        private static ScalarValue I(long v) => ScalarValue.OfInt(v);
        private static ScalarValue F(double v) => ScalarValue.OfFloat(v);

        private static ScalarValue Ok(BinaryOp op, ScalarValue a, ScalarValue b)
        {
            Assert.Equal(FoldError.None, ScalarMath.Binary(op, a, b, out var r));
            return r;
        }

        [Theory]
        [InlineData(7, 2, 3)]
        [InlineData(-7, 2, -4)]
        [InlineData(7, -2, -4)]
        [InlineData(-7, -2, 3)]
        [InlineData(6, 3, 2)]
        public void FloorDivisionRoundsDown(long a, long b, long expected) => Assert.Equal(I(expected), Ok(BinaryOp.FloorDiv, I(a), I(b)));

        [Fact]
        public void IntDivisionMustBeExact()
        {
            Assert.Equal(I(4), Ok(BinaryOp.Div, I(512), I(128)));
            Assert.Equal(FoldError.InexactDivision, ScalarMath.Binary(BinaryOp.Div, I(512), I(3), out _));
            Assert.Equal(F(2.5), Ok(BinaryOp.Div, F(5), I(2)));
        }

        [Fact]
        public void Powers()
        {
            Assert.Equal(I(1024), Ok(BinaryOp.Pow, I(2), I(10)));
            Assert.Equal(I(-1), Ok(BinaryOp.Pow, I(-1), I(long.MaxValue)));
            Assert.Equal(I(0), Ok(BinaryOp.Pow, I(0), I(5)));
            Assert.Equal(I(1), Ok(BinaryOp.Pow, I(0), I(0)));
            Assert.Equal(F(0.5), Ok(BinaryOp.Pow, I(2), I(-1)));
            Assert.Equal(FoldError.Overflow, ScalarMath.Binary(BinaryOp.Pow, I(2), I(64), out _));
            Assert.Equal(FoldError.DivideByZero, ScalarMath.Binary(BinaryOp.Pow, I(0), I(-1), out _));
            Assert.Equal(FoldError.Domain, ScalarMath.Binary(BinaryOp.Pow, F(-8), F(1.0 / 3), out _));
        }

        [Fact]
        public void OverflowIsAnError()
        {
            Assert.Equal(FoldError.Overflow, ScalarMath.Binary(BinaryOp.Mul, I(long.MaxValue), I(2), out _));
            Assert.Equal(FoldError.Overflow, ScalarMath.Binary(BinaryOp.Mul, F(1e308), F(10), out _));
            Assert.Equal(FoldError.Overflow, ScalarMath.Negate(I(long.MinValue), out _));
        }

        [Fact]
        public void Functions()
        {
            Assert.Equal(FoldError.None, ScalarMath.Call(ScalarFunc.Floor, F(-2.5), out var floor));
            Assert.Equal(I(-3), floor);
            Assert.Equal(FoldError.None, ScalarMath.Call(ScalarFunc.Ceil, F(2.1), out var ceil));
            Assert.Equal(I(3), ceil);
            Assert.Equal(FoldError.None, ScalarMath.Call(ScalarFunc.Abs, I(-4), out var abs));
            Assert.Equal(I(4), abs);
            Assert.Equal(FoldError.None, ScalarMath.Call(ScalarFunc.Sqrt, I(64), out var sqrt));
            Assert.Equal(F(8), sqrt);
            Assert.Equal(FoldError.Overflow, ScalarMath.Call(ScalarFunc.Exp, F(1000), out _));
            Assert.Equal(FoldError.Overflow, ScalarMath.Call(ScalarFunc.Floor, F(1e300), out _));
        }

        [Theory]
        [InlineData("0", 0)]
        [InlineData("9223372036854775807", long.MaxValue)]
        [InlineData("0x1F", 31)]
        [InlineData("0X7fffffffffffffff", long.MaxValue)]
        public void IntLiterals(string text, long expected)
        {
            Assert.True(Literals.TryInt(text, out var v));
            Assert.Equal(expected, v);
        }

        [Theory]
        [InlineData("9223372036854775808")]
        [InlineData("0x8000000000000000")]
        public void IntLiteralOverflow(string text) => Assert.False(Literals.TryInt(text, out _));

        [Theory]
        [InlineData("1.5", 1.5)]
        [InlineData(".25", 0.25)]
        [InlineData("1e-5", 1e-5)]
        [InlineData("3.0E+2", 300.0)]
        [InlineData("0x1.8p3", 12.0)]
        [InlineData("0x.8p0", 0.5)]
        [InlineData("0x1p-2", 0.25)]
        public void FloatLiterals(string text, double expected)
        {
            Assert.True(Literals.TryFloat(text, out var v));
            Assert.Equal(expected, v);
        }

        [Fact]
        public void FloatLiteralOverflow() => Assert.False(Literals.TryFloat("1e400", out _));

        [Fact]
        public void FloatsAlwaysPrintAsFloats()
        {
            Assert.Equal("1.0", F(1).ToString());
            Assert.Equal("1E-05", F(1e-5).ToString());
            Assert.Equal("2", I(2).ToString());
        }
    }
}
