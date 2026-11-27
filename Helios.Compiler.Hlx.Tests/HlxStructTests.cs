using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Helios.Compiler.Hlx.Tests
{
    public class HlxStructTests
    {
        [Fact]
        public void StructSizesMatchTheBinaryContract()
        {
            Assert.Equal(32, Unsafe.SizeOf<HlxHeader>());
            Assert.Equal(24, Unsafe.SizeOf<SectionEntry>());
            Assert.Equal(24, Unsafe.SizeOf<TensorEntry>());
            Assert.Equal(16, Unsafe.SizeOf<Inst>());

            Assert.Equal(32, Marshal.SizeOf<HlxHeader>());
            Assert.Equal(24, Marshal.SizeOf<SectionEntry>());
            Assert.Equal(24, Marshal.SizeOf<TensorEntry>());
            Assert.Equal(16, Marshal.SizeOf<Inst>());
        }

        [Fact]
        public void LayoutConstantsAgreeWithStructs()
        {
            Assert.Equal(HlxLayout.HeaderSize, Unsafe.SizeOf<HlxHeader>());
            Assert.Equal(HlxLayout.SectionEntrySize, Unsafe.SizeOf<SectionEntry>());
            Assert.Equal(HlxLayout.TensorEntrySize, Unsafe.SizeOf<TensorEntry>());
            Assert.Equal(HlxLayout.InstSize, Unsafe.SizeOf<Inst>());
        }

        [Theory]
        [InlineData(0, 0)]
        [InlineData(1, 8)]
        [InlineData(8, 8)]
        [InlineData(9, 16)]
        public void AlignRoundsUpTo8(int n, int expected) => Assert.Equal(expected, HlxLayout.Align(n));
    }
}
