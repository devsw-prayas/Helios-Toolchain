using Helios.Compiler.Syntax;

namespace Helios.Compiler.Tests.Syntax
{
    public class NameTableTests
    {
        [Fact]
        public void SameNameSameId()
        {
            var t = new NameTable();
            var a = t.Intern("w_q");
            var b = t.Intern("self.w_q w_q".AsSpan(9, 3)); // a slice of a larger buffer

            Assert.Equal(a, b);
            Assert.Equal(1, t.Count);
            Assert.Equal("w_q", t[a]);
        }

        [Fact]
        public void IdsAreDenseInFirstInternOrder()
        {
            var t = new NameTable();

            Assert.Equal(1u, t.Intern("model").Value);
            Assert.Equal(2u, t.Intern("init").Value);
            Assert.Equal(1u, t.Intern("model").Value);
            Assert.Equal(3u, t.Intern("forward").Value);
        }

        [Fact]
        public void CaseSensitiveOrdinal()
        {
            var t = new NameTable();
            Assert.NotEqual(t.Intern("LayerNorm"), t.Intern("layernorm"));
        }

        [Fact]
        public void EmptyNameIsInternable()
        {
            var t = new NameTable();
            var e = t.Intern("");

            Assert.False(e.IsNone);
            Assert.Equal("", t[e]);
            Assert.Equal(e, t.Intern(ReadOnlySpan<char>.Empty));
        }

        [Fact]
        public void TryGetDoesNotIntern()
        {
            var t = new NameTable();
            var x = t.Intern("x");

            Assert.True(t.TryGet("x", out var found));
            Assert.Equal(x, found);
            Assert.False(t.TryGet("y", out var missing));
            Assert.True(missing.IsNone);
            Assert.Equal(1, t.Count);
        }

        [Fact]
        public void SurvivesManyGrowths()
        {
            var t = new NameTable(capacity: 1);
            var ids = new NameId[5000];
            for (int i = 0; i < ids.Length; i++) ids[i] = t.Intern($"n{i}");

            Assert.Equal(ids.Length, t.Count);
            for (int i = 0; i < ids.Length; i++)
            {
                Assert.Equal(ids[i], t.Intern($"n{i}"));
                Assert.Equal($"n{i}", t[ids[i]]);
            }
        }

        [Fact]
        public void InterningAnExistingNameDoesNotAllocate()
        {
            var t = new NameTable();
            var src = "matmul(x, self.w_q) + transpose(k)";
            for (int i = 0; i < 100; i++) t.Intern($"name{i}");
            t.Intern(src.AsSpan(0, 6));
            t.Intern(src.AsSpan(15, 3));

            var before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 1000; i++)
            {
                t.Intern(src.AsSpan(0, 6));
                t.Intern(src.AsSpan(15, 3));
                t.TryGet(src.AsSpan(0, 6), out _);
            }
            var after = GC.GetAllocatedBytesForCurrentThread();

            Assert.Equal(0, after - before);
        }

        [Fact]
        public void BadIdThrows()
        {
            var t = new NameTable();
            t.Intern("a");

            Assert.Throws<ArgumentOutOfRangeException>(() => t[NameId.None]);
            Assert.Throws<ArgumentOutOfRangeException>(() => t[new NameId(2)]);
        }
    }
}
