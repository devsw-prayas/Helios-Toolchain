using Helios.Compiler.Registry;

namespace Helios.Compiler.Lexer
{
    /// <summary>
    /// The token stream of one file, stored in a single growable array so the parser can look ahead by index
    /// without allocating per token. Append-only while lexing; read-only afterwards.
    /// </summary>
    public sealed class TokenBuffer
    {
        private Token[] _items;
        private int _count;

        public TokenBuffer(int capacity = 256) => _items = new Token[Math.Max(capacity, 4)];

        public int Count => _count;

        public ref readonly Token this[int index]
        {
            get
            {
                if ((uint)index >= (uint)_count) throw new ArgumentOutOfRangeException(nameof(index));
                return ref _items[index];
            }
        }

        /// <summary>The token at <paramref name="index"/>, or the last token (EOF once lexing is done) past the end.</summary>
        public ref readonly Token At(int index)
        {
            if (_count == 0) throw new InvalidOperationException("token buffer is empty");
            return ref _items[(uint)index < (uint)_count ? index : _count - 1];
        }

        public ReadOnlySpan<Token> AsSpan() => new(_items, 0, _count);

        public void Add(in Token token)
        {
            if (_count == _items.Length) Array.Resize(ref _items, _items.Length * 2);
            _items[_count++] = token;
        }

        internal void Add(TokenKind kind, int start, int length) => Add(new Token(kind, start, length));
    }
}
