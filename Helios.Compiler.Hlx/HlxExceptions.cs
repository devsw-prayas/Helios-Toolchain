namespace Helios.Compiler.Hlx
{
    /// <summary>The builder was used incorrectly, for example an unknown opcode, bad arity or a bad tensor.</summary>
    public class HlxBuildException(string message) : Exception(message);

    /// <summary>A strict-SSA rule was broken: a tensor defined twice, used before its definition, or never defined.</summary>
    public sealed class HlxSsaException(string message) : HlxBuildException(message);
}
