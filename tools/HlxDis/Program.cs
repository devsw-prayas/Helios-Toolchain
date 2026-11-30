namespace Helios.HlxDis
{
    internal static class Program
    {
        private static int Main(string[] args) => HlxDisDriver.Run(args, Console.Out, Console.Error);
    }
}
