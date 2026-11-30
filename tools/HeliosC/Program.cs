namespace Helios.Cli
{
    internal static class Program
    {
        private static int Main(string[] args) => Driver.Run(args, Console.Out, Console.Error);
    }
}
