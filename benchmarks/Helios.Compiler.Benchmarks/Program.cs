using BenchmarkDotNet.Running;

namespace Helios.Compiler.Benchmarks
{
    internal static class Program
    {
        // dotnet run -c Release --project benchmarks/Helios.Compiler.Benchmarks -- --filter '*'
        private static void Main(string[] args) => BenchmarkSwitcher.FromAssembly(typeof(Program).Assembly).Run(args);
    }
}
