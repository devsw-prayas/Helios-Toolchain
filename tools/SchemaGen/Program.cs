using Helios.Tools.SchemaGen;

// Usage: dotnet run --project tools/SchemaGen [-- <schemasDir> <outputFile>]
// Defaults resolve from the repo root (the folder holding Helios.sln).
var root = SchemaGenerator.FindRepoRoot(AppContext.BaseDirectory)
           ?? SchemaGenerator.FindRepoRoot(Directory.GetCurrentDirectory())
           ?? throw new InvalidOperationException("Helios.sln not found above the current directory");

var schemasDir = args.Length > 0 ? args[0] : SchemaGenerator.DefaultSchemasDir(root);
var outputFile = args.Length > 1 ? args[1] : SchemaGenerator.DefaultOutputFile(root);

try
{
    var code = SchemaGenerator.Generate(schemasDir);
    File.WriteAllText(outputFile, code);
    Console.WriteLine($"wrote {outputFile}");
    return 0;
}
catch (SchemaException e)
{
    Console.Error.WriteLine($"schema error: {e.Message}");
    return 1;
}
