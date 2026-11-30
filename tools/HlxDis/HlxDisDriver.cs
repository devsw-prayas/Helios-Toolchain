using Helios.Compiler.Hlx;

namespace Helios.HlxDis
{
    /// <summary>
    /// The hlx-dis command line: disassembles a .hlx image to the <see cref="HlxDisassembler"/> text form, verifies one,
    /// or assembles the text form back into an image. Exit codes: 0 ok, 1 the input is invalid (verifier errors or
    /// assembler errors), 2 bad usage or an unreadable or unwritable file.
    /// </summary>
    public static class HlxDisDriver
    {
        public const int ExitOk = 0;
        public const int ExitInvalid = 1;
        public const int ExitUsage = 2;

        public const string Usage =
            "usage: hlx-dis [-o <out.txt>] <image.hlx>       disassemble (to stdout without -o)\n" +
            "       hlx-dis --verify <image.hlx>             print verifier diagnostics only\n" +
            "       hlx-dis --asm -o <out.hlx> <listing.txt> assemble a listing back into an image\n" +
            "       hlx-dis -h | --help\n";

        private enum Mode { Disassemble, Verify, Assemble }

        public static int Run(string[] args, TextWriter stdout, TextWriter stderr)
        {
            var mode = Mode.Disassemble;
            string? input = null, output = null;
            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "-h" or "--help": stdout.Write(Usage); return ExitOk;
                    case "--verify": mode = Mode.Verify; break;
                    case "--asm": mode = Mode.Assemble; break;
                    case "-o":
                        if (++i == args.Length) return UsageError(stderr, "-o needs a path");
                        output = args[i];
                        break;
                    default:
                        if (args[i].StartsWith('-')) return UsageError(stderr, $"unknown option '{args[i]}'");
                        if (input is not null) return UsageError(stderr, "only one input is accepted");
                        input = args[i];
                        break;
                }
            }
            if (input is null) return UsageError(stderr, "no input");
            if (mode == Mode.Assemble && output is null) return UsageError(stderr, "--asm needs -o <out.hlx>");
            if (mode == Mode.Verify && output is not null) return UsageError(stderr, "--verify takes no -o");

            try
            {
                return mode switch
                {
                    Mode.Verify => Verify(File.ReadAllBytes(input), input, stdout),
                    Mode.Assemble => Assemble(File.ReadAllText(input), input, output!, stderr),
                    _ => Disassemble(File.ReadAllBytes(input), output, stdout, stderr),
                };
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                stderr.Write($"hlx-dis: {e.Message}\n");
                return ExitUsage;
            }
        }

        private static int UsageError(TextWriter stderr, string message)
        {
            stderr.Write($"hlx-dis: {message}\n{Usage}");
            return ExitUsage;
        }

        private static int Disassemble(byte[] image, string? output, TextWriter stdout, TextWriter stderr)
        {
            if (!HlxDisassembler.TryDisassemble(image, out var text))
            {
                stderr.Write(text);
                return ExitInvalid;
            }
            if (output is null) stdout.Write(text);
            else File.WriteAllText(output, text);
            return ExitOk;
        }

        private static int Verify(byte[] image, string path, TextWriter stdout)
        {
            var diags = HlxVerifier.Verify(image);
            foreach (var d in diags) stdout.Write($"{path}: {d}\n");
            if (diags.Count == 0) stdout.Write($"{path}: ok\n");
            return diags.Count == 0 ? ExitOk : ExitInvalid;
        }

        private static int Assemble(string text, string path, string output, TextWriter stderr)
        {
            byte[] image;
            try
            {
                image = HlxAssembler.Assemble(text);
            }
            catch (HlxAsmException e)
            {
                stderr.Write($"{path}:{e.Message}\n");
                return ExitInvalid;
            }
            File.WriteAllBytes(output, image);
            return ExitOk;
        }
    }
}
