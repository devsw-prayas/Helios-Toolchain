# Helios-Toolchain

[![CI](https://github.com/devsw-prayas/Helios-Toolchain/actions/workflows/ci.yml/badge.svg)](https://github.com/devsw-prayas/Helios-Toolchain/actions/workflows/ci.yml)

Compiler and command-line tools for HDS, the model-definition language of Helios-DLX.  
Developed by [Prayas Bharadwaj](https://www.linkedin.com/in/prayas-bharadwaj-053886323/)

## What it is

HDS describes neural-network models: weights, a forward pass and a backward pass. The toolchain compiles it to Helios-DLX IR (`.hlx`), the compact binary format run by the Helios-DLX engine. Shapes are static and dtypes are strict; a mismatch in either is a compile error. Written in C# on .NET 8, with no external runtime dependencies.

> **Note:** the front end (lexing, parsing, project loading, diagnostics) and the `.hlx` v2.1 format are complete. Resolution, type checking and HDS → `.hlx` code generation are in progress.

## Layout

| Project | Purpose |
|---|---|
| **Helios.Compiler** | HDS front end: lexer, parser, syntax tree, diagnostics, project loading |
| **Helios.Compiler.Hlx** | `.hlx` v2.1 builder, reader, verifier, disassembler and assembler |
| **Helios.Compiler.Registry** | Language and ISA tables: opcodes, op schemas, dtypes, keywords, error codes |
| **tools/HeliosC** | `helios-c`, the compiler driver |
| **tools/HlxDis** | `hlx-dis`, the `.hlx` disassembler and assembler |
| **tools/SchemaGen** | Generates the op schema table from `Schemas/*.json` |
| **benchmarks/** | BenchmarkDotNet lexer and parser benchmarks |

## Build

### Requirements

- Windows 10/11 (Linux and macOS untested)
- .NET SDK 8+

### Setup

```bash
git clone https://github.com/devsw-prayas/Helios-Toolchain.git
cd Helios-Toolchain
dotnet build Helios.sln
dotnet test Helios.sln
```

## HDS

```
#compiler optimize(2)

model Linear:
    init(d_in: int, d_out: int):
        self.w: tensor[float32, (d_in, d_out)] = param(init=xavier_uniform)
        self.b: tensor[float32, (d_out)] = param(init=zeros)

    forward(x: tensor[float32, (batch, d_in)]):
        return matmul(x, self.w) + self.b

    backward() = default


run Linear(d_in=784, d_out=10) where batch=32:
    forward(images)
    backward()
```

Every model defines `init`, `forward` and `backward`. Params declare their dtype and shape. Init arguments bind model
sizes such as `d_in`, and `where` binds execution sizes such as `batch`. A project has exactly one `run`, its entry
point, and its file starts with `#compiler optimize(N)`. A larger example is in [`examples/mlp.hds`](examples/mlp.hds).

## helios-c

```bash
dotnet run --project tools/HeliosC -- [options] <file.hds | project.hdxproj>
```

| Option | Effect |
|---|---|
| *(none)* | Check the input and report diagnostics |
| `--dump-tokens` | Print the token stream |
| `--dump-ast` | Print the syntax tree |
| `--format` | Print the canonical source |
| `--dump-fir` | Resolve names and print the resolved tree (FIR); a `.hds` file is loaded with its includes |

Exit codes: `0` clean, `1` errors in the input, `2` bad usage or unreadable input.

Diagnostics carry a stable code (`H-SSSS-NNNN`, where `SSSS` is the stage) and point at the source:

```
error[H-0200-0010]: expected expression, got end of line
 --> broken.hds:5:32
  |
5 |         y = matmul(x, self.w) +
  |                                ^
```

## hlx-dis

```bash
dotnet run --project tools/HlxDis -- [options] <input>
```

| Command | Effect |
|---|---|
| `hlx-dis <image.hlx> [-o out.txt]` | Disassemble to a text listing |
| `hlx-dis --verify <image.hlx>` | Check an image against the format rules |
| `hlx-dis --asm -o <out.hlx> <listing.txt>` | Assemble a listing into an image |

A listing reassembles to the identical bytes:

```
tensors 4
  %0 input float32[4,64] "x"
  %1 param float32[64,32] "w"
  %2 temp float32[4,32] "y"
  %3 output float32[4,32] "z"
consts 0
code 4
  %0:float32[4,64] = input
  %1:float32[64,32] = param
  %2:float32[4,32] = matmul %0, %1
  %3:float32[4,32] = relu %2
```

See [`examples/linear_relu.hlx.txt`](examples/linear_relu.hlx.txt).

## License

MIT License. See [LICENSE](LICENSE) for details.
