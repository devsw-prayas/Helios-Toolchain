namespace Helios.Compiler.Registry
{
    public enum TokenKind : byte
    {
        // ── Structural ────────────────────────────────────────────────
        KdNewLine,
        KdIndent,
        KdDedent,
        KdEoF,

        // ── Identifiers & Literals ────────────────────────────────────
        KdName,
        KdIntegerLiteral,
        KdFloatingLiteral,
        KdStringLiteral,

        // ── Model Structure Keywords ──────────────────────────────────
        KdModel,
        KdInit,
        KdForward,
        KdBackward,
        KdReturn,
        KdInclude,
        KdRun,
        KdTuple,
        KdSelf,
        KdDefault,

        // ── HCX Control Flow ──────────────────────────────────────────
        KdLoopBegin,
        KdLoopOut,
        KdWhileBegin,
        KdWhileOut,
        KdIfBegin,
        KdIfElse,           // if_else  (not "else")
        KdIfEnd,
        KdSwitchBegin,
        KdSwitchCase,       // switch_case  (not "case")
        KdSwitchEnd,

        // ── Compiler Directive Triggers ───────────────────────────────
        // Emitted by lexer after '#' disambiguation — '#' itself is never emitted
        KdCompiler,
        KdPragma,

        // ── Compiler Directive Names ──────────────────────────────────
        KdOptimize,
        KdTarget,
        KdMixPrec,
        KdMemory,
        KdEnforce,
        KdQuantize,
        KdGradClip,
        KdSeed,
        KdVerify,
        KdDebug,
        KdProfile,

        // ── Pragma Directive Names ────────────────────────────────────
        KdLoopDepth,
        KdGrow,
        KdEnd,              // #pragma end

        // ── Directive Argument Values — Target ────────────────────────
        KdCpu,              // cpu
        KdGpu,              // gpu

        // ── Directive Argument Values — Memory ───────────────────────
        KdStatic,           // static
        KdDynamic,          // dynamic

        // ── Directive Argument Values — Switch ────────────────────────
        KdOn,               // on
        KdOff,              // off

        // ── Directive Argument Values — Enforce ───────────────────────
        KdReuse,            // reuse

        // ── Directive Argument Values — grad_clip Mode ────────────────
        KdNorm,             // norm
        KdValue,            // value

        // ── Directive Argument Values — Precision (mix_prec / quantize)
        KdF16,              // f16
        KdBf16,             // bf16
        KdF32,              // f32
        KdF64,              // f64
        KdInt8Arg,          // reserved: never emitted; "int8" lexes as KdInt8 in every position
        KdInt4Arg,          // int4  (quantize argument)

        // ── Directive Argument Values — Seed Strategy ─────────────────
        KdReplicate,        // replicate
        KdJitter,           // jitter
        KdHash,             // hash

        // ── Dtype Keywords (type hint positions) ──────────────────────
        KdFloat16,          // float16
        KdBFloat16,         // bfloat16
        KdFloat32,          // float32
        KdFloat64,          // float64
        KdTf32,             // tf32
        KdInt8,             // int8
        KdInt16,            // int16
        KdInt32,            // int32
        KdInt64,            // int64
        KdTensor,           // tensor  (type hint wrapper)

        // ── Operators ─────────────────────────────────────────────────
        KdEquals,           // =
        KdPlus,             // +
        KdMinus,            // -
        KdStar,             // *
        KdSlash,            // /
        KdMatmul,           // @
        KdDot,              // .
        KdComma,            // ,
        KdColon,            // :
        KdPipe,             // |
        KdLParen,           // (
        KdRParen,           // )
        KdLBracket,         // [
        KdRBracket,         // ]

        // ── Meta ──────────────────────────────────────────────────────
        KdError,            // carries offending character — never blocks tokenization

        // ── Appended after v2.1 (append only; never reorder) ──────────
        KdStarStar,         // **  (scalar power)
        KdIntType,          // int    (SCALAR_TYPE)
        KdFloatType,        // float  (SCALAR_TYPE)
        KdBool,             // bool
        KdUInt8,            // uint8
        KdFloat8E4M3,       // float8_e4m3
        KdFloat8E5M2,       // float8_e5m2
        KdSlashSlash,       // //  (scalar floor division)
        KdQuestion,         // ?   (reserved: symbolic dim in a where binding)
    }
}