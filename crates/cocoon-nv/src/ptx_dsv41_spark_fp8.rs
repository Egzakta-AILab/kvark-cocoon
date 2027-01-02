//! High-Throughput `sm_89..=sm_121` FP8 (`E4M3 -> F32`) Prefill TC PTX 8.4 Kernels
//! (`ptx_dsv41_spark_fp8.rs`).
//!
//! Targets NVIDIA DGX Spark (`GB10 sm_121`, 181.0 TFLOP/s FP8 E4M3->F32 TC — 1.92x FP16!)
//! and Ada/Hopper/Blackwell (`sm_89+`). Owned exclusively by E1 (`DeepSeek-V4.1-Flash-1214`).
//! Strict ASCII, 0 atomics, 0 register spills (`ptxas -arch=sm_89` & `-arch=sm_120`).
//!
//! Kernels (Lean 4 Spark Theorems 9.2–9.3):
//! 1. `dsv41_f32_to_e4m3_rowwise`                  - Row-wise dynamic absmax scaling (`max/256`, clamp >= 1e-6)
//!    F32 -> E4M3 quantization (1 warp/row, coalesced `v4.f32`).
//! 2. `dsv41_exl3_dequant_e4m3`                    - Direct EXL3 -> E4M3 (`* 64.0` exact exp+6 FMA!)
//!    Half the DRAM write footprint of `dequant_f16`!
//! 3. `dsv41_exl3_dequant_grouped_e4m3`            - 3D-grid (`wo_a`) EXL3 -> E4M3 (`* 64.0`).
//! 4. `dsv41_e4m3_gemm_tc_128x128_3s_f32`          - `BM=128, BN=128, BK=64`, 3-stage `cp.async`,
//!    `GROUP_M=8` L2 swizzle, `mma.m16n8k32.f32.e4m3.e4m3.f32`, `128 FLOP/B` intensity!
//! 5. `dsv41_e4m3_gemm_tc_128x128_3s_grouped_f32`  - 3D-grid (`wo_a`) variant.
//! 6. `dsv41_exl3_pf_64x64_e4m3_dual_grouped_f32`  - `BM=64, BN=64, BK=64` 8-warp 2-stage `cp.async`
//!    FP8 SMEM-dequant routed MoE prefill (`w1` + `w3`), 1 `bar.sync 0` per `K=64`!
//! 7. `dsv41_exl3_pf_64x64_e4m3_w2_grouped_f32`    - `BM=64, BN=64, BK=64` 2-stage FP8 routed MoE `w2`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_dsv41_spark_fp8.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

const FP8_HALFINT_SETUP_PTX: &str = r#"
    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2
    shr.u32 %r36, %r7, 2;         // words_v4 = words / 4
    shr.u32 %r8, %r2, 4;          // bits = floor(bpw) in 1..=6
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;

    shl.b32 %r16, %r8, 1;
    add.u32 %r16, %r16, 1;
    shl.b32 %r19, %r6, 2;
    add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16;
    add.u32 %r16, %r16, %r8;
    sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;

    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
"#;

/// Decode 8 weights per lane directly into `* 64.0` scaled FP16x2 (`%hc0 = 0x36ee36ee`, `%hc1 = 0xe131e131`)
/// and convert to 4 `.b16` E4M3 pairs (`%eb0..%eb3`) with zero extra multiplies!
const FP8_HALFINT_DECODE8_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;
    cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;
    cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;
    cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
    cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave F3 (Lean 4 Theorem 15.3): Zero-chain `1.5 bpw` (`packed_u16 == 24`, `r8=1, r9=2`) EXL3 -> E4M3 decode!
/// All 8 16-bit windows lie strictly inside ONE 32-bit `%r28` at `[16, 14, 13, 11, 10, 8, 7, 5]` (`5 + 16 = 21 <= 32`):
/// drops `%r27` shared load + 14 serial `shf.l/shl` ops and breaks the 7-deep dependency chain at `0-ULP`!
const FP8_DECODE8_B15_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;

    bfe.u32 %r30, %r28, 16, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 14, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r28,  7, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  5, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave H2b (Lean 4 Spark Theorem 17.1): Zero-chain `1.0 bpw` (`packed_u16 == 16`, `r8=1, r9=1`)
/// EXL3 -> E4M3 decode (`0-ULP` bit-identical to `FP8_HALFINT_DECODE8_E4M3_PTX`, windows `[16..9]`).
const FP8_DECODE8_B10_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;

    bfe.u32 %r30, %r28, 16, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 15, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28, 14, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r28, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  9, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave H2 (Lean 4 Spark Theorem 18.1): Zero-chain `2.0 bpw` (`packed_u16 == 32`) EXL3 -> E4M3 decode!
const FP8_DECODE8_B20_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;

    bfe.u32 %r30, %r28, 16, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 14, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  2, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave H2 (Lean 4 Spark Theorem 18.1): Zero-chain `5.0 bpw` (`packed_u16 == 80`, 100% of 40L dense!) EXL3 -> E4M3 decode!
const FP8_DECODE8_B50_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 20;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r27,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave H2 (Lean 4 Spark Theorem 18.1): Zero-chain `6.0 bpw` (`packed_u16 == 96`) EXL3 -> E4M3 decode!
const FP8_DECODE8_B60_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r27, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r29, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r29,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave I-2 (Lean 4 Spark Theorem 19.2): Zero-chain `2.5 bpw` (`packed_u16 == 40`, `r8=2, r9=3`,
/// `18.3%` of all `mia-155bpw` `w2` experts!) EXL3 -> E4M3 decode (`0-ULP` exact).
const FP8_DECODE8_B25_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r28,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  3, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave K-E1 (Lean 4 Spark Theorem 50.2): Zero-chain `3.0 bpw` (`packed_u16 == 48`, `78.0%` of
/// `mia-29bpw` routed experts!) EXL3 -> E4M3 decode (`0-ULP` exact).
const FP8_DECODE8_B30_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  7, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// Wave K-E1 (Lean 4 Spark Theorem 50.2): Zero-chain `4.0 bpw` (`packed_u16 == 64`, `2.4%` of
/// `mia-29bpw` routed experts!) EXL3 -> E4M3 decode (`0-ULP` exact).
const FP8_DECODE8_B40_E4M3_PTX: &str = r#"
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 16;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb0, %ma0;

    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb2, %ma2;

    and.b32 %r30, %r28, 0xffff; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb1, %ma1;

    bfe.u32 %r30, %r27,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1; cvt.rn.satfinite.e4m3x2.f16x2 %eb3, %ma3;
"#;

/// 1. Row-wise dynamic F32 -> E4M3 quantization (`1` warp = `32` threads per row, `8` warps/CTA = `8` rows/CTA).
/// Stores `row_scale[row] = max_abs / 256.0` (clamped `>= 1e-6`, multiplied by `0.015625` = `1/64`
/// directly so GEMM epilogue only does 1 single `mul.f32` per output element!).
/// Wait: we store `eff_scale[row] = (max_abs / 256.0) * 0.015625 = max_abs / 16384.0` (`p_post_scale` param!).
/// Grid = (`(M + 7) / 8`, 1, 1), Block = (`256`, 1, 1). Requires `K % 128 == 0`.
fn emit_f32_to_e4m3_rowwise(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_f32_to_e4m3_rowwise(
    .param .u64 p_src_f32,
    .param .u64 p_dst_e4m3,
    .param .u64 p_dst_scale,
    .param .u32 p_m,
    .param .u32 p_k,
    .param .f32 p_w_inv_scale
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .b16 %e<2>;
    .reg .b32 %pk;
    .reg .u64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_src_f32];
    ld.param.u64 %rd1, [p_dst_e4m3];
    ld.param.u64 %rd2, [p_dst_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_k];
    ld.param.f32 %f10, [p_w_inv_scale];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;                // warp 0..7
    and.b32 %r5, %r3, 31;               // lane 0..31
    shl.b32 %r6, %r2, 3;
    add.u32 %r6, %r6, %r4;              // row = ctaid.x * 8 + warp
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_QE_EX;

    mul.wide.u32 %rd3, %r6, %r1;
    shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4; // src row ptr
    add.u64 %rd5, %rd1, %rd3;                         // dst row ptr (1 B/elem)

    // Pass 1: warp absmax over K (each lane strides by 128 floats = 4 floats/iter)
    mov.f32 %f4, 0.0;
    shl.b32 %r7, %r5, 2;                // k = lane * 4
    setp.lt.u32 %p1, %r7, %r1;
    @!%p1 bra L_QE_RED;
L_QE_MAX:
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2;
    max.f32 %f4, %f4, %f0;
    add.u32 %r7, %r7, 128;
    setp.lt.u32 %p1, %r7, %r1;
    @%p1 bra L_QE_MAX;

L_QE_RED:
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;

    // row_scale = max(row_absmax / 256.0, 1e-6); inv_scale = 1.0 / row_scale
    mul.f32 %f6, %f4, 0f3b800000;       // * (1/256.0)
    max.f32 %f6, %f6, 0f358637bd;       // max(..., 1e-6)
    rcp.approx.ftz.f32 %f7, %f6;        // inv_scale
    mul.f32 %f8, %f6, %f10;             // eff_scale = row_scale * w_inv_scale
    setp.eq.u32 %p2, %r5, 0;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    @%p2 st.global.f32 [%rd7], %f8;

    // Pass 2: quantize & store 4 E4M3 bytes (1 u32) per lane per iter
    shl.b32 %r7, %r5, 2;
    setp.lt.u32 %p1, %r7, %r1;
    @!%p1 bra L_QE_EX;
L_QE_WR:
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd4, %rd8;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];
    mul.f32 %f0, %f0, %f7; mul.f32 %f1, %f1, %f7;
    mul.f32 %f2, %f2, %f7; mul.f32 %f3, %f3, %f7;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {%e0, %e1};
    add.u64 %rd9, %rd5, %rd6;
    st.global.u32 [%rd9], %pk;
    add.u32 %r7, %r7, 128;
    setp.lt.u32 %p1, %r7, %r1;
    @%p1 bra L_QE_WR;

L_QE_EX:
    ret;
}

"#,
    );
}

/// 2, 3 & 12. Direct EXL3 -> E4M3 (`* 64.0`) dequantizer (`mode=0` single strip, `mode=1` grouped `wo_a`, `mode=2` pair `w1`+`w3`).
/// Grid = (`(cur_nb + 7) / 8`, `mode==1 ? o_groups : (mode==2 ? 2 : 1)`, 1), Block = (`256`, 1, 1) — 8 warps = 8 `n_blocks` per CTA.
/// Writes `[cur_nb * 16, K]` row-major E4M3 via coalesced `st.global.v4.u32` (`16` bytes/row per `k_block`!).
fn emit_dequant_e4m3(out: &mut String, entry: &str, lbl: &str, mode: u8) {
    let params = match mode {
        1 => {
            "    .param .u64 p_tr_base,\n\
             \x20   .param .u64 p_slice_meta,\n\
             \x20   .param .u64 p_w_e4m3,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks"
        }
        2 => {
            "    .param .u64 p_tr0,\n\
             \x20   .param .u64 p_tr1,\n\
             \x20   .param .u64 p_w_e4m3,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_pk0,\n\
             \x20   .param .u32 p_pk1"
        }
        _ => {
            "    .param .u64 p_trellis,\n\
             \x20   .param .u64 p_w_e4m3,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_nb_off,\n\
             \x20   .param .u32 p_cur_nb,\n\
             \x20   .param .u32 p_packed_u16"
        }
    };
    let prologue = match mode {
        1 => {
            "    ld.param.u64 %rd0, [p_tr_base];\n\
             \x20   ld.param.u64 %rd16, [p_slice_meta];\n\
             \x20   ld.param.u64 %rd1, [p_w_e4m3];\n\
             \x20   ld.param.u32 %r0, [p_k_blocks];\n\
             \x20   ld.param.u32 %r1, [p_n_blocks];\n\
             \x20   mov.u32 %r42, %ctaid.y;\n\
             \x20   cvt.u64.u32 %rd17, %r42; shl.b64 %rd17, %rd17, 4;\n\
             \x20   add.u64 %rd17, %rd16, %rd17;\n\
             \x20   ld.global.nc.u64 %rd18, [%rd17 + 0];\n\
             \x20   ld.global.nc.u64 %rd19, [%rd17 + 8];\n\
             \x20   add.u64 %rd0, %rd0, %rd18;\n\
             \x20   cvt.u32.u64 %r2, %rd19;\n\
             \x20   mul.wide.u32 %rd18, %r1, %r0; shl.b64 %rd18, %rd18, 8;\n\
             \x20   cvt.u64.u32 %rd19, %r42; mul.lo.u64 %rd18, %rd18, %rd19;\n\
             \x20   add.u64 %rd1, %rd1, %rd18;\n\
             \x20   mov.u32 %r40, 0;\n\
             \x20   mov.u32 %r41, %r1;"
        }
        2 => {
            "    mov.u32 %r42, %ctaid.y;\n\
             \x20   setp.eq.u32 %p5, %r42, 0;\n\
             \x20   ld.param.u64 %rd16, [p_tr0]; ld.param.u64 %rd17, [p_tr1]; selp.u64 %rd0, %rd16, %rd17, %p5;\n\
             \x20   ld.param.u32 %r40,  [p_pk0]; ld.param.u32 %r41,  [p_pk1]; selp.u32 %r2,  %r40,  %r41,  %p5;\n\
             \x20   ld.param.u64 %rd1, [p_w_e4m3];\n\
             \x20   ld.param.u32 %r0, [p_k_blocks];\n\
             \x20   ld.param.u32 %r1, [p_n_blocks];\n\
             \x20   mul.wide.u32 %rd18, %r1, %r0; shl.b64 %rd18, %rd18, 8;\n\
             \x20   cvt.u64.u32 %rd19, %r42; mul.lo.u64 %rd18, %rd18, %rd19;\n\
             \x20   add.u64 %rd1, %rd1, %rd18;\n\
             \x20   mov.u32 %r40, 0;\n\
             \x20   mov.u32 %r41, %r1;"
        }
        _ => {
            "    ld.param.u64 %rd0, [p_trellis];\n\
             \x20   ld.param.u64 %rd1, [p_w_e4m3];\n\
             \x20   ld.param.u32 %r0, [p_k_blocks];\n\
             \x20   ld.param.u32 %r1, [p_n_blocks];\n\
             \x20   ld.param.u32 %r40, [p_nb_off];\n\
             \x20   ld.param.u32 %r41, [p_cur_nb];\n\
             \x20   ld.param.u32 %r2, [p_packed_u16];"
        }
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .b8  s_out[2048];
    .reg .pred %p<7>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<24>;

{prologue}

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    mov.u32 %r11, %ctaid.x;       // local_nb = ctaid.x (Wave H2a: 8 warps = 8 contiguous k_blocks = 128B coalesced line!)
    setp.ge.u32 %p0, %r11, %r41;
    @%p0 bra {lbl}_EX;
    add.u32 %r14, %r40, %r11;     // global nb = nb_off + local_nb
{setup}
    // Exact * 64.0 (exp + 6) EXL3 FP16 decode constants -> direct E4M3 conversion!
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    // Warp w handles k_block = kb0 + w (step +8 k_blocks = +128 bytes/row per outer iter!)
    mad.lo.u32 %r37, %r5, %r1, %r14;                  // tile_init = warp * n_blocks + global_nb
    mul.wide.u32 %rd5, %r37, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 4; // stride for +8 k_blocks

    // Staging s_out[16 rows x 128 B = 2048 B]:
    // Warp w writes rows r=(lane>>2), r+8 at col = w*16 + (lane&3)*2 (+8 for high half)
    mov.u32 %r37, s_out;
    shr.u32 %r38, %r6, 2; shl.b32 %r38, %r38, 7;     // (lane>>2) * 128
    shl.b32 %r39, %r5, 4;                             // warp * 16
    and.b32 %r47, %r6, 3; shl.b32 %r47, %r47, 1;     // (lane&3) * 2
    add.u32 %r43, %r37, %r38; add.u32 %r43, %r43, %r39; add.u32 %r43, %r43, %r47;

    // 100% Coalesced 128B full-cache-line global write: tid 0..127 -> 16 rows x 8 lanes x 16B!
    setp.lt.u32 %p2, %r4, 128;
    shl.b32 %r44, %r4, 4; add.u32 %r44, %r37, %r44;  // s_out[tid * 16] (0 bank conflicts!)
    shr.u32 %r38, %r4, 3;                             // out_r = 0..15
    and.b32 %r39, %r4, 7; shl.b32 %r39, %r39, 4;     // out_c_bytes = 0,16,32,...,112
    shl.b32 %r45, %r11, 4; add.u32 %r45, %r45, %r38; // out_row = local_nb * 16 + out_r
    shl.b32 %r46, %r0, 4;                             // K = k_blocks * 16 (bytes/row)
    mul.wide.u32 %rd20, %r45, %r46;
    cvt.u64.u32 %rd21, %r39; add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd1, %rd20;                       // global dst ptr (128B aligned per 8 lanes!)

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_EX;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    setp.eq.u32 %p6, %r2, 80;
    @%p6 bra {lbl}_L50;
    setp.eq.u32 %p6, %r2, 96;
    @%p6 bra {lbl}_L60;

{lbl}_LOOP:
    bar.warp.sync 0xffffffff;
    @%p4 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_DEC:
{dec}
    st.shared.u16 [%r43 +    0], %eb0;
    st.shared.u16 [%r43 + 1024], %eb1;
    st.shared.u16 [%r43 +    8], %eb2;
    st.shared.u16 [%r43 + 1032], %eb3;
    bar.sync 0;
    @%p2 ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
    and.pred %p5, %p5, %p2;
    @%p5 st.global.v4.u32 [%rd20], {{%r30, %r31, %r32, %r33}};
    bar.sync 0;
    add.u32 %r39, %r39, 128;
    add.u64 %rd20, %rd20, 128;
    @%p0 bra {lbl}_LOOP;
    bra {lbl}_EX;

{lbl}_L50:
    bar.warp.sync 0xffffffff;
    @%p4 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC50;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_DEC50:
{dec50}
    st.shared.u16 [%r43 +    0], %eb0;
    st.shared.u16 [%r43 + 1024], %eb1;
    st.shared.u16 [%r43 +    8], %eb2;
    st.shared.u16 [%r43 + 1032], %eb3;
    bar.sync 0;
    @%p2 ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
    and.pred %p5, %p5, %p2;
    @%p5 st.global.v4.u32 [%rd20], {{%r30, %r31, %r32, %r33}};
    bar.sync 0;
    add.u32 %r39, %r39, 128;
    add.u64 %rd20, %rd20, 128;
    @%p0 bra {lbl}_L50;
    bra {lbl}_EX;

{lbl}_L60:
    bar.warp.sync 0xffffffff;
    @%p4 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC60;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_DEC60:
{dec60}
    st.shared.u16 [%r43 +    0], %eb0;
    st.shared.u16 [%r43 + 1024], %eb1;
    st.shared.u16 [%r43 +    8], %eb2;
    st.shared.u16 [%r43 + 1032], %eb3;
    bar.sync 0;
    @%p2 ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
    and.pred %p5, %p5, %p2;
    @%p5 st.global.v4.u32 [%rd20], {{%r30, %r31, %r32, %r33}};
    bar.sync 0;
    add.u32 %r39, %r39, 128;
    add.u64 %rd20, %rd20, 128;
    @%p0 bra {lbl}_L60;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        prologue = prologue,
        lbl = lbl,
        setup = FP8_HALFINT_SETUP_PTX,
        dec = FP8_HALFINT_DECODE8_E4M3_PTX,
        dec50 = FP8_DECODE8_B50_E4M3_PTX,
        dec60 = FP8_DECODE8_B60_E4M3_PTX,
    );
}

/// 4 & 5. `BM=128, BN=128, BK=64`, 3-stage `cp.async`, `GROUP_M=8` L2-swizzled FP8 `E4M3->F32` TC GEMM
/// with optional zero-extra-SMEM fused `Had128(d_svh)` epilogue (`p_svh != 0`, Lean 4 Theorem 10.4!).
/// Grid = (`ceil(N/128)`, `ceil(M/128)`, `[o_groups]`), Block = (`256`, 1, 1). Requires `K % 64 == 0`.
fn emit_e4m3_gemm_128x128_3s(out: &mut String, entry: &str, lbl: &str, grouped: bool, f16_out: bool) {
    let y_shift = if f16_out { 1 } else { 2 };
    let group_offset_code = if grouped {
        "    mov.u32 %r35, %ctaid.z;\n\
         \x20   mul.wide.u32 %rd20, %r35, %r0;\n\
         \x20   cvt.u64.u32 %rd21, %r2;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   add.u64 %rd0, %rd0, %rd22;\n\
         \x20   mul.wide.u32 %rd22, %r35, %r1;\n\
         \x20   mul.lo.u64 %rd22, %rd22, %rd21;\n\
         \x20   add.u64 %rd1, %rd1, %rd22;\n\
         \x20   shl.b64 %rd22, %rd20, 2;\n\
         \x20   add.u64 %rd8, %rd8, %rd22;\n\
         \x20   setp.eq.u64 %p15, %rd_svh, 0;\n\
         \x20   @%p15 bra {lbl}_GRP_PLAIN;\n\
         \x20   mul.wide.u32 %rd22, %r35, %r1;\n\
         \x20   shl.b64 %rd21, %rd22, 1; add.u64 %rd_svh, %rd_svh, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, {y_shift}; add.u64 %rd2, %rd2, %rd22;\n\
         \x20   bra {lbl}_GRP_DONE;\n\
         {lbl}_GRP_PLAIN:\n\
         \x20   cvt.u64.u32 %rd21, %r3;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, {y_shift};\n\
         \x20   add.u64 %rd2, %rd2, %rd22;\n\
         {lbl}_GRP_DONE:\n"
            .replace("{lbl}", lbl)
            .replace("{y_shift}", &y_shift.to_string())
    } else {
        String::new()
    };

    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         \x20   .param .u64 p_a_e4m3,\n\
         \x20   .param .u64 p_b_e4m3,\n\
         \x20   .param .u64 p_y_f32,\n\
         \x20   .param .u64 p_a_scale,\n\
         \x20   .param .u64 p_svh,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_n,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_y_stride\n\
         )\n\
         {{\n\
         \x20   .shared .align 64 .b8 s_mem[49152];\n\
         \x20   .reg .pred %p<16>, %p_neg;\n\
         \x20   .reg .u16 %rs<4>;\n\
         \x20   .reg .f16 %h<4>;\n\
         \x20   .reg .u32 %r<56>, %r_lane, %r_tmp;\n\
         \x20   .reg .u32 %r_sza0, %r_sza1, %r_szb0, %r_szb1;\n\
         \x20   .reg .u32 %r_sa_st, %r_sb_st, %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1;\n\
         \x20   .reg .u32 %r_stg_rd, %r_stg_wr, %r_ca, %r_cb, %r_st_a, %r_st_b;\n\
         \x20   .reg .b32 %am<8>, %bn<8>;\n\
         \x20   .reg .u64 %rd<28>, %rd_svh;\n\
         \x20   .reg .f32 %sc<4>, %sv<4>, %f<16>;\n\
         \x20   .reg .f32 %c<64>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_a_e4m3];\n\
         \x20   ld.param.u64 %rd1, [p_b_e4m3];\n\
         \x20   ld.param.u64 %rd2, [p_y_f32];\n\
         \x20   ld.param.u64 %rd8, [p_a_scale];\n\
         \x20   ld.param.u64 %rd_svh, [p_svh];\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_n];\n\
         \x20   ld.param.u32 %r2, [p_k];\n\
         \x20   ld.param.u32 %r3, [p_y_stride];\n\
         {group_offset_code}\n\
         \x20   mov.u32 %r40, %nctaid.x;\n\
         \x20   mov.u32 %r41, %nctaid.y;\n\
         \x20   mov.u32 %r42, %ctaid.x;\n\
         \x20   mov.u32 %r43, %ctaid.y;\n\
         \x20   mad.lo.u32 %r44, %r43, %r40, %r42;\n\
         \x20   shl.b32 %r45, %r40, 3;\n\
         \x20   div.u32 %r46, %r44, %r45;\n\
         \x20   shl.b32 %r47, %r46, 3;\n\
         \x20   sub.u32 %r48, %r41, %r47;\n\
         \x20   min.u32 %r48, %r48, 8;\n\
         \x20   rem.u32 %r49, %r44, %r45;\n\
         \x20   rem.u32 %r50, %r49, %r48;\n\
         \x20   add.u32 %r5, %r47, %r50; shl.b32 %r5, %r5, 7;\n\
         \x20   div.u32 %r4, %r49, %r48; shl.b32 %r4, %r4, 7;\n\
         \x20   setp.ge.u32 %p0, %r4, %r1; @%p0 bra {lbl}_EXIT;\n\
         \x20   setp.ge.u32 %p0, %r5, %r0; @%p0 bra {lbl}_EXIT;\n\
         \n\
         \x20   mov.u32 %r6, %tid.x;\n\
         \x20   shr.u32 %r7, %r6, 5;\n\
         \x20   and.b32 %r8, %r6, 31;\n\
         \x20   shr.u32 %r9, %r7, 1; shl.b32 %r9, %r9, 5;\n\
         \x20   and.b32 %r10, %r7, 1; shl.b32 %r10, %r10, 6;\n\
         \n\
         \x20   // 64 bytes/row (64 E4M3 elements) -> IDENTICAL swizzle & cp.async geometry to FP16 BK=32!\n\
         \x20   shr.u32 %r11, %r6, 2;\n\
         \x20   and.b32 %r12, %r6, 3;\n\
         \x20   shr.u32 %r13, %r11, 1; and.b32 %r13, %r13, 3;\n\
         \x20   xor.b32 %r13, %r12, %r13; shl.b32 %r13, %r13, 4;\n\
         \x20   shl.b32 %r14, %r11, 6; add.u32 %r13, %r13, %r14;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_st, %r15, %r13;\n\
         \x20   add.u32 %r15, %r15, 24576; add.u32 %r_sb_st, %r15, %r13;\n\
         \n\
         \x20   shl.b32 %r16, %r12, 4; cvt.u64.u32 %rd3, %r16;\n\
         \x20   sub.u32 %r17, %r0, 1;\n\
         \x20   add.u32 %r18, %r5, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd4, %r19, %r2;\n\
         \x20   add.u64 %rd4, %rd4, %rd3; add.u64 %rd4, %rd0, %rd4;\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd5, %r19, %r2;\n\
         \x20   add.u64 %rd5, %rd5, %rd3; add.u64 %rd5, %rd0, %rd5;\n\
         \n\
         \x20   sub.u32 %r17, %r1, 1;\n\
         \x20   add.u32 %r18, %r4, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd6, %r19, %r2;\n\
         \x20   add.u64 %rd6, %rd6, %rd3; add.u64 %rd6, %rd1, %rd6;\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd7, %r19, %r2;\n\
         \x20   add.u64 %rd7, %rd7, %rd3; add.u64 %rd7, %rd1, %rd7;\n\
         \n\
         \x20   shr.u32 %r20, %r8, 3; and.b32 %r21, %r8, 7;\n\
         \x20   and.b32 %r22, %r20, 1; shl.b32 %r22, %r22, 3; add.u32 %r22, %r22, %r21;\n\
         \x20   shr.u32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r9, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_rd0, %r15, %r25; add.u32 %r_sa_rd0, %r_sa_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sa_rd1, %r15, %r25; add.u32 %r_sa_rd1, %r_sa_rd1, %r27;\n\
         \n\
         \x20   and.b32 %r22, %r20, 2; shl.b32 %r22, %r22, 2; add.u32 %r22, %r22, %r21;\n\
         \x20   and.b32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r10, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   add.u32 %r15, %r15, 24576; add.u32 %r_sb_rd0, %r15, %r25; add.u32 %r_sb_rd0, %r_sb_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sb_rd1, %r15, %r25; add.u32 %r_sb_rd1, %r_sb_rd1, %r27;\n\n"
    );

    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }

    let _ = write!(
        out,
        "\n\
         \x20   shr.u32 %r28, %r2, 6;                          // n_k64 = K / 64\n\
         \x20   setp.eq.u32 %p0, %r28, 0; @%p0 bra {lbl}_STORE;\n\
         \x20   mov.u32 %r29, 0;\n\
         \x20   mov.u32 %r_stg_rd, 0;\n\
         \x20   mov.u32 %r_stg_wr, 16384;\n\
         \n\
         \x20   cp.async.cg.shared.global [%r_sa_st +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   setp.gt.u32 %p11, %r28, 1;\n\
         \x20   @!%p11 bra {lbl}_PRO_WAIT0;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64;\n\
         \x20   add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +  8192], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 12288], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st +  8192], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st + 12288], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bra {lbl}_PRO_SYNC;\n\
         {lbl}_PRO_WAIT0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_PRO_SYNC:\n\
         \x20   bar.sync 0;\n\
         \n\
         {lbl}_KLOOP:\n\
         \x20   add.u32 %r30, %r29, 2;\n\
         \x20   setp.lt.u32 %p12, %r30, %r28;\n\
         \x20   @!%p12 bra {lbl}_NOCP;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64;\n\
         \x20   add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   add.u32 %r_st_a, %r_sa_st, %r_stg_wr;\n\
         \x20   add.u32 %r_st_b, %r_sb_st, %r_stg_wr;\n\
         \x20   cp.async.cg.shared.global [%r_st_a +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_st_a + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_st_b +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_st_b + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         {lbl}_NOCP:\n"
    );

    for (sa_rd, sb_rd) in [("%r_sa_rd0", "%r_sb_rd0"), ("%r_sa_rd1", "%r_sb_rd1")] {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_rd;\n\
             \x20   add.u32 %r_cb, {sb_rd}, %r_stg_rd;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16, %c17, %c18, %c19}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20, %c21, %c22, %c23}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24, %c25, %c26, %c27}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28, %c29, %c30, %c31}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c28, %c29, %c30, %c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c32, %c33, %c34, %c35}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c32, %c33, %c34, %c35}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c36, %c37, %c38, %c39}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c36, %c37, %c38, %c39}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c40, %c41, %c42, %c43}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c40, %c41, %c42, %c43}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c44, %c45, %c46, %c47}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c44, %c45, %c46, %c47}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c48, %c49, %c50, %c51}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c48, %c49, %c50, %c51}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c52, %c53, %c54, %c55}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c52, %c53, %c54, %c55}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c56, %c57, %c58, %c59}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c56, %c57, %c58, %c59}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c60, %c61, %c62, %c63}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c60, %c61, %c62, %c63}};\n"
        );
    }

    let _ = write!(
        out,
        "    add.u32 %r29, %r29, 1;\n\
         \x20   setp.lt.u32 %p13, %r29, %r28;\n\
         \x20   @!%p13 bra {lbl}_STORE;\n\
         \x20   add.u32 %r_stg_rd, %r_stg_rd, 8192;\n\
         \x20   setp.eq.u32 %p14, %r_stg_rd, 24576;\n\
         \x20   selp.u32 %r_stg_rd, 0, %r_stg_rd, %p14;\n\
         \x20   add.u32 %r_stg_wr, %r_stg_wr, 8192;\n\
         \x20   setp.eq.u32 %p14, %r_stg_wr, 24576;\n\
         \x20   selp.u32 %r_stg_wr, 0, %r_stg_wr, %p14;\n\
         \x20   @!%p12 bra {lbl}_W0;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bra {lbl}_WSYNC;\n\
         {lbl}_W0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_WSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   bra {lbl}_KLOOP;\n\
         \n\
         {lbl}_STORE:\n\
         \x20   shr.u32 %r31, %r8, 2;\n\
         \x20   and.b32 %r32, %r8, 3; shl.b32 %r32, %r32, 1;\n\
         \x20   add.u32 %r33, %r5, %r9; add.u32 %r33, %r33, %r31;\n\
         \x20   add.u32 %r34, %r33, 8;\n\
         \x20   add.u32 %r35, %r33, 16;\n\
         \x20   add.u32 %r36, %r33, 24;\n\
         \x20   add.u32 %r37, %r4, %r10; add.u32 %r37, %r37, %r32;\n\
         \x20   setp.lt.u32 %p6, %r33, %r0;\n\
         \x20   setp.lt.u32 %p7, %r34, %r0;\n\
         \x20   setp.lt.u32 %p8, %r35, %r0;\n\
         \x20   setp.lt.u32 %p9, %r36, %r0;\n\
         \x20   mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0; mov.f32 %sc2, 0.0; mov.f32 %sc3, 0.0;\n\
         \x20   cvt.u64.u32 %rd16, %r33; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd8, %rd16;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd16 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd16 + 32];\n\
         \x20   @%p8 ld.global.nc.f32 %sc2, [%rd16 + 64];\n\
         \x20   @%p9 ld.global.nc.f32 %sc3, [%rd16 + 96];\n\
         \x20   cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, {y_shift};\n\
         \x20   shl.b64 %rd11, %rd10, 3;\n\
         \x20   mul.wide.u32 %rd12, %r33, %r3;\n\
         \x20   cvt.u64.u32 %rd13, %r37;\n\
         \x20   add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, {y_shift};\n\
         \x20   add.u64 %rd12, %rd2, %rd12;\n\
         \x20   add.u64 %rd13, %rd12, %rd11;\n\
         \x20   add.u64 %rd14, %rd13, %rd11;\n\
         \x20   add.u64 %rd15, %rd14, %rd11;\n"
    );

    // Apply per-row eff_scale (`row_scale / 64.0`) to all 64 accumulators!
    for half in 0..2usize {
        let base_c = half * 32;
        for j in 0..4usize {
            let g0 = base_c + j * 4;
            let g1 = base_c + 16 + j * 4;
            let _ = writeln!(
                out,
                "    mul.f32 %c{a0}, %c{a0}, %sc0; mul.f32 %c{a1}, %c{a1}, %sc0; mul.f32 %c{a2}, %c{a2}, %sc1; mul.f32 %c{a3}, %c{a3}, %sc1;\n\
                 \x20   mul.f32 %c{b0}, %c{b0}, %sc2; mul.f32 %c{b1}, %c{b1}, %sc2; mul.f32 %c{b2}, %c{b2}, %sc3; mul.f32 %c{b3}, %c{b3}, %sc3;",
                a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
                b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
            );
        }
    }
    let _ = write!(
        out,
        "    setp.ne.u64 %p15, %rd_svh, 0;\n\
         \x20   @%p15 bra {lbl}_HAD_EPI;\n"
    );
    for half in 0..2usize {
        let base_c = half * 32;
        let base_n = half * 32;
        if f16_out {
            let base_b = half * 64;
            let _ = write!(
                out,
                "    add.u32 %r38, %r37, {n0}; setp.lt.u32 %p2, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n1}; setp.lt.u32 %p3, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n2}; setp.lt.u32 %p4, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n3}; setp.lt.u32 %p5, %r38, %r1;\n\
                 \x20   and.pred %p10, %p6, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c{c1},  %c{c0};  @%p10 st.global.b32 [%rd12 + {b0}], %am0;\n\
                 \x20   and.pred %p10, %p6, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c{c5},  %c{c4};  @%p10 st.global.b32 [%rd12 + {b1}], %am0;\n\
                 \x20   and.pred %p10, %p6, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c{c9},  %c{c8};  @%p10 st.global.b32 [%rd12 + {b2}], %am0;\n\
                 \x20   and.pred %p10, %p6, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c{c13}, %c{c12}; @%p10 st.global.b32 [%rd12 + {b3}], %am0;\n\
                 \x20   and.pred %p10, %p7, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c{c3},  %c{c2};  @%p10 st.global.b32 [%rd13 + {b0}], %am0;\n\
                 \x20   and.pred %p10, %p7, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c{c7},  %c{c6};  @%p10 st.global.b32 [%rd13 + {b1}], %am0;\n\
                 \x20   and.pred %p10, %p7, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c{c11}, %c{c10}; @%p10 st.global.b32 [%rd13 + {b2}], %am0;\n\
                 \x20   and.pred %p10, %p7, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c{c15}, %c{c14}; @%p10 st.global.b32 [%rd13 + {b3}], %am0;\n\
                 \x20   and.pred %p10, %p8, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c{c17}, %c{c16}; @%p10 st.global.b32 [%rd14 + {b0}], %am0;\n\
                 \x20   and.pred %p10, %p8, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c{c21}, %c{c20}; @%p10 st.global.b32 [%rd14 + {b1}], %am0;\n\
                 \x20   and.pred %p10, %p8, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c{c25}, %c{c24}; @%p10 st.global.b32 [%rd14 + {b2}], %am0;\n\
                 \x20   and.pred %p10, %p8, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c{c29}, %c{c28}; @%p10 st.global.b32 [%rd14 + {b3}], %am0;\n\
                 \x20   and.pred %p10, %p9, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c{c19}, %c{c18}; @%p10 st.global.b32 [%rd15 + {b0}], %am0;\n\
                 \x20   and.pred %p10, %p9, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c{c23}, %c{c22}; @%p10 st.global.b32 [%rd15 + {b1}], %am0;\n\
                 \x20   and.pred %p10, %p9, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c{c27}, %c{c26}; @%p10 st.global.b32 [%rd15 + {b2}], %am0;\n\
                 \x20   and.pred %p10, %p9, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c{c31}, %c{c30}; @%p10 st.global.b32 [%rd15 + {b3}], %am0;\n",
                n0 = base_n, n1 = base_n + 8, n2 = base_n + 16, n3 = base_n + 24,
                b0 = base_b, b1 = base_b + 16, b2 = base_b + 32, b3 = base_b + 48,
                c0 = base_c, c1 = base_c + 1, c2 = base_c + 2, c3 = base_c + 3,
                c4 = base_c + 4, c5 = base_c + 5, c6 = base_c + 6, c7 = base_c + 7,
                c8 = base_c + 8, c9 = base_c + 9, c10 = base_c + 10, c11 = base_c + 11,
                c12 = base_c + 12, c13 = base_c + 13, c14 = base_c + 14, c15 = base_c + 15,
                c16 = base_c + 16, c17 = base_c + 17, c18 = base_c + 18, c19 = base_c + 19,
                c20 = base_c + 20, c21 = base_c + 21, c22 = base_c + 22, c23 = base_c + 23,
                c24 = base_c + 24, c25 = base_c + 25, c26 = base_c + 26, c27 = base_c + 27,
                c28 = base_c + 28, c29 = base_c + 29, c30 = base_c + 30, c31 = base_c + 31,
            );
        } else {
            let base_b = half * 128;
            let _ = write!(
                out,
                "    add.u32 %r38, %r37, {n0}; setp.lt.u32 %p2, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n1}; setp.lt.u32 %p3, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n2}; setp.lt.u32 %p4, %r38, %r1;\n\
                 \x20   add.u32 %r38, %r37, {n3}; setp.lt.u32 %p5, %r38, %r1;\n\
                 \x20   and.pred %p10, %p6, %p2; @%p10 st.global.v2.f32 [%rd12 + {b0}], {{%c{c0},  %c{c1}}};\n\
                 \x20   and.pred %p10, %p6, %p3; @%p10 st.global.v2.f32 [%rd12 + {b1}], {{%c{c4},  %c{c5}}};\n\
                 \x20   and.pred %p10, %p6, %p4; @%p10 st.global.v2.f32 [%rd12 + {b2}], {{%c{c8},  %c{c9}}};\n\
                 \x20   and.pred %p10, %p6, %p5; @%p10 st.global.v2.f32 [%rd12 + {b3}], {{%c{c12}, %c{c13}}};\n\
                 \x20   and.pred %p10, %p7, %p2; @%p10 st.global.v2.f32 [%rd13 + {b0}], {{%c{c2},  %c{c3}}};\n\
                 \x20   and.pred %p10, %p7, %p3; @%p10 st.global.v2.f32 [%rd13 + {b1}], {{%c{c6},  %c{c7}}};\n\
                 \x20   and.pred %p10, %p7, %p4; @%p10 st.global.v2.f32 [%rd13 + {b2}], {{%c{c10}, %c{c11}}};\n\
                 \x20   and.pred %p10, %p7, %p5; @%p10 st.global.v2.f32 [%rd13 + {b3}], {{%c{c14}, %c{c15}}};\n\
                 \x20   and.pred %p10, %p8, %p2; @%p10 st.global.v2.f32 [%rd14 + {b0}], {{%c{c16}, %c{c17}}};\n\
                 \x20   and.pred %p10, %p8, %p3; @%p10 st.global.v2.f32 [%rd14 + {b1}], {{%c{c20}, %c{c21}}};\n\
                 \x20   and.pred %p10, %p8, %p4; @%p10 st.global.v2.f32 [%rd14 + {b2}], {{%c{c24}, %c{c25}}};\n\
                 \x20   and.pred %p10, %p8, %p5; @%p10 st.global.v2.f32 [%rd14 + {b3}], {{%c{c28}, %c{c29}}};\n\
                 \x20   and.pred %p10, %p9, %p2; @%p10 st.global.v2.f32 [%rd15 + {b0}], {{%c{c18}, %c{c19}}};\n\
                 \x20   and.pred %p10, %p9, %p3; @%p10 st.global.v2.f32 [%rd15 + {b1}], {{%c{c22}, %c{c23}}};\n\
                 \x20   and.pred %p10, %p9, %p4; @%p10 st.global.v2.f32 [%rd15 + {b2}], {{%c{c26}, %c{c27}}};\n\
                 \x20   and.pred %p10, %p9, %p5; @%p10 st.global.v2.f32 [%rd15 + {b3}], {{%c{c30}, %c{c31}}};\n",
                n0 = base_n, n1 = base_n + 8, n2 = base_n + 16, n3 = base_n + 24,
                b0 = base_b, b1 = base_b + 32, b2 = base_b + 64, b3 = base_b + 96,
                c0 = base_c, c1 = base_c + 1, c2 = base_c + 2, c3 = base_c + 3,
                c4 = base_c + 4, c5 = base_c + 5, c6 = base_c + 6, c7 = base_c + 7,
                c8 = base_c + 8, c9 = base_c + 9, c10 = base_c + 10, c11 = base_c + 11,
                c12 = base_c + 12, c13 = base_c + 13, c14 = base_c + 14, c15 = base_c + 15,
                c16 = base_c + 16, c17 = base_c + 17, c18 = base_c + 18, c19 = base_c + 19,
                c20 = base_c + 20, c21 = base_c + 21, c22 = base_c + 22, c23 = base_c + 23,
                c24 = base_c + 24, c25 = base_c + 25, c26 = base_c + 26, c27 = base_c + 27,
                c28 = base_c + 28, c29 = base_c + 29, c30 = base_c + 30, c31 = base_c + 31,
            );
        }
    }
    let _ = write!(
        out,
        "    bra {lbl}_EXIT;\n\
         \n\
         {lbl}_HAD_EPI:\n\
         \x20   // Lean 4 Theorem 10.4: Zero-extra-SMEM 2-pass fused Had128(mode=1, svh) epilogue!\n\
         \x20   mov.u32 %r_lane, %r8;\n\
         \x20   shl.b32 %r38, %r8, 2; add.u32 %r39, %r4, %r38;\n\
         \x20   cvt.u64.u32 %rd20, %r39; shl.b64 %rd20, %rd20, 1; add.u64 %rd20, %rd_svh, %rd20;\n\
         \x20   ld.global.nc.v2.u32 {{%r40, %r41}}, [%rd20];\n\
         \x20   cvt.u16.u32 %rs0, %r40; shr.u32 %r42, %r40, 16; cvt.u16.u32 %rs1, %r42;\n\
         \x20   cvt.u16.u32 %rs2, %r41; shr.u32 %r43, %r41, 16; cvt.u16.u32 %rs3, %r43;\n\
         \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
         \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
         \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
         \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
         \x20   // Shared store base for this warp's 32x64 tile inside s_mem[0..32768)\n\
         \x20   and.b32 %r44, %r9, 32; add.u32 %r44, %r44, %r31; shl.b32 %r44, %r44, 9;\n\
         \x20   add.u32 %r45, %r10, %r32; shl.b32 %r45, %r45, 2;\n\
         \x20   mov.u32 %r46, s_mem; add.u32 %r46, %r46, %r44; add.u32 %r46, %r46, %r45;\n\
         \x20   // Shared read base for warp w's 8 rows: (w*8)*512 + lane*16\n\
         \x20   shl.b32 %r47, %r7, 12; shl.b32 %r48, %r8, 4;\n\
         \x20   mov.u32 %r49, s_mem; add.u32 %r49, %r49, %r47; add.u32 %r49, %r49, %r48;\n\
         \x20   // Global write base for row (m0 + w*8), col (n0 + lane*4)\n\
         \x20   shl.b32 %r50, %r7, 3; add.u32 %r50, %r5, %r50;\n\
         \x20   bar.sync 0;\n"
    );
    for hm in 0..2usize {
        let m_off = hm * 64;
        let cmp = if hm == 0 { "lt" } else { "ge" };
        let _ = write!(
            out,
            "    setp.{cmp}.u32 %p10, %r7, 4;\n\
             \x20   @!%p10 bra {lbl}_HE_RD{hm};\n"
        );
        for half in 0..2usize {
            let base_c = half * 32;
            let base_b = half * 128;
            let _ = write!(
                out,
                "    st.shared.v2.f32 [%r46 + {b00}], {{%c{c0},  %c{c1}}};  st.shared.v2.f32 [%r46 + {b01}], {{%c{c4},  %c{c5}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b02}], {{%c{c8},  %c{c9}}};  st.shared.v2.f32 [%r46 + {b03}], {{%c{c12}, %c{c13}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b10}], {{%c{c2},  %c{c3}}};  st.shared.v2.f32 [%r46 + {b11}], {{%c{c6},  %c{c7}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b12}], {{%c{c10}, %c{c11}}}; st.shared.v2.f32 [%r46 + {b13}], {{%c{c14}, %c{c15}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b20}], {{%c{c16}, %c{c17}}}; st.shared.v2.f32 [%r46 + {b21}], {{%c{c20}, %c{c21}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b22}], {{%c{c24}, %c{c25}}}; st.shared.v2.f32 [%r46 + {b23}], {{%c{c28}, %c{c29}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b30}], {{%c{c18}, %c{c19}}}; st.shared.v2.f32 [%r46 + {b31}], {{%c{c22}, %c{c23}}};\n\
                 \x20   st.shared.v2.f32 [%r46 + {b32}], {{%c{c26}, %c{c27}}}; st.shared.v2.f32 [%r46 + {b33}], {{%c{c30}, %c{c31}}};\n",
                b00 = base_b,        b01 = base_b + 32,   b02 = base_b + 64,   b03 = base_b + 96,
                b10 = 4096 + base_b, b11 = 4128 + base_b, b12 = 4160 + base_b, b13 = 4192 + base_b,
                b20 = 8192 + base_b, b21 = 8224 + base_b, b22 = 8256 + base_b, b23 = 8288 + base_b,
                b30 = 12288 + base_b, b31 = 12320 + base_b, b32 = 12352 + base_b, b33 = 12384 + base_b,
                c0 = base_c, c1 = base_c + 1, c2 = base_c + 2, c3 = base_c + 3,
                c4 = base_c + 4, c5 = base_c + 5, c6 = base_c + 6, c7 = base_c + 7,
                c8 = base_c + 8, c9 = base_c + 9, c10 = base_c + 10, c11 = base_c + 11,
                c12 = base_c + 12, c13 = base_c + 13, c14 = base_c + 14, c15 = base_c + 15,
                c16 = base_c + 16, c17 = base_c + 17, c18 = base_c + 18, c19 = base_c + 19,
                c20 = base_c + 20, c21 = base_c + 21, c22 = base_c + 22, c23 = base_c + 23,
                c24 = base_c + 24, c25 = base_c + 25, c26 = base_c + 26, c27 = base_c + 27,
                c28 = base_c + 28, c29 = base_c + 29, c30 = base_c + 30, c31 = base_c + 31,
            );
        }
        let had_store = if f16_out {
            "    cvt.rn.f16x2.f32 %am0, %f1, %f0; cvt.rn.f16x2.f32 %am1, %f3, %f2;\n\
             \x20   setp.lt.u32 %p11, %r52, %r0;\n\
             \x20   @%p11 st.global.v2.b32 [%rd21], {%am0, %am1};"
        } else {
            "    setp.lt.u32 %p11, %r52, %r0;\n\
             \x20   @%p11 st.global.v4.f32 [%rd21], {%f0, %f1, %f2, %f3};"
        };
        let _ = write!(
            out,
            "{lbl}_HE_RD{hm}:\n\
             \x20   bar.sync 0;\n\
             \x20   mov.u32 %r51, 0;\n\
             \x20   add.u32 %r52, %r50, {m_off};\n\
             \x20   mov.u32 %r53, %r49;\n\
             \x20   mul.wide.u32 %rd21, %r52, %r3;\n\
             \x20   cvt.u64.u32 %rd22, %r39; add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, {y_shift};\n\
             \x20   add.u64 %rd21, %rd2, %rd21;\n\
             {lbl}_HE_L{hm}:\n\
             \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r53];\n\
             {had}\
             \x20   mul.f32 %f0, %f0, %sv0; mul.f32 %f1, %f1, %sv1;\n\
             \x20   mul.f32 %f2, %f2, %sv2; mul.f32 %f3, %f3, %sv3;\n\
             {had_store}\n\
             \x20   add.u32 %r51, %r51, 1;\n\
             \x20   add.u32 %r52, %r52, 1;\n\
             \x20   add.u32 %r53, %r53, 512;\n\
             \x20   add.u64 %rd21, %rd21, %rd10;\n\
             \x20   setp.lt.u32 %p12, %r51, 8;\n\
             \x20   @%p12 bra {lbl}_HE_L{hm};\n",
            had = HAD128_INLINE_PTX,
        );
        if hm == 0 {
            out.push_str("    bar.sync 0;\n");
        }
    }

    let _ = write!(out, "{lbl}_EXIT:\n    ret;\n}}\n\n");
}

/// 6 & 7. `BM=64, BN=64, BK=64` 8-warp 2-stage `cp.async` FP8 `E4M3->F32` SMEM-dequant routed MoE prefill!
/// Lean 4 Spark Theorem 9.3:
/// - `A` (`[total_rows, K]` E4M3) is loaded via 1 `cp.async.cg.shared.global` 16B per thread into
///   double-buffered `s_A[2 * 4096 B]`.
/// - 8 warps cooperatively decode 16 EXL3 tiles (`4 n_blocks x 4 k_blocks = 2 tiles/warp`) directly
///   into double-buffered `s_B[2 * 4096 B]` (`* 64.0` E4M3), then issue `8` `mma.m16n8k32.f32.e4m3.e4m3.f32`
///   per warp per `K=64` step (`1` `bar.sync 0` per `K=64` -> 4x fewer barriers, 181 TFLOP/s TC!).
/// - Grid = (`(n_blocks + 3) / 4`, `dual ? 2 : 1`, `num_experts`), Block = (`256`, 1, 1). Requires `k_blocks % 4 == 0`.
fn emit_pf_64x64_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_e4m3,\n\
         \x20   .param .u64 p_x1_e4m3,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_e4m3,\n\
         \x20   .param .u64 p_sc,\n\
         \x20   .param .u64 p_y_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_e4m3];\n\
         \x20   ld.param.u64 %rd26, [p_sc];\n\
         \x20   ld.param.u64 %rd2, [p_y_base];"
    };

    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 64 .b8  s_A[8192];
    .shared .align 64 .b8  s_B[8192];
    .reg .pred %p<14>;
    .reg .u32 %r<68>;
    .reg .u32 %r_stg, %r_nxt, %r_sza, %r_sa_st, %r_sb_st0, %r_sb_st1;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .u32 %pf<8>;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %am<8>, %bn<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<4>;
    .reg .f32 %c<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=64)
{load_ptrs}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 2;                      // nb0 = ctaid.x * 4
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4; // K bytes (1 B/elem)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // N * 4 bytes (F32 Y)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;   // X_e4m3 base
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23; // scale base
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;   // Y_f32 base

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31
{setup}
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    // Warp w -> sub_n = w&3 (0..3), sub_k0 = (w>>2)*2 (0 or 2), sub_k1 = sub_k0 + 1 (1 or 3)
    and.b32 %r47, %r5, 3;
    shr.u32 %r48, %r5, 2;
    add.u32 %r14, %r46, %r47;
    setp.lt.u32 %p1, %r6, %r36;
    setp.lt.u32 %p2, %r14, %r1;
    and.pred %p1, %p1, %p2;

    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    shl.b32 %r49, %r48, 1;                     // sub_k0 = 0 or 2
    mad.lo.u32 %r49, %r49, %r1, %r14;          // tile0 = sub_k0 * n_blocks + nb
    mul.wide.u32 %rd5, %r49, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1; // +1 k_block stride
    shl.b64 %rd19, %rd18, 2;                               // +4 k_blocks stride!
    add.u64 %rd6, %rd5, %rd18;                             // tile1 = (sub_k0+1) * n_blocks + nb

    // Swizzled s_B[64x64 B] store offsets for sub_k0 (c16 = 0 or 2) and sub_k1 (c16 = 1 or 3)!
    shr.u32 %r50, %r6, 2;                      // g = 0..7
    and.b32 %r51, %r6, 3;                      // t = 0..3
    shl.b32 %r52, %r47, 4; add.u32 %r52, %r52, %r50; // r = sub_n*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;    // sw_mask = (r>>1)&3
    shl.b32 %r54, %r48, 1;                           // c16_0 = 0 or 2
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r52, 6; add.u32 %r55, %r55, %r56;
    shl.b32 %r57, %r51, 1; add.u32 %r55, %r55, %r57; // + 2*t bytes!
    mov.u32 %r58, s_B;
    add.u32 %r_sb_st0, %r58, %r55;
    add.u32 %r54, %r54, 1;                           // c16_1 = 1 or 3
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r55, %r55, %r56; add.u32 %r55, %r55, %r57;
    add.u32 %r_sb_st1, %r58, %r55;

    // Cooperative cp.async s_A[64x64 B] load: r_a = tid>>2 (0..63), c16 = tid&3 (0..3 -> 16B)
    shr.u32 %r11, %r4, 2;
    and.b32 %r12, %r4, 3;
    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza, 16, 0, %p5;
    sub.u32 %r52, %r40, 1; min.u32 %r52, %r11, %r52;
    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_A;
    add.u32 %r_sa_st, %r58, %r55;
    cvt.u64.u32 %rd9, %r52; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    // ldmatrix.x4 read addresses (warp grid 2x4: wm = (warp>>2)*32, wn = (warp&3)*16)
    shl.b32 %r34, %r48, 5;
    shl.b32 %r35, %r47, 4;
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_A;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_B;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;

    mov.f32 %c0,  0.0; mov.f32 %c1,  0.0; mov.f32 %c2,  0.0; mov.f32 %c3,  0.0;
    mov.f32 %c4,  0.0; mov.f32 %c5,  0.0; mov.f32 %c6,  0.0; mov.f32 %c7,  0.0;
    mov.f32 %c8,  0.0; mov.f32 %c9,  0.0; mov.f32 %c10, 0.0; mov.f32 %c11, 0.0;
    mov.f32 %c12, 0.0; mov.f32 %c13, 0.0; mov.f32 %c14, 0.0; mov.f32 %c15, 0.0;

    shr.u32 %r42, %r0, 2;                      // n_k64 = k_blocks / 4
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    // Prologue: load stage 0 (k=0) into s_A[0..4096) & s_B[0..4096)
    cp.async.cg.shared.global [%r_sa_st], [%rd9], 16, %r_sza;
    cp.async.commit_group;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    @%p1 ld.global.nc.v4.u32 {{%pf4, %pf5, %pf6, %pf7}}, [%rd6];
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
{dec}
    st.shared.u16 [%r_sb_st0 +   0], %eb0;
    st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2;
    st.shared.u16 [%r_sb_st0 + 520], %eb3;
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf4, %pf5, %pf6, %pf7}};
    bar.warp.sync 0xffffffff;
{dec}
    st.shared.u16 [%r_sb_st1 +   0], %eb0;
    st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2;
    st.shared.u16 [%r_sb_st1 + 520], %eb3;
    cp.async.wait_group 0;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg, 0;
    mov.u32 %r_nxt, 4096;

{lbl}_LOOP:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_COMP_ONLY;

    // Issue async A load + global trellis prefetch for NEXT k64 into stage `%r_nxt`!
    add.u64 %rd9, %rd9, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt;
    cp.async.cg.shared.global [%r_ca], [%rd9], 16, %r_sza;
    cp.async.commit_group;
    add.u64 %rd5, %rd5, %rd19;
    add.u64 %rd6, %rd6, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    @%p1 ld.global.nc.v4.u32 {{%pf4, %pf5, %pf6, %pf7}}, [%rd6];

    // Compute CURRENT stage `%r_stg` (8 mma.m16n8k32 = 16 FP16-equiv MMAs!) while next prefetch flies!
    add.u32 %r_ca, %r_sa_rd0, %r_stg;
    add.u32 %r_cb, %r_sb_rd0, %r_stg;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

    add.u32 %r_ca, %r_sa_rd1, %r_stg;
    add.u32 %r_cb, %r_sb_rd1, %r_stg;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

    // Decode next B into stage `%r_nxt` (completely disjoint from `%r_stg`!), then ONE bar.sync 0!
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
{dec}
    add.u32 %r_cb, %r_sb_st0, %r_nxt;
    st.shared.u16 [%r_cb +   0], %eb0;
    st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2;
    st.shared.u16 [%r_cb + 520], %eb3;
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf4, %pf5, %pf6, %pf7}};
    bar.warp.sync 0xffffffff;
{dec}
    add.u32 %r_cb, %r_sb_st1, %r_nxt;
    st.shared.u16 [%r_cb +   0], %eb0;
    st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2;
    st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    bar.sync 0;
    xor.b32 %r_stg, %r_stg, 4096;
    xor.b32 %r_nxt, %r_nxt, 4096;
    bra {lbl}_LOOP;

{lbl}_COMP_ONLY:
    add.u32 %r_ca, %r_sa_rd0, %r_stg;
    add.u32 %r_cb, %r_sb_rd0, %r_stg;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

    add.u32 %r_ca, %r_sa_rd1, %r_stg;
    add.u32 %r_cb, %r_sb_rd1, %r_stg;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

{lbl}_STORE:
    shl.b32 %r43, %r1, 4;
    shl.b32 %r49, %r46, 4;
    add.u32 %r33, %r34, %r50;
    add.u32 %r52, %r33, 8;
    add.u32 %r53, %r33, 16;
    add.u32 %r54, %r33, 24;
    shl.b32 %r55, %r51, 1;
    add.u32 %r37, %r49, %r35; add.u32 %r37, %r37, %r55;
    add.u32 %r38, %r37, 8;

    setp.lt.u32 %p2, %r37, %r43;
    setp.lt.u32 %p3, %r38, %r43;
    setp.lt.u32 %p6, %r33, %r40;
    setp.lt.u32 %p7, %r52, %r40;
    setp.lt.u32 %p8, %r53, %r40;
    setp.lt.u32 %p9, %r54, %r40;

    mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0; mov.f32 %sc2, 0.0; mov.f32 %sc3, 0.0;
    cvt.u64.u32 %rd27, %r33; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd26, %rd27;
    @%p6 ld.global.nc.f32 %sc0, [%rd27 +  0];
    @%p7 ld.global.nc.f32 %sc1, [%rd27 + 32];
    @%p8 ld.global.nc.f32 %sc2, [%rd27 + 64];
    @%p9 ld.global.nc.f32 %sc3, [%rd27 + 96];

    mul.f32 %c0,  %c0,  %sc0; mul.f32 %c1,  %c1,  %sc0; mul.f32 %c4,  %c4,  %sc0; mul.f32 %c5,  %c5,  %sc0;
    mul.f32 %c2,  %c2,  %sc1; mul.f32 %c3,  %c3,  %sc1; mul.f32 %c6,  %c6,  %sc1; mul.f32 %c7,  %c7,  %sc1;
    mul.f32 %c8,  %c8,  %sc2; mul.f32 %c9,  %c9,  %sc2; mul.f32 %c12, %c12, %sc2; mul.f32 %c13, %c13, %sc2;
    mul.f32 %c10, %c10, %sc3; mul.f32 %c11, %c11, %sc3; mul.f32 %c14, %c14, %sc3; mul.f32 %c15, %c15, %sc3;

    shl.b64 %rd11, %rd17, 3;
    cvt.u64.u32 %rd12, %r33; mul.lo.u64 %rd12, %rd12, %rd17;
    cvt.u64.u32 %rd13, %r37; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13; add.u64 %rd12, %rd2, %rd12;
    add.u64 %rd13, %rd12, %rd11;
    add.u64 %rd14, %rd13, %rd11;
    add.u64 %rd15, %rd14, %rd11;

    and.pred %p10, %p6, %p2; @%p10 st.global.v2.f32 [%rd12 +  0], {{%c0,  %c1}};
    and.pred %p10, %p6, %p3; @%p10 st.global.v2.f32 [%rd12 + 32], {{%c4,  %c5}};
    and.pred %p10, %p7, %p2; @%p10 st.global.v2.f32 [%rd13 +  0], {{%c2,  %c3}};
    and.pred %p10, %p7, %p3; @%p10 st.global.v2.f32 [%rd13 + 32], {{%c6,  %c7}};
    and.pred %p10, %p8, %p2; @%p10 st.global.v2.f32 [%rd14 +  0], {{%c8,  %c9}};
    and.pred %p10, %p8, %p3; @%p10 st.global.v2.f32 [%rd14 + 32], {{%c12, %c13}};
    and.pred %p10, %p9, %p2; @%p10 st.global.v2.f32 [%rd15 +  0], {{%c10, %c11}};
    and.pred %p10, %p9, %p3; @%p10 st.global.v2.f32 [%rd15 + 32], {{%c14, %c15}};

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
        setup = FP8_HALFINT_SETUP_PTX,
        dec = FP8_HALFINT_DECODE8_E4M3_PTX,
    );
}

/// Shared inline 128-element Hadamard butterfly on `(%f0, %f1, %f2, %f3)` using lane `%r_lane` (`0..31`)
/// and temps `%f8..%f15`, `%r_tmp`, `%p_neg`. Leaves normalized `H_128(f) / sqrt(128)` in `%f0..%f3`.
const HAD128_INLINE_PTX: &str = r#"
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane, 1; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane, 2; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane, 4; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane, 8; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane, 16; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
"#;

/// 8 & 9. Fused `Had128(x * suh)` + row-wise dynamic E4M3 quantization (`K <= 8192`, `16 KiB` SMEM)!
/// Eliminates intermediate `d_rot_a` F32 write + 2x F32 reads completely (Lean 4 Theorem 9.6).
/// - Ungrouped: `grid = (batch_m, 1, 1)`, `block = 256`
/// - Grouped (`wo_a`): `grid = (batch_m, o_groups, 1)`, `block = 256`, reads `[m, g, slice_in]` -> writes `[g, m, slice_in]` E4M3!
fn emit_had128_to_e4m3(out: &mut String, entry: &str, lbl: &str, grouped: bool, f16_in: bool) {
    let in_shift = if f16_in { 1 } else { 2 };
    let load_in = if f16_in {
        "    ld.global.nc.v2.u32 {%r_s0, %r_s1}, [%rd5];\n\
         \x20   cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;\n\
         \x20   cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;\n\
         \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0;\n\
         \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;\n\
         \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2;\n\
         \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;"
    } else {
        "    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];"
    };
    let params = if grouped {
        "    .param .u64 p_in,\n\
         \x20   .param .u64 p_out_e4m3,\n\
         \x20   .param .u64 p_out_scale,\n\
         \x20   .param .u64 p_suh_all,\n\
         \x20   .param .u32 p_o_groups,\n\
         \x20   .param .u32 p_chunks,\n\
         \x20   .param .u32 p_batch_m,\n\
         \x20   .param .f32 p_w_inv_scale"
    } else {
        "    .param .u64 p_in,\n\
         \x20   .param .u64 p_out_e4m3,\n\
         \x20   .param .u64 p_out_scale,\n\
         \x20   .param .u64 p_suh,\n\
         \x20   .param .u32 p_chunks,\n\
         \x20   .param .u32 p_batch_m,\n\
         \x20   .param .f32 p_w_inv_scale"
    };
    let row_setup = if grouped {
        "    ld.param.u32 %r_og, [p_o_groups];\n\
         \x20   mov.u32 %r_g, %ctaid.y;\n\
         \x20   mad.lo.u32 %r_src_row, %r_row, %r_og, %r_g;  // m * G + g\n\
         \x20   mad.lo.u32 %r_dst_row, %r_g, %r_m, %r_row;   // g * M + m\n\
         \x20   mul.wide.u32 %rd3, %r_g, %r_k; shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd_suh, %rd3; mov.u64 %rd_suh, %rd3;"
    } else {
        "    mov.u32 %r_src_row, %r_row;\n\
         \x20   mov.u32 %r_dst_row, %r_row;"
    };
    let smem_elems = if grouped { 4096usize } else { 8192usize };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u16 s_row[{smem_elems}];
    .shared .align 16 .f32 s_wmax[8];
    .reg .pred %p<4>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_row, %r_g, %r_og, %r_chunks, %r_m, %r_k;
    .reg .u32 %r_src_row, %r_dst_row, %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_in, %rd_out, %rd_sc, %rd_suh, %rd3, %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %f_max, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u64 %rd_in,  [p_in];
    ld.param.u64 %rd_out, [p_out_e4m3];
    ld.param.u64 %rd_sc,  [p_out_scale];
    ld.param.u64 %rd_suh, [{suh_param}];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.u32 %r_m, [p_batch_m];
    ld.param.f32 %f_wi, [p_w_inv_scale];

    mov.u32 %r_row, %ctaid.x;
    setp.ge.u32 %p0, %r_row, %r_m;
    @%p0 bra {lbl}_EX;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;          // K = chunks * 128
{row_setup}
    mul.wide.u32 %rd4, %r_src_row, %r_k; shl.b64 %rd4, %rd4, {in_shift}; add.u64 %rd_in, %rd_in, %rd4;
    mul.wide.u32 %rd5, %r_dst_row, %r_k; add.u64 %rd_out, %rd_out, %rd5;

    mov.f32 %f_max, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_RED;
{lbl}_P1:
    shl.b32 %r_col, %r_ch, 7;
    shl.b32 %r_tmp, %r_lane, 2;
    add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, {in_shift}; add.u64 %rd5, %rd_in, %rd5;
    shl.b64 %rd6, %rd4, 1; add.u64 %rd6, %rd_suh, %rd6;
{load_in}
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd6];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2;
    max.f32 %f_max, %f_max, %f0;
    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra {lbl}_P1;

{lbl}_RED:
    shfl.sync.bfly.b32 %f16, %f_max, 16, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  8, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  4, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  2, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  1, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    mov.u32 %r_sm, s_wmax; shl.b32 %r_tmp, %r_warp, 2; add.u32 %r_sm, %r_sm, %r_tmp;
    @%p2 st.shared.f32 [%r_sm], %f_max;
    bar.sync 0;

    mov.u32 %r_sm, s_wmax;
    ld.shared.f32 %f_wm, [%r_sm +  0];
    ld.shared.f32 %f16,  [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;

    mul.f32 %f_sc, %f_wm, 0f3b800000;
    max.f32 %f_sc, %f_sc, 0f358637bd;
    rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    cvt.u64.u32 %rd6, %r_dst_row; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd_sc, %rd6;
    @%p2 st.global.f32 [%rd6], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_EX;
{lbl}_P2:
    shl.b32 %r_col, %r_ch, 7;
    shl.b32 %r_tmp, %r_lane, 2;
    add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc;
    mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_out, %rd4;
    st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra {lbl}_P2;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        smem_elems = smem_elems,
        suh_param = if grouped { "p_suh_all" } else { "p_suh" },
        row_setup = row_setup,
        lbl = lbl,
        had = HAD128_INLINE_PTX,
    );
}

/// 10 & 10b. Fused `dsv41_prefill_gather_pre2_e4m3` (F32) & `dsv41_prefill_gather_pre2_e4m3_bf16` (BF16):
/// gathers `d_x[tok_m]` ONCE, runs BOTH `Had128(x * w1_suh)` & `Had128(x * w3_suh)` into `20 KiB` FP16 SMEM,
/// writes `out1_e4m3` & `out2_e4m3` + scales directly! (`dim <= 5120`, Theorems 9.6 & 14.3).
/// Grid = (`max_run_m`, `num_sub`, 1), Block = (`256`, 1, 1).
fn emit_prefill_gather_pre2_e4m3(out: &mut String, entry: &str, lbl: &str, in_fmt: u8) {
    let in_shift = if in_fmt == 0 { 2 } else { 1 };
    let load_x = match in_fmt {
        1 => {
            "    ld.global.nc.v2.u32 {%r_s0, %r_s1}, [%rd5];\n\
             \x20   shl.b32 %r_s2, %r_s0, 16; mov.b32 %x0, %r_s2;\n\
             \x20   and.b32 %r_s2, %r_s0, 0xFFFF0000; mov.b32 %x1, %r_s2;\n\
             \x20   shl.b32 %r_s2, %r_s1, 16; mov.b32 %x2, %r_s2;\n\
             \x20   and.b32 %r_s2, %r_s1, 0xFFFF0000; mov.b32 %x3, %r_s2;"
        }
        2 => {
            "    ld.global.nc.v2.u32 {%r_s0, %r_s1}, [%rd5];\n\
             \x20   cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;\n\
             \x20   cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %x0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %x1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %x2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %x3, %h3;"
        }
        _ => "    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%rd5];",
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_tok_idx,
    .param .u64 p_out1_e4m3,
    .param .u64 p_out2_e4m3,
    .param .u64 p_sc1,
    .param .u64 p_sc2,
    .param .u32 p_chunks,
    .param .f32 p_w_inv_scale
)
{{
    .shared .align 16 .u16 s_r1[5120];
    .shared .align 16 .u16 s_r2[5120];
    .shared .align 16 .f32 s_wm1[8];
    .shared .align 16 .f32 s_wm2[8];
    .reg .pred %p<4>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_tok, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_desc, %rd_in, %rd_tok, %rd_o1, %rd_o2, %rd_sc1, %rd_sc2, %rd_su1, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %x<4>, %fm1, %fm2, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u64 %rd_desc, [p_desc];
    // Wave J-N3 (Lean 4 Spark Theorem 33.2): Grid = (num_sub, max_run_m, 1) so all experts advance
    // across `tok_m` in lockstep, keeping the `d_x` working set inside GB10's 24 MiB L2 cache!
    mov.u32 %r_e, %ctaid.x;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.y;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm;
    @%p0 bra {lbl}_EX;

    ld.param.u64 %rd_in,  [p_in];
    ld.param.u64 %rd_tok, [p_tok_idx];
    ld.param.u64 %rd_o1,  [p_out1_e4m3];
    ld.param.u64 %rd_o2,  [p_out2_e4m3];
    ld.param.u64 %rd_sc1, [p_sc1];
    ld.param.u64 %rd_sc2, [p_sc2];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.f32 %f_wi, [p_w_inv_scale];
    ld.global.nc.u64 %rd_su1, [%rd_desc +  8];
    ld.global.nc.u64 %rd_su2, [%rd_desc + 32];
    ld.global.nc.u32 %r_roff, [%rd_desc + 84];

    add.u32 %r_drow, %r_roff, %r_ai;
    cvt.u64.u32 %rd4, %r_drow; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_tok, %rd4;
    ld.global.nc.u32 %r_tok, [%rd4];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;

    mul.wide.u32 %rd4, %r_tok, %r_k; shl.b64 %rd4, %rd4, {in_shift}; add.u64 %rd_in, %rd_in, %rd4;
    mul.wide.u32 %rd5, %r_drow, %r_k; add.u64 %rd_o1, %rd_o1, %rd5; add.u64 %rd_o2, %rd_o2, %rd5;

    mov.f32 %fm1, 0.0; mov.f32 %fm2, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_RED;
{lbl}_P1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, {in_shift}; add.u64 %rd5, %rd_in, %rd5;
    shl.b64 %rd6, %rd4, 1;
{load_x}

    // w1_suh -> s_r1
    add.u64 %rd5, %rd_su1, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_r1; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %fm1, %fm1, %f0;

    // w3_suh -> s_r2
    add.u64 %rd5, %rd_su2, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_r2; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %fm2, %fm2, %f0;

    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra {lbl}_P1;

{lbl}_RED:
    shfl.sync.bfly.b32 %f16, %fm1, 16, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  8, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  4, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  2, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  1, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm2, 16, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  8, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  4, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  2, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  1, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    shl.b32 %r_tmp, %r_warp, 2;
    mov.u32 %r_sm, s_wm1; add.u32 %r_sm, %r_sm, %r_tmp; @%p2 st.shared.f32 [%r_sm], %fm1;
    mov.u32 %r_sm, s_wm2; add.u32 %r_sm, %r_sm, %r_tmp; @%p2 st.shared.f32 [%r_sm], %fm2;
    bar.sync 0;

    // Reduce s_wm1 & quantize out1_e4m3
    mov.u32 %r_sm, s_wm1;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    cvt.u64.u32 %rd6, %r_drow; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd_sc1, %rd6;
    @%p2 st.global.f32 [%rd5], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_R2;
{lbl}_W1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_r1; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_o1, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra {lbl}_W1;

{lbl}_R2:
    mov.u32 %r_sm, s_wm2;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    add.u64 %rd5, %rd_sc2, %rd6;
    @%p2 st.global.f32 [%rd5], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_EX;
{lbl}_W2:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_r2; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_o2, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra {lbl}_W2;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        in_shift = in_shift,
        load_x = load_x,
        had = HAD128_INLINE_PTX,
    );
}

/// 10d. Wave J-P1 (Lean 4 Spark Theorem 35.1): Token-centric `dsv41_prefill_tok_pre2_e4m3_f16`:
/// 1 CTA per token (`grid = (c, 1, 1)`, `block = (256, 1, 1)`), loads `d_x_chunk[t]` ONCE into
/// `s_x[5120 u16]` (`10,240 B`), reuses `s_r[5120 u16]` (`10,240 B`) across `suh1` then `suh2`
/// for all `k_top = 6` routed experts (`20,512 B` SMEM -> 4 CTAs/SM!).
/// Eliminates 5/6 redundant `d_x_chunk` DRAM reads (`-16.78 GB` / `-70.5 ms` on 8K prefill!),
/// `0-ULP` bit-exact with `dsv41_prefill_gather_pre2_e4m3_f16`!
fn emit_prefill_tok_pre2_e4m3_f16(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_prefill_tok_pre2_e4m3_f16(
    .param .u64 p_desc,
    .param .u64 p_tok_map,
    .param .u64 p_in,
    .param .u64 p_out1_e4m3,
    .param .u64 p_out2_e4m3,
    .param .u64 p_sc1,
    .param .u64 p_sc2,
    .param .u32 p_chunks,
    .param .u32 p_k_top,
    .param .f32 p_w_inv_scale
)
{{
    .shared .align 16 .u16 s_x[5120];
    .shared .align 16 .u16 s_r[5120];
    .shared .align 16 .f32 s_wm[8];
    .reg .pred %p<4>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_tok, %r_chunks, %r_ktop, %r_k, %r_rk, %r_ent, %r_drow, %r_di, %r_pass;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_desc, %rd_tmap, %rd_in, %rd_o1b, %rd_o2b, %rd_sc1b, %rd_sc2b;
    .reg .u64 %rd_de, %rd_su1, %rd_su2, %rd_su, %rd_o, %rd_sc, %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %x<4>, %fm, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u64 %rd_desc, [p_desc];
    ld.param.u64 %rd_tmap, [p_tok_map];
    ld.param.u64 %rd_in,   [p_in];
    ld.param.u64 %rd_o1b,  [p_out1_e4m3];
    ld.param.u64 %rd_o2b,  [p_out2_e4m3];
    ld.param.u64 %rd_sc1b, [p_sc1];
    ld.param.u64 %rd_sc2b, [p_sc2];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.u32 %r_ktop,   [p_k_top];
    ld.param.f32 %f_wi,     [p_w_inv_scale];

    mov.u32 %r_tok, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;

    // 1. Load d_x[tok, 0..dim] FP16 ONCE into s_x[0..dim]
    mul.wide.u32 %rd4, %r_tok, %r_k; shl.b64 %rd4, %rd4, 1; add.u64 %rd_in, %rd_in, %rd4;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_TP8H_XSYNC;
L_TP8H_LDX:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, 1; add.u64 %rd5, %rd_in, %rd5;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    mov.u32 %r_sm, s_x; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%r_s0, %r_s1}};
    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra L_TP8H_LDX;

L_TP8H_XSYNC:
    bar.sync 0;

    // 2. Process all k_top routed experts for this token reusing s_x from SMEM (0 extra d_x DRAM!)
    mov.u32 %r_rk, 0;
L_TP8H_RK:
    setp.ge.u32 %p0, %r_rk, %r_ktop;
    @%p0 bra L_TP8H_EX;

    mad.lo.u32 %r_tmp, %r_tok, %r_ktop, %r_rk;
    cvt.u64.u32 %rd4, %r_tmp; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_tmap, %rd4;
    ld.global.nc.u32 %r_ent, [%rd4];
    setp.eq.u32 %p0, %r_ent, 0xFFFFFFFF;
    @%p0 bra L_TP8H_RKNXT;

    and.b32 %r_drow, %r_ent, 0xFFFF;
    shr.u32 %r_di, %r_ent, 16;
    cvt.u64.u32 %rd4, %r_di; shl.b64 %rd4, %rd4, 7; add.u64 %rd_de, %rd_desc, %rd4;
    ld.global.nc.u64 %rd_su1, [%rd_de +  8];
    ld.global.nc.u64 %rd_su2, [%rd_de + 32];

    mov.u32 %r_pass, 0;
L_TP8H_PASS:
    setp.eq.u32 %p0, %r_pass, 0;
    selp.u64 %rd_su, %rd_su1, %rd_su2, %p0;
    mul.wide.u32 %rd5, %r_drow, %r_k;
    selp.u64 %rd_o, %rd_o1b, %rd_o2b, %p0; add.u64 %rd_o, %rd_o, %rd5;
    cvt.u64.u32 %rd6, %r_drow; shl.b64 %rd6, %rd6, 2;
    selp.u64 %rd_sc, %rd_sc1b, %rd_sc2b, %p0; add.u64 %rd_sc, %rd_sc, %rd6;

    mov.f32 %fm, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_TP8H_RED;
L_TP8H_P1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    shl.b32 %r_tmp, %r_col, 1;
    mov.u32 %r_sm, s_x; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%r_s0, %r_s1}}, [%r_sm];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %x0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %x1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %x2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %x3, %h3;

    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd6, %rd4, 1; add.u64 %rd5, %rd_su, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_r; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %fm, %fm, %f0;

    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra L_TP8H_P1;

L_TP8H_RED:
    shfl.sync.bfly.b32 %f16, %fm, 16, 0x1f, 0xffffffff; max.f32 %fm, %fm, %f16;
    shfl.sync.bfly.b32 %f16, %fm,  8, 0x1f, 0xffffffff; max.f32 %fm, %fm, %f16;
    shfl.sync.bfly.b32 %f16, %fm,  4, 0x1f, 0xffffffff; max.f32 %fm, %fm, %f16;
    shfl.sync.bfly.b32 %f16, %fm,  2, 0x1f, 0xffffffff; max.f32 %fm, %fm, %f16;
    shfl.sync.bfly.b32 %f16, %fm,  1, 0x1f, 0xffffffff; max.f32 %fm, %fm, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    shl.b32 %r_tmp, %r_warp, 2;
    mov.u32 %r_sm, s_wm; add.u32 %r_sm, %r_sm, %r_tmp; @%p2 st.shared.f32 [%r_sm], %fm;
    bar.sync 0;

    mov.u32 %r_sm, s_wm;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    @%p2 st.global.f32 [%rd_sc], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_TP8H_PDONE;
L_TP8H_W:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_r; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_o, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra L_TP8H_W;

L_TP8H_PDONE:
    bar.sync 0;
    add.u32 %r_pass, %r_pass, 1;
    setp.lt.u32 %p0, %r_pass, 2;
    @%p0 bra L_TP8H_PASS;

L_TP8H_RKNXT:
    add.u32 %r_rk, %r_rk, 1;
    bra L_TP8H_RK;

L_TP8H_EX:
    ret;
}}

"#,
        had = HAD128_INLINE_PTX,
    );
}

/// 10c. Wave D2c (Lean 4 Theorem 14.3): Fused dense shared-expert FP16 `gate + up` -> clamped SwiGLU * `w2.suh`
/// -> Had128 -> rowwise E4M3 (`out_e4m3`, `out_scale`) in ONE pass! Eliminates 6.5 GB DRAM on 4K prefill!
/// Grid = (`batch_m`, 1, 1), Block = (`256`, 1, 1). Requires `K <= 4096` and `K % 128 == 0`.
fn emit_swiglu_had128_to_e4m3_f16(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_swiglu_had128_to_e4m3_f16(
    .param .u64 p_gate_f16,
    .param .u64 p_up_f16,
    .param .u64 p_out_e4m3,
    .param .u64 p_out_sc,
    .param .u64 p_suh,
    .param .u32 p_chunks,
    .param .u32 p_batch_m,
    .param .f32 p_limit,
    .param .f32 p_w_inv_scale
)
{{
    .shared .align 16 .u16 s_row[4096];
    .shared .align 16 .f32 s_wmax[8];
    .reg .pred %p<4>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_row, %r_m, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_g, %rd_u, %rd_out, %rd_sc, %rd_suh, %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1, %f_max, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u64 %rd_g,   [p_gate_f16];
    ld.param.u64 %rd_u,   [p_up_f16];
    ld.param.u64 %rd_out, [p_out_e4m3];
    ld.param.u64 %rd_sc,  [p_out_sc];
    ld.param.u64 %rd_suh, [p_suh];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.u32 %r_m,    [p_batch_m];
    ld.param.f32 %lim,    [p_limit]; neg.f32 %nlim, %lim;
    ld.param.f32 %f_wi,   [p_w_inv_scale];

    mov.u32 %r_row, %ctaid.x;
    setp.ge.u32 %p0, %r_row, %r_m;
    @%p0 bra L_SWH8_EX;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;

    mul.wide.u32 %rd4, %r_row, %r_k;
    shl.b64 %rd5, %rd4, 1; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    add.u64 %rd_out, %rd_out, %rd4;

    mov.f32 %f_max, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_SWH8_RED;
L_SWH8_P1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd6, %rd4, 1;

    add.u64 %rd5, %rd_g, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %g0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %g1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %g2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %g3, %h3;

    add.u64 %rd5, %rd_u, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %u0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %u1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %u2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %u3, %h3;

    add.u64 %rd5, %rd_suh, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    min.f32 %g0, %g0, %lim; min.f32 %u0, %u0, %lim; max.f32 %u0, %u0, %nlim;
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f0, %g0, %t1; mul.f32 %f0, %f0, %u0; mul.f32 %f0, %f0, %f4;

    min.f32 %g1, %g1, %lim; min.f32 %u1, %u1, %lim; max.f32 %u1, %u1, %nlim;
    mul.f32 %t0, %g1, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f1, %g1, %t1; mul.f32 %f1, %f1, %u1; mul.f32 %f1, %f1, %f5;

    min.f32 %g2, %g2, %lim; min.f32 %u2, %u2, %lim; max.f32 %u2, %u2, %nlim;
    mul.f32 %t0, %g2, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f2, %g2, %t1; mul.f32 %f2, %f2, %u2; mul.f32 %f2, %f2, %f6;

    min.f32 %g3, %g3, %lim; min.f32 %u3, %u3, %lim; max.f32 %u3, %u3, %nlim;
    mul.f32 %t0, %g3, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f3, %g3, %t1; mul.f32 %f3, %f3, %u3; mul.f32 %f3, %f3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %f_max, %f_max, %f0;
    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra L_SWH8_P1;

L_SWH8_RED:
    shfl.sync.bfly.b32 %f16, %f_max, 16, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  8, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  4, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  2, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  1, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    mov.u32 %r_sm, s_wmax; shl.b32 %r_tmp, %r_warp, 2; add.u32 %r_sm, %r_sm, %r_tmp;
    @%p2 st.shared.f32 [%r_sm], %f_max;
    bar.sync 0;

    mov.u32 %r_sm, s_wmax;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    cvt.u64.u32 %rd6, %r_row; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd_sc, %rd6;
    @%p2 st.global.f32 [%rd6], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_SWH8_EX;
L_SWH8_P2:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_out, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra L_SWH8_P2;

L_SWH8_EX:
    ret;
}}

"#,
        had = HAD128_INLINE_PTX,
    );
}

/// 11. Fused `dsv41_post_swiglu_pre_e4m3_grouped`: reads `gate_rot` & `up_rot`, runs post-Had128,
/// clamped SwiGLU, pre-Had128(`w2_suh`) into `8 KiB` FP16 SMEM, writes `w2_in_e4m3` + `sc_w2` directly!
/// Grid = (`max_run_m`, `num_sub`, 1), Block = (`256`, 1, 1). Requires `inter <= 4096`.
/// 12 & 12b. `dsv41_post_swiglu_pre_e4m3_grouped` (F32 input) and
/// `dsv41_post_swiglu_pre_e4m3_bf16_grouped` (BF16 input, Wave D1: -50% DRAM!).
fn emit_post_swiglu_pre_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, bf16_in: bool) {
    let row_shift = if bf16_in { 1 } else { 2 };
    let load_gate = if bf16_in {
        "    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v2.u32 {%r_s0, %r_s1}, [%rd4];\n\
         \x20   shl.b32 %r_s2, %r_s0, 16; mov.b32 %f0, %r_s2;\n\
         \x20   and.b32 %r_s2, %r_s0, 0xFFFF0000; mov.b32 %f1, %r_s2;\n\
         \x20   shl.b32 %r_s2, %r_s1, 16; mov.b32 %f2, %r_s2;\n\
         \x20   and.b32 %r_s2, %r_s1, 0xFFFF0000; mov.b32 %f3, %r_s2;"
    } else {
        "    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];"
    };
    let load_up = if bf16_in {
        "    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v2.u32 {%r_s0, %r_s1}, [%rd4];\n\
         \x20   shl.b32 %r_s2, %r_s0, 16; mov.b32 %f0, %r_s2;\n\
         \x20   and.b32 %r_s2, %r_s0, 0xFFFF0000; mov.b32 %f1, %r_s2;\n\
         \x20   shl.b32 %r_s2, %r_s1, 16; mov.b32 %f2, %r_s2;\n\
         \x20   and.b32 %r_s2, %r_s1, 0xFFFF0000; mov.b32 %f3, %r_s2;"
    } else {
        "    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_desc,
    .param .u64 p_gate_rot,
    .param .u64 p_up_rot,
    .param .u64 p_out_e4m3,
    .param .u64 p_out_sc,
    .param .u32 p_chunks,
    .param .f32 p_limit,
    .param .f32 p_w_inv_scale
)
{{
    .shared .align 16 .u16 s_row[4096];
    .shared .align 16 .f32 s_wmax[8];
    .reg .pred %p<4>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_desc, %rd_g, %rd_u, %rd_out, %rd_sc, %rd_sv1, %rd_sv3, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1, %f_max, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u64 %rd_desc, [p_desc];
    mov.u32 %r_e, %ctaid.y;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.x;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm;
    @%p0 bra {lbl}_EX;

    ld.param.u64 %rd_g,   [p_gate_rot];
    ld.param.u64 %rd_u,   [p_up_rot];
    ld.param.u64 %rd_out, [p_out_e4m3];
    ld.param.u64 %rd_sc,  [p_out_sc];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.f32 %lim,  [p_limit]; neg.f32 %nlim, %lim;
    ld.param.f32 %f_wi, [p_w_inv_scale];
    ld.global.nc.u64 %rd_sv1, [%rd_desc + 16];
    ld.global.nc.u64 %rd_sv3, [%rd_desc + 40];
    ld.global.nc.u64 %rd_su2, [%rd_desc + 56];
    ld.global.nc.u32 %r_roff, [%rd_desc + 84];

    add.u32 %r_drow, %r_roff, %r_ai;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;

    mul.wide.u32 %rd4, %r_drow, %r_k;
    shl.b64 %rd5, %rd4, {row_shift}; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    add.u64 %rd_out, %rd_out, %rd4;

    mov.f32 %f_max, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_RED;
{lbl}_P1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, {row_shift}; shl.b64 %rd6, %rd4, 1;

    // 1. Post-Had128(gate) * svh1
{load_gate}
    add.u64 %rd4, %rd_sv1, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %g0, %f0, %f4; mul.f32 %g1, %f1, %f5; mul.f32 %g2, %f2, %f6; mul.f32 %g3, %f3, %f7;

    // 2. Post-Had128(up) * svh3
{load_up}
    add.u64 %rd4, %rd_sv3, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %u0, %f0, %f4; mul.f32 %u1, %f1, %f5; mul.f32 %u2, %f2, %f6; mul.f32 %u3, %f3, %f7;

    // 3. Clamped SwiGLU * w2_suh -> Pre-Had128 -> s_row
    add.u64 %rd4, %rd_su2, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    min.f32 %g0, %g0, %lim; min.f32 %u0, %u0, %lim; max.f32 %u0, %u0, %nlim;
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f0, %g0, %t1; mul.f32 %f0, %f0, %u0; mul.f32 %f0, %f0, %f4;

    min.f32 %g1, %g1, %lim; min.f32 %u1, %u1, %lim; max.f32 %u1, %u1, %nlim;
    mul.f32 %t0, %g1, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f1, %g1, %t1; mul.f32 %f1, %f1, %u1; mul.f32 %f1, %f1, %f5;

    min.f32 %g2, %g2, %lim; min.f32 %u2, %u2, %lim; max.f32 %u2, %u2, %nlim;
    mul.f32 %t0, %g2, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f2, %g2, %t1; mul.f32 %f2, %f2, %u2; mul.f32 %f2, %f2, %f6;

    min.f32 %g3, %g3, %lim; min.f32 %u3, %u3, %lim; max.f32 %u3, %u3, %nlim;
    mul.f32 %t0, %g3, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f3, %g3, %t1; mul.f32 %f3, %f3, %u3; mul.f32 %f3, %f3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %f_max, %f_max, %f0;

    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra {lbl}_P1;

{lbl}_RED:
    shfl.sync.bfly.b32 %f16, %f_max, 16, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  8, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  4, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  2, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    shfl.sync.bfly.b32 %f16, %f_max,  1, 0x1f, 0xffffffff; max.f32 %f_max, %f_max, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    mov.u32 %r_sm, s_wmax; shl.b32 %r_tmp, %r_warp, 2; add.u32 %r_sm, %r_sm, %r_tmp;
    @%p2 st.shared.f32 [%r_sm], %f_max;
    bar.sync 0;

    mov.u32 %r_sm, s_wmax;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    cvt.u64.u32 %rd6, %r_drow; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd_sc, %rd6;
    @%p2 st.global.f32 [%rd6], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_EX;
{lbl}_P2:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_row; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_out, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra {lbl}_P2;

{lbl}_EX:
    ret;
}}

"#,
        had = HAD128_INLINE_PTX,
    );
}

/// 13 & 14. `BM=64, BN=128, BK=64`, 3-stage `cp.async`, `2x4` warp grid FP8 `E4M3->F32` TC GEMM
/// with single-pass zero-extra-SMEM fused `Had128(d_svh)` epilogue (`36,864 B` SMEM -> 2 CTAs/SM!).
/// Ideal for `M in 33..=128` L2-resident routed MoE (`dual=true`: `w1`+`w3` via `ctaid.z=0..2`,
/// `dual=false`: `w2` and dense `M=64..127`). Grid = (`ceil(N/128)`, `ceil(M/64)`, `dual ? 2 : 1`), Block = 256.
fn emit_e4m3_gemm_64x128_3s(out: &mut String, entry: &str, lbl: &str, dual: bool, f16_out: bool) {
    let y_shift = if f16_out { 1 } else { 2 };
    let params = if dual {
        "    .param .u64 p_a0,\n\
         \x20   .param .u64 p_a1,\n\
         \x20   .param .u64 p_b0,\n\
         \x20   .param .u64 p_b1,\n\
         \x20   .param .u64 p_y0,\n\
         \x20   .param .u64 p_y1,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_svh0,\n\
         \x20   .param .u64 p_svh1,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_n,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_y_stride"
    } else {
        "    .param .u64 p_a_e4m3,\n\
         \x20   .param .u64 p_b_e4m3,\n\
         \x20   .param .u64 p_y_f32,\n\
         \x20   .param .u64 p_a_scale,\n\
         \x20   .param .u64 p_svh,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_n,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_y_stride"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r35, %ctaid.z;\n\
         \x20   setp.eq.u32 %p15, %r35, 0;\n\
         \x20   ld.param.u64 %rd20, [p_a0];   ld.param.u64 %rd21, [p_a1];   selp.u64 %rd0, %rd20, %rd21, %p15;\n\
         \x20   ld.param.u64 %rd20, [p_b0];   ld.param.u64 %rd21, [p_b1];   selp.u64 %rd1, %rd20, %rd21, %p15;\n\
         \x20   ld.param.u64 %rd20, [p_y0];   ld.param.u64 %rd21, [p_y1];   selp.u64 %rd2, %rd20, %rd21, %p15;\n\
         \x20   ld.param.u64 %rd20, [p_sc0];  ld.param.u64 %rd21, [p_sc1];  selp.u64 %rd8, %rd20, %rd21, %p15;\n\
         \x20   ld.param.u64 %rd20, [p_svh0]; ld.param.u64 %rd21, [p_svh1]; selp.u64 %rd_svh, %rd20, %rd21, %p15;"
    } else {
        "    ld.param.u64 %rd0, [p_a_e4m3];\n\
         \x20   ld.param.u64 %rd1, [p_b_e4m3];\n\
         \x20   ld.param.u64 %rd2, [p_y_f32];\n\
         \x20   ld.param.u64 %rd8, [p_a_scale];\n\
         \x20   ld.param.u64 %rd_svh, [p_svh];"
    };

    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         {params}\n\
         )\n\
         {{\n\
         \x20   .shared .align 64 .b8 s_mem[36864];\n\
         \x20   .reg .pred %p<16>, %p_neg;\n\
         \x20   .reg .u16 %rs<4>;\n\
         \x20   .reg .f16 %h<4>;\n\
         \x20   .reg .u32 %r<56>, %r_lane, %r_tmp;\n\
         \x20   .reg .u32 %r_sza0, %r_szb0, %r_szb1;\n\
         \x20   .reg .u32 %r_sa_st, %r_sb_st, %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1;\n\
         \x20   .reg .u32 %r_stg_ra, %r_stg_wa, %r_stg_rb, %r_stg_wb, %r_ca, %r_cb, %r_st_a, %r_st_b;\n\
         \x20   .reg .b32 %am<8>, %bn<8>;\n\
         \x20   .reg .u64 %rd<28>, %rd_svh;\n\
         \x20   .reg .f32 %sc<4>, %sv<4>, %f<16>;\n\
         \x20   .reg .f32 %c<32>;\n\
         \n\
         {load_ptrs}\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_n];\n\
         \x20   ld.param.u32 %r2, [p_k];\n\
         \x20   ld.param.u32 %r3, [p_y_stride];\n\
         \n\
         \x20   mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7;\n\
         \x20   mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
         \x20   setp.ge.u32 %p0, %r4, %r1; @%p0 bra {lbl}_EXIT;\n\
         \x20   setp.ge.u32 %p0, %r5, %r0; @%p0 bra {lbl}_EXIT;\n\
         \n\
         \x20   mov.u32 %r6, %tid.x;\n\
         \x20   shr.u32 %r7, %r6, 5;\n\
         \x20   and.b32 %r8, %r6, 31;\n\
         \x20   shr.u32 %r9, %r7, 2; shl.b32 %r9, %r9, 5;\n\
         \x20   and.b32 %r10, %r7, 3; shl.b32 %r10, %r10, 5;\n\
         \n\
         \x20   shr.u32 %r11, %r6, 2;\n\
         \x20   and.b32 %r12, %r6, 3;\n\
         \x20   shr.u32 %r13, %r11, 1; and.b32 %r13, %r13, 3;\n\
         \x20   xor.b32 %r13, %r12, %r13; shl.b32 %r13, %r13, 4;\n\
         \x20   shl.b32 %r14, %r11, 6; add.u32 %r13, %r13, %r14;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_st, %r15, %r13;\n\
         \x20   add.u32 %r15, %r15, 12288; add.u32 %r_sb_st, %r15, %r13;\n\
         \n\
         \x20   shl.b32 %r16, %r12, 4; cvt.u64.u32 %rd3, %r16;\n\
         \x20   sub.u32 %r17, %r0, 1;\n\
         \x20   add.u32 %r18, %r5, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd4, %r19, %r2;\n\
         \x20   add.u64 %rd4, %rd4, %rd3; add.u64 %rd4, %rd0, %rd4;\n\
         \n\
         \x20   sub.u32 %r17, %r1, 1;\n\
         \x20   add.u32 %r18, %r4, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd6, %r19, %r2;\n\
         \x20   add.u64 %rd6, %rd6, %rd3; add.u64 %rd6, %rd1, %rd6;\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd7, %r19, %r2;\n\
         \x20   add.u64 %rd7, %rd7, %rd3; add.u64 %rd7, %rd1, %rd7;\n\
         \n\
         \x20   shr.u32 %r20, %r8, 3; and.b32 %r21, %r8, 7;\n\
         \x20   and.b32 %r22, %r20, 1; shl.b32 %r22, %r22, 3; add.u32 %r22, %r22, %r21;\n\
         \x20   shr.u32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r9, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_rd0, %r15, %r25; add.u32 %r_sa_rd0, %r_sa_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sa_rd1, %r15, %r25; add.u32 %r_sa_rd1, %r_sa_rd1, %r27;\n\
         \n\
         \x20   and.b32 %r22, %r20, 2; shl.b32 %r22, %r22, 2; add.u32 %r22, %r22, %r21;\n\
         \x20   and.b32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r10, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   add.u32 %r15, %r15, 12288; add.u32 %r_sb_rd0, %r15, %r25; add.u32 %r_sb_rd0, %r_sb_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sb_rd1, %r15, %r25; add.u32 %r_sb_rd1, %r_sb_rd1, %r27;\n\n"
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = write!(
        out,
        "\n\
         \x20   shr.u32 %r28, %r2, 6;\n\
         \x20   setp.eq.u32 %p0, %r28, 0; @%p0 bra {lbl}_STORE;\n\
         \x20   mov.u32 %r29, 0;\n\
         \x20   mov.u32 %r_stg_ra, 0; mov.u32 %r_stg_wa, 8192;\n\
         \x20   mov.u32 %r_stg_rb, 0; mov.u32 %r_stg_wb, 16384;\n\
         \n\
         \x20   cp.async.cg.shared.global [%r_sa_st +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   setp.gt.u32 %p11, %r28, 1;\n\
         \x20   @!%p11 bra {lbl}_PW0;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +  4096], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st +  8192], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_sb_st + 12288], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bra {lbl}_PSYNC;\n\
         {lbl}_PW0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_PSYNC:\n\
         \x20   bar.sync 0;\n\
         \n\
         {lbl}_KLOOP:\n\
         \x20   add.u32 %r30, %r29, 2;\n\
         \x20   setp.lt.u32 %p12, %r30, %r28;\n\
         \x20   @!%p12 bra {lbl}_NOCP;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   add.u32 %r_st_a, %r_sa_st, %r_stg_wa;\n\
         \x20   add.u32 %r_st_b, %r_sb_st, %r_stg_wb;\n\
         \x20   cp.async.cg.shared.global [%r_st_a +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_st_b +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r_st_b + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         {lbl}_NOCP:\n"
    );
    for (sa_rd, sb_rd) in [("%r_sa_rd0", "%r_sb_rd0"), ("%r_sa_rd1", "%r_sb_rd1")] {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_ra;\n\
             \x20   add.u32 %r_cb, {sb_rd}, %r_stg_rb;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12, %c13, %c14, %c15}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16, %c17, %c18, %c19}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20, %c21, %c22, %c23}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24, %c25, %c26, %c27}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28, %c29, %c30, %c31}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c28, %c29, %c30, %c31}};\n"
        );
    }
    let _ = write!(
        out,
        "    add.u32 %r29, %r29, 1;\n\
         \x20   setp.lt.u32 %p13, %r29, %r28;\n\
         \x20   @!%p13 bra {lbl}_STORE;\n\
         \x20   add.u32 %r_stg_ra, %r_stg_ra, 4096; setp.eq.u32 %p14, %r_stg_ra, 12288; selp.u32 %r_stg_ra, 0, %r_stg_ra, %p14;\n\
         \x20   add.u32 %r_stg_wa, %r_stg_wa, 4096; setp.eq.u32 %p14, %r_stg_wa, 12288; selp.u32 %r_stg_wa, 0, %r_stg_wa, %p14;\n\
         \x20   add.u32 %r_stg_rb, %r_stg_rb, 8192; setp.eq.u32 %p14, %r_stg_rb, 24576; selp.u32 %r_stg_rb, 0, %r_stg_rb, %p14;\n\
         \x20   add.u32 %r_stg_wb, %r_stg_wb, 8192; setp.eq.u32 %p14, %r_stg_wb, 24576; selp.u32 %r_stg_wb, 0, %r_stg_wb, %p14;\n\
         \x20   @!%p12 bra {lbl}_W0;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bra {lbl}_WSYNC;\n\
         {lbl}_W0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_WSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   bra {lbl}_KLOOP;\n\
         \n\
         {lbl}_STORE:\n\
         \x20   shr.u32 %r31, %r8, 2;\n\
         \x20   and.b32 %r32, %r8, 3; shl.b32 %r32, %r32, 1;\n\
         \x20   add.u32 %r33, %r5, %r9; add.u32 %r33, %r33, %r31;\n\
         \x20   add.u32 %r34, %r33, 8; add.u32 %r35, %r33, 16; add.u32 %r36, %r33, 24;\n\
         \x20   add.u32 %r37, %r4, %r10; add.u32 %r37, %r37, %r32;\n\
         \x20   setp.lt.u32 %p6, %r33, %r0; setp.lt.u32 %p7, %r34, %r0;\n\
         \x20   setp.lt.u32 %p8, %r35, %r0; setp.lt.u32 %p9, %r36, %r0;\n\
         \x20   mov.f32 %sc0, 0.0; mov.f32 %sc1, 0.0; mov.f32 %sc2, 0.0; mov.f32 %sc3, 0.0;\n\
         \x20   cvt.u64.u32 %rd16, %r33; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd8, %rd16;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd16 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd16 + 32];\n\
         \x20   @%p8 ld.global.nc.f32 %sc2, [%rd16 + 64];\n\
         \x20   @%p9 ld.global.nc.f32 %sc3, [%rd16 + 96];\n\
         \x20   cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, {y_shift};\n"
    );
    for j in 0..4usize {
        let g0 = j * 4;
        let g1 = 16 + j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %c{a0}, %c{a0}, %sc0; mul.f32 %c{a1}, %c{a1}, %sc0; mul.f32 %c{a2}, %c{a2}, %sc1; mul.f32 %c{a3}, %c{a3}, %sc1;\n\
             \x20   mul.f32 %c{b0}, %c{b0}, %sc2; mul.f32 %c{b1}, %c{b1}, %sc2; mul.f32 %c{b2}, %c{b2}, %sc3; mul.f32 %c{b3}, %c{b3}, %sc3;",
            a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
            b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
        );
    }
    let plain_store_64 = if f16_out {
        "    and.pred %p10, %p6, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c1,  %c0;  @%p10 st.global.b32 [%rd12 +  0], %am0;\n\
         \x20   and.pred %p10, %p6, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c5,  %c4;  @%p10 st.global.b32 [%rd12 + 16], %am0;\n\
         \x20   and.pred %p10, %p6, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c9,  %c8;  @%p10 st.global.b32 [%rd12 + 32], %am0;\n\
         \x20   and.pred %p10, %p6, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c13, %c12; @%p10 st.global.b32 [%rd12 + 48], %am0;\n\
         \x20   and.pred %p10, %p7, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c3,  %c2;  @%p10 st.global.b32 [%rd13 +  0], %am0;\n\
         \x20   and.pred %p10, %p7, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c7,  %c6;  @%p10 st.global.b32 [%rd13 + 16], %am0;\n\
         \x20   and.pred %p10, %p7, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c11, %c10; @%p10 st.global.b32 [%rd13 + 32], %am0;\n\
         \x20   and.pred %p10, %p7, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c15, %c14; @%p10 st.global.b32 [%rd13 + 48], %am0;\n\
         \x20   and.pred %p10, %p8, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c17, %c16; @%p10 st.global.b32 [%rd14 +  0], %am0;\n\
         \x20   and.pred %p10, %p8, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c21, %c20; @%p10 st.global.b32 [%rd14 + 16], %am0;\n\
         \x20   and.pred %p10, %p8, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c25, %c24; @%p10 st.global.b32 [%rd14 + 32], %am0;\n\
         \x20   and.pred %p10, %p8, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c29, %c28; @%p10 st.global.b32 [%rd14 + 48], %am0;\n\
         \x20   and.pred %p10, %p9, %p2; @%p10 cvt.rn.f16x2.f32 %am0, %c19, %c18; @%p10 st.global.b32 [%rd15 +  0], %am0;\n\
         \x20   and.pred %p10, %p9, %p3; @%p10 cvt.rn.f16x2.f32 %am0, %c23, %c22; @%p10 st.global.b32 [%rd15 + 16], %am0;\n\
         \x20   and.pred %p10, %p9, %p4; @%p10 cvt.rn.f16x2.f32 %am0, %c27, %c26; @%p10 st.global.b32 [%rd15 + 32], %am0;\n\
         \x20   and.pred %p10, %p9, %p5; @%p10 cvt.rn.f16x2.f32 %am0, %c31, %c30; @%p10 st.global.b32 [%rd15 + 48], %am0;"
    } else {
        "    and.pred %p10, %p6, %p2; @%p10 st.global.v2.f32 [%rd12 +  0], {%c0,  %c1};\n\
         \x20   and.pred %p10, %p6, %p3; @%p10 st.global.v2.f32 [%rd12 + 32], {%c4,  %c5};\n\
         \x20   and.pred %p10, %p6, %p4; @%p10 st.global.v2.f32 [%rd12 + 64], {%c8,  %c9};\n\
         \x20   and.pred %p10, %p6, %p5; @%p10 st.global.v2.f32 [%rd12 + 96], {%c12, %c13};\n\
         \x20   and.pred %p10, %p7, %p2; @%p10 st.global.v2.f32 [%rd13 +  0], {%c2,  %c3};\n\
         \x20   and.pred %p10, %p7, %p3; @%p10 st.global.v2.f32 [%rd13 + 32], {%c6,  %c7};\n\
         \x20   and.pred %p10, %p7, %p4; @%p10 st.global.v2.f32 [%rd13 + 64], {%c10, %c11};\n\
         \x20   and.pred %p10, %p7, %p5; @%p10 st.global.v2.f32 [%rd13 + 96], {%c14, %c15};\n\
         \x20   and.pred %p10, %p8, %p2; @%p10 st.global.v2.f32 [%rd14 +  0], {%c16, %c17};\n\
         \x20   and.pred %p10, %p8, %p3; @%p10 st.global.v2.f32 [%rd14 + 32], {%c20, %c21};\n\
         \x20   and.pred %p10, %p8, %p4; @%p10 st.global.v2.f32 [%rd14 + 64], {%c24, %c25};\n\
         \x20   and.pred %p10, %p8, %p5; @%p10 st.global.v2.f32 [%rd14 + 96], {%c28, %c29};\n\
         \x20   and.pred %p10, %p9, %p2; @%p10 st.global.v2.f32 [%rd15 +  0], {%c18, %c19};\n\
         \x20   and.pred %p10, %p9, %p3; @%p10 st.global.v2.f32 [%rd15 + 32], {%c22, %c23};\n\
         \x20   and.pred %p10, %p9, %p4; @%p10 st.global.v2.f32 [%rd15 + 64], {%c26, %c27};\n\
         \x20   and.pred %p10, %p9, %p5; @%p10 st.global.v2.f32 [%rd15 + 96], {%c30, %c31};"
    };
    let had_store_64 = if f16_out {
        "    cvt.rn.f16x2.f32 %am0, %f1, %f0; cvt.rn.f16x2.f32 %am1, %f3, %f2;\n\
         \x20   setp.lt.u32 %p11, %r52, %r0;\n\
         \x20   @%p11 st.global.v2.b32 [%rd21], {%am0, %am1};"
    } else {
        "    setp.lt.u32 %p11, %r52, %r0;\n\
         \x20   @%p11 st.global.v4.f32 [%rd21], {%f0, %f1, %f2, %f3};"
    };
    let _ = write!(
        out,
        "    setp.ne.u64 %p15, %rd_svh, 0;\n\
         \x20   @%p15 bra {lbl}_HAD_EPI;\n\
         \x20   shl.b64 %rd11, %rd10, 3;\n\
         \x20   mul.wide.u32 %rd12, %r33, %r3; cvt.u64.u32 %rd13, %r37;\n\
         \x20   add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, {y_shift}; add.u64 %rd12, %rd2, %rd12;\n\
         \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n\
         \x20   add.u32 %r38, %r37,  0; setp.lt.u32 %p2, %r38, %r1;\n\
         \x20   add.u32 %r38, %r37,  8; setp.lt.u32 %p3, %r38, %r1;\n\
         \x20   add.u32 %r38, %r37, 16; setp.lt.u32 %p4, %r38, %r1;\n\
         \x20   add.u32 %r38, %r37, 24; setp.lt.u32 %p5, %r38, %r1;\n\
         {plain_store_64}\n\
         \x20   bra {lbl}_EXIT;\n\
         \n\
         {lbl}_HAD_EPI:\n\
         \x20   mov.u32 %r_lane, %r8;\n\
         \x20   shl.b32 %r38, %r8, 2; add.u32 %r39, %r4, %r38;\n\
         \x20   cvt.u64.u32 %rd20, %r39; shl.b64 %rd20, %rd20, 1; add.u64 %rd20, %rd_svh, %rd20;\n\
         \x20   ld.global.nc.v2.u32 {{%r40, %r41}}, [%rd20];\n\
         \x20   cvt.u16.u32 %rs0, %r40; shr.u32 %r42, %r40, 16; cvt.u16.u32 %rs1, %r42;\n\
         \x20   cvt.u16.u32 %rs2, %r41; shr.u32 %r43, %r41, 16; cvt.u16.u32 %rs3, %r43;\n\
         \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
         \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
         \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
         \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
         \x20   add.u32 %r44, %r9, %r31; shl.b32 %r44, %r44, 9;\n\
         \x20   add.u32 %r45, %r10, %r32; shl.b32 %r45, %r45, 2;\n\
         \x20   mov.u32 %r46, s_mem; add.u32 %r46, %r46, %r44; add.u32 %r46, %r46, %r45;\n\
         \x20   bar.sync 0;\n\
         \x20   st.shared.v2.f32 [%r46 +     0], {{%c0,  %c1}};  st.shared.v2.f32 [%r46 +    32], {{%c4,  %c5}};\n\
         \x20   st.shared.v2.f32 [%r46 +    64], {{%c8,  %c9}};  st.shared.v2.f32 [%r46 +    96], {{%c12, %c13}};\n\
         \x20   st.shared.v2.f32 [%r46 +  4096], {{%c2,  %c3}};  st.shared.v2.f32 [%r46 +  4128], {{%c6,  %c7}};\n\
         \x20   st.shared.v2.f32 [%r46 +  4160], {{%c10, %c11}}; st.shared.v2.f32 [%r46 +  4192], {{%c14, %c15}};\n\
         \x20   st.shared.v2.f32 [%r46 +  8192], {{%c16, %c17}}; st.shared.v2.f32 [%r46 +  8224], {{%c20, %c21}};\n\
         \x20   st.shared.v2.f32 [%r46 +  8256], {{%c24, %c25}}; st.shared.v2.f32 [%r46 +  8288], {{%c28, %c29}};\n\
         \x20   st.shared.v2.f32 [%r46 + 12288], {{%c18, %c19}}; st.shared.v2.f32 [%r46 + 12320], {{%c22, %c23}};\n\
         \x20   st.shared.v2.f32 [%r46 + 12352], {{%c26, %c27}}; st.shared.v2.f32 [%r46 + 12384], {{%c30, %c31}};\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r47, %r7, 12; shl.b32 %r48, %r8, 4;\n\
         \x20   mov.u32 %r53, s_mem; add.u32 %r53, %r53, %r47; add.u32 %r53, %r53, %r48;\n\
         \x20   shl.b32 %r52, %r7, 3; add.u32 %r52, %r5, %r52;\n\
         \x20   mul.wide.u32 %rd21, %r52, %r3; cvt.u64.u32 %rd22, %r39;\n\
         \x20   add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, {y_shift}; add.u64 %rd21, %rd2, %rd21;\n\
         \x20   mov.u32 %r51, 0;\n\
         {lbl}_HE_L:\n\
         \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r53];\n\
         {had}\
         \x20   mul.f32 %f0, %f0, %sv0; mul.f32 %f1, %f1, %sv1;\n\
         \x20   mul.f32 %f2, %f2, %sv2; mul.f32 %f3, %f3, %sv3;\n\
         {had_store_64}\n\
         \x20   add.u32 %r51, %r51, 1; add.u32 %r52, %r52, 1;\n\
         \x20   add.u32 %r53, %r53, 512; add.u64 %rd21, %rd21, %rd10;\n\
         \x20   setp.lt.u32 %p12, %r51, 8; @%p12 bra {lbl}_HE_L;\n\
         {lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n\n",
        had = HAD128_INLINE_PTX,
    );
}

/// 15 & 15b. `dsv41_hc_q8_f16tc_f32` / `dsv41_hc_q8_f16tc_bf16`: Overflow-proof 1-pass Q8->FP16 TC GEMM
/// for `hc_attn`/`hc_ffn` (`N = 24`, `K % 128 == 0`, e.g. `K = 20480`). Grid = (`ceil(M/16)`, 1, 1), Block = 256.
/// Wave D2c (Lean 4 Theorem 14.3): `bf16_in=true` cooperatively loads 16x128 BF16 (`4,096 B`) via 100%-coalesced
/// `v4.u32` (256 thr * 16 B) into SMEM `s_x[1024]`, eliminating 8x uncoalesced DRAM amplification (`16,384 B` SMEM = 6 CTAs/SM!).
fn emit_hc_q8_f16tc(out: &mut String, entry: &str, lbl: &str, bf16_in: bool) {
    let x_shift = if bf16_in { 1 } else { 2 };
    let x_step = if bf16_in { 256 } else { 512 };
    let sx_decl = if bf16_in {
        "    .shared .align 16 .u32 s_x[1024];\n"
    } else {
        ""
    };
    let sx_setup = if bf16_in {
        "    shr.u32 %r20, %r3, 4;                      // row_x = 0..15\n\
         \x20   and.b32 %r21, %r3, 15;                     // col_v4 = 0..15 (16 B = 8 BF16)\n\
         \x20   add.u32 %r22, %r2, %r20;\n\
         \x20   setp.lt.u32 %p4, %r22, %r1;\n\
         \x20   mul.wide.u32 %rd14, %r22, %r0; shl.b64 %rd14, %rd14, 1;\n\
         \x20   shl.b32 %r23, %r21, 4; cvt.u64.u32 %rd15, %r23;\n\
         \x20   add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd2, %rd14;\n\
         \x20   mov.u32 %r24, s_x; shl.b32 %r23, %r3, 4; add.u32 %r24, %r24, %r23;\n\
         \x20   shl.b32 %r25, %r6, 8; shl.b32 %r26, %r4, 5; add.u32 %r25, %r25, %r26;\n\
         \x20   shl.b32 %r26, %r8, 1; add.u32 %r25, %r25, %r26;\n\
         \x20   mov.u32 %r26, s_x; add.u32 %r25, %r26, %r25;"
    } else {
        ""
    };
    let load_x = if bf16_in {
        "    mov.u32 %r20, 0; mov.u32 %r21, 0; mov.u32 %r22, 0; mov.u32 %r23, 0;\n\
         \x20   @%p4 ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd14];\n\
         \x20   st.shared.v4.u32 [%r24], {%r20, %r21, %r22, %r23};\n\
         \x20   add.u64 %rd14, %rd14, 256;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.u32 %r28, [%r25 +    0];\n\
         \x20   shl.b32 %r29, %r28, 16; mov.b32 %fx0, %r29; and.b32 %r29, %r28, 0xFFFF0000; mov.b32 %fx1, %r29;\n\
         \x20   ld.shared.u32 %r28, [%r25 +   16];\n\
         \x20   shl.b32 %r29, %r28, 16; mov.b32 %fx2, %r29; and.b32 %r29, %r28, 0xFFFF0000; mov.b32 %fx3, %r29;\n\
         \x20   ld.shared.u32 %r28, [%r25 + 2048];\n\
         \x20   shl.b32 %r29, %r28, 16; mov.b32 %fx4, %r29; and.b32 %r29, %r28, 0xFFFF0000; mov.b32 %fx5, %r29;\n\
         \x20   ld.shared.u32 %r28, [%r25 + 2064];\n\
         \x20   shl.b32 %r29, %r28, 16; mov.b32 %fx6, %r29; and.b32 %r29, %r28, 0xFFFF0000; mov.b32 %fx7, %r29;"
    } else {
        "    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
         \x20   mov.f32 %fx4, 0.0; mov.f32 %fx5, 0.0; mov.f32 %fx6, 0.0; mov.f32 %fx7, 0.0;\n\
         \x20   @%p1 ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd4 +  0];\n\
         \x20   @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd4 + 32];\n\
         \x20   @%p2 ld.global.nc.v2.f32 {%fx4, %fx5}, [%rd5 +  0];\n\
         \x20   @%p2 ld.global.nc.v2.f32 {%fx6, %fx7}, [%rd5 + 32];"
    };
    let tail_sync = if bf16_in { "    bar.sync 0;\n" } else { "" };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_w_i8,
    .param .u64 p_w_scale,
    .param .u64 p_x_in,
    .param .u64 p_y_f32,
    .param .u32 p_k,
    .param .u32 p_m
)
{{
{sx_decl}    .shared .align 16 .f32 s_red[3072];
    .reg .pred %p<6>;
    .reg .u16 %q<6>;
    .reg .s32 %s<4>;
    .reg .f16 %h<4>;
    .reg .b32 %ma<4>, %mb<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %fx<8>, %am<4>, %sc<2>, %isc<2>, %ft<4>, %ac<12>, %fs<2>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_w_scale];
    ld.param.u64 %rd2, [p_x_in];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_m];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 4;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra {lbl}_EX;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;
    and.b32 %r7, %r5, 3;
    shl.b32 %r8, %r7, 1;

    add.u32 %r9, %r2, %r6;
    add.u32 %r10, %r9, 8;
    setp.lt.u32 %p1, %r9, %r1;
    setp.lt.u32 %p2, %r10, %r1;

    mul.wide.u32 %rd4, %r9, %r0;  shl.b64 %rd4, %rd4, {x_shift}; add.u64 %rd4, %rd2, %rd4;
    mul.wide.u32 %rd5, %r10, %r0; shl.b64 %rd5, %rd5, {x_shift}; add.u64 %rd5, %rd2, %rd5;
    shl.b32 %r11, %r4, 4;
    add.u32 %r12, %r11, %r8;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd7, %rd6, {x_shift};
    add.u64 %rd4, %rd4, %rd7;
    add.u64 %rd5, %rd5, %rd7;
{sx_setup}

    mul.wide.u32 %rd8, %r6, %r0; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd6;
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3;
    add.u64 %rd9, %rd8, %rd11;
    add.u64 %rd10, %rd9, %rd11;

    mov.f32 %ac0, 0.0; mov.f32 %ac1, 0.0; mov.f32 %ac2, 0.0; mov.f32 %ac3, 0.0;
    mov.f32 %ac4, 0.0; mov.f32 %ac5, 0.0; mov.f32 %ac6, 0.0; mov.f32 %ac7, 0.0;
    mov.f32 %ac8, 0.0; mov.f32 %ac9, 0.0; mov.f32 %ac10, 0.0; mov.f32 %ac11, 0.0;

    setp.lt.u32 %p3, %r11, %r0;
    @!%p3 bra {lbl}_RED;
{lbl}_KL:
{load_x}

    abs.f32 %am0, %fx0; abs.f32 %am1, %fx1; max.f32 %am0, %am0, %am1;
    abs.f32 %am1, %fx2; max.f32 %am0, %am0, %am1; abs.f32 %am1, %fx3; max.f32 %am0, %am0, %am1;
    shfl.sync.bfly.b32 %am1, %am0, 1, 0x1f, 0xffffffff; max.f32 %am0, %am0, %am1;
    shfl.sync.bfly.b32 %am1, %am0, 2, 0x1f, 0xffffffff; max.f32 %am0, %am0, %am1;
    mul.f32 %sc0, %am0, 0f3B800000; max.f32 %sc0, %sc0, 0f0D800000; rcp.approx.ftz.f32 %isc0, %sc0;

    abs.f32 %am2, %fx4; abs.f32 %am3, %fx5; max.f32 %am2, %am2, %am3;
    abs.f32 %am3, %fx6; max.f32 %am2, %am2, %am3; abs.f32 %am3, %fx7; max.f32 %am2, %am2, %am3;
    shfl.sync.bfly.b32 %am3, %am2, 1, 0x1f, 0xffffffff; max.f32 %am2, %am2, %am3;
    shfl.sync.bfly.b32 %am3, %am2, 2, 0x1f, 0xffffffff; max.f32 %am2, %am2, %am3;
    mul.f32 %sc1, %am2, 0f3B800000; max.f32 %sc1, %sc1, 0f0D800000; rcp.approx.ftz.f32 %isc1, %sc1;

    mul.f32 %fx0, %fx0, %isc0; mul.f32 %fx1, %fx1, %isc0; cvt.rn.f16x2.f32 %ma0, %fx1, %fx0;
    mul.f32 %fx4, %fx4, %isc1; mul.f32 %fx5, %fx5, %isc1; cvt.rn.f16x2.f32 %ma1, %fx5, %fx4;
    mul.f32 %fx2, %fx2, %isc0; mul.f32 %fx3, %fx3, %isc0; cvt.rn.f16x2.f32 %ma2, %fx3, %fx2;
    mul.f32 %fx6, %fx6, %isc1; mul.f32 %fx7, %fx7, %isc1; cvt.rn.f16x2.f32 %ma3, %fx7, %fx6;

    ld.global.nc.u16 %q0, [%rd8 + 0]; ld.global.nc.u16 %q1, [%rd8 + 8];
    cvt.u32.u16 %r13, %q0; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f16.s32 %h0, %s0; cvt.rn.f16.s32 %h1, %s1; mov.b32 %mb0, {{%h0, %h1}};
    cvt.u32.u16 %r14, %q1; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f16.s32 %h2, %s2; cvt.rn.f16.s32 %h3, %s3; mov.b32 %mb1, {{%h2, %h3}};
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft0, %ft1, %ft2, %ft3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ft0, %ft1, %ft2, %ft3}};
    fma.rn.f32 %ac0, %ft0, %sc0, %ac0; fma.rn.f32 %ac1, %ft1, %sc0, %ac1;
    fma.rn.f32 %ac2, %ft2, %sc1, %ac2; fma.rn.f32 %ac3, %ft3, %sc1, %ac3;

    ld.global.nc.u16 %q2, [%rd9 + 0]; ld.global.nc.u16 %q3, [%rd9 + 8];
    cvt.u32.u16 %r13, %q2; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f16.s32 %h0, %s0; cvt.rn.f16.s32 %h1, %s1; mov.b32 %mb0, {{%h0, %h1}};
    cvt.u32.u16 %r14, %q3; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f16.s32 %h2, %s2; cvt.rn.f16.s32 %h3, %s3; mov.b32 %mb1, {{%h2, %h3}};
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft0, %ft1, %ft2, %ft3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ft0, %ft1, %ft2, %ft3}};
    fma.rn.f32 %ac4, %ft0, %sc0, %ac4; fma.rn.f32 %ac5, %ft1, %sc0, %ac5;
    fma.rn.f32 %ac6, %ft2, %sc1, %ac6; fma.rn.f32 %ac7, %ft3, %sc1, %ac7;

    ld.global.nc.u16 %q4, [%rd10 + 0]; ld.global.nc.u16 %q5, [%rd10 + 8];
    cvt.u32.u16 %r13, %q4; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f16.s32 %h0, %s0; cvt.rn.f16.s32 %h1, %s1; mov.b32 %mb0, {{%h0, %h1}};
    cvt.u32.u16 %r14, %q5; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f16.s32 %h2, %s2; cvt.rn.f16.s32 %h3, %s3; mov.b32 %mb1, {{%h2, %h3}};
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft0, %ft1, %ft2, %ft3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ft0, %ft1, %ft2, %ft3}};
    fma.rn.f32 %ac8,  %ft0, %sc0, %ac8;  fma.rn.f32 %ac9,  %ft1, %sc0, %ac9;
    fma.rn.f32 %ac10, %ft2, %sc1, %ac10; fma.rn.f32 %ac11, %ft3, %sc1, %ac11;

{tail_sync}    add.u32 %r11, %r11, 128;
    add.u64 %rd4, %rd4, {x_step}; add.u64 %rd5, %rd5, {x_step};
    add.u64 %rd8, %rd8, 128; add.u64 %rd9, %rd9, 128; add.u64 %rd10, %rd10, 128;
    setp.lt.u32 %p3, %r11, %r0;
    @%p3 bra {lbl}_KL;

{lbl}_RED:
    mul.lo.u32 %r15, %r4, 384;
    mul.lo.u32 %r16, %r6, 24;
    add.u32 %r15, %r15, %r16; add.u32 %r15, %r15, %r8;
    shl.b32 %r15, %r15, 2;
    mov.u32 %r17, s_red; add.u32 %r17, %r17, %r15;
    st.shared.v2.f32 [%r17 +   0], {{%ac0,  %ac1}};
    st.shared.v2.f32 [%r17 +  32], {{%ac4,  %ac5}};
    st.shared.v2.f32 [%r17 +  64], {{%ac8,  %ac9}};
    st.shared.v2.f32 [%r17 + 768], {{%ac2,  %ac3}};
    st.shared.v2.f32 [%r17 + 800], {{%ac6,  %ac7}};
    st.shared.v2.f32 [%r17 + 832], {{%ac10, %ac11}};
    bar.sync 0;

    setp.lt.u32 %p4, %r3, 192;
    @!%p4 bra {lbl}_EX;
    div.u32 %r18, %r3, 12;
    rem.u32 %r19, %r3, 12; shl.b32 %r19, %r19, 1;
    add.u32 %r20, %r2, %r18;
    setp.lt.u32 %p5, %r20, %r1;
    @!%p5 bra {lbl}_EX;

    mul.lo.u32 %r21, %r18, 24; add.u32 %r21, %r21, %r19; shl.b32 %r21, %r21, 2;
    mov.u32 %r22, s_red; add.u32 %r22, %r22, %r21;
    ld.shared.v2.f32 {{%ft0, %ft1}}, [%r22 + 0];
    mov.u32 %r23, 1;
{lbl}_RL:
    add.u32 %r22, %r22, 1536;
    ld.shared.v2.f32 {{%ft2, %ft3}}, [%r22 + 0];
    add.f32 %ft0, %ft0, %ft2; add.f32 %ft1, %ft1, %ft3;
    add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %r23, 8;
    @%p4 bra {lbl}_RL;

    cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.v2.f32 {{%fs0, %fs1}}, [%rd12];
    mul.f32 %ft0, %ft0, %fs0; mul.f32 %ft1, %ft1, %fs1;
    mul.wide.u32 %rd13, %r20, 24; cvt.u64.u32 %rd14, %r19;
    add.u64 %rd13, %rd13, %rd14; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;
    st.global.v2.f32 [%rd13], {{%ft0, %ft1}};

{lbl}_EX:
    ret;
}}

"#,
    );
}

/// 15c (Wave J-D6, Lean 4 Spark Theorem 23.3): `dsv41_hc_q8_bf16tc_bf16` — Native BF16 TC Q8 GEMM!
/// - Zero per-16-elem dynamic scaling (BF16 has full F32 exponent range, and every `i8 in [-127, 127]`
///   converts 0-ULP bit-exactly to BF16!).
/// - 3-stage `cp.async.cg.shared.global.L2::256B` (`s_mem[12288]` aliases `s_x[3][4096 B]` with
///   `s_red[3072 f32]` -> `6 CTAs/SM`, **1** `bar.sync 0` per 128-elem K-step instead of 2!).
/// Grid = (`ceil(M / 16)`, 1, 1), Block = (`256`, 1, 1), requires `K % 128 == 0`, `N = 24`.
fn emit_hc_q8_bf16tc_bf16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_hc_q8_bf16tc_bf16(
    .param .u64 p_w_i8,
    .param .u64 p_w_scale,
    .param .u64 p_x_in,
    .param .u64 p_y_f32,
    .param .u32 p_k,
    .param .u32 p_m
)
{
    .shared .align 16 .b8 s_mem[12288];
    .reg .pred %p<6>;
    .reg .u16 %q<6>;
    .reg .s32 %s<4>;
    .reg .b32 %ma<4>, %mb<2>;
    .reg .u32 %r<36>, %r_sz, %r_st0, %r_st1, %r_st2, %r_rd, %r_stg, %r_infl, %r_ki;
    .reg .u64 %rd<18>;
    .reg .f32 %f<4>, %ac<12>, %fs<2>, %ft<4>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_w_scale];
    ld.param.u64 %rd2, [p_x_in];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0,  [p_k];
    ld.param.u32 %r1,  [p_m];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 4;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_HCB_EX;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;              // warp 0..7
    and.b32 %r5, %r3, 31;             // lane 0..31
    shr.u32 %r6, %r5, 2;              // g = 0..7
    and.b32 %r7, %r5, 3;              // t = 0..3
    shl.b32 %r8, %r7, 1;              // 2*t = 0,2,4,6

    // Cooperative 256-thr x 16B cp.async load of 16x128 BF16 (4,096 B/stage)
    shr.u32 %r20, %r3, 4;             // row_x = 0..15
    and.b32 %r21, %r3, 15;            // col_v4 = 0..15 (16 B = 8 BF16)
    add.u32 %r22, %r2, %r20;
    setp.lt.u32 %p4, %r22, %r1;
    selp.u32 %r_sz, 16, 0, %p4;
    sub.u32 %r23, %r1, 1;
    min.u32 %r22, %r22, %r23;         // clamped safe global row
    mul.wide.u32 %rd14, %r22, %r0; shl.b64 %rd14, %rd14, 1;
    shl.b32 %r23, %r21, 4; cvt.u64.u32 %rd15, %r23;
    add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd2, %rd14;

    mov.u32 %r24, s_mem;
    shl.b32 %r23, %r3, 4;
    add.u32 %r_st0, %r24, %r23;       // stage 0 store ptr
    add.u32 %r_st1, %r_st0, 4096;     // stage 1 store ptr
    add.u32 %r_st2, %r_st0, 8192;     // stage 2 store ptr

    // Read base in stage 0: g*256 + warp*32 + 2*t*2
    shl.b32 %r25, %r6, 8;
    shl.b32 %r26, %r4, 5; add.u32 %r25, %r25, %r26;
    shl.b32 %r26, %r8, 1; add.u32 %r25, %r25, %r26;
    add.u32 %r_rd, %r24, %r25;

    // Q8 weight pointers for N = 0..7, 8..15, 16..23
    shl.b32 %r11, %r4, 4;
    add.u32 %r12, %r11, %r8;
    cvt.u64.u32 %rd6, %r12;
    mul.wide.u32 %rd8, %r6, %r0; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd6;
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3;
    add.u64 %rd9,  %rd8, %rd11;
    add.u64 %rd10, %rd9, %rd11;

    mov.f32 %ac0, 0.0; mov.f32 %ac1, 0.0; mov.f32 %ac2, 0.0; mov.f32 %ac3, 0.0;
    mov.f32 %ac4, 0.0; mov.f32 %ac5, 0.0; mov.f32 %ac6, 0.0; mov.f32 %ac7, 0.0;
    mov.f32 %ac8, 0.0; mov.f32 %ac9, 0.0; mov.f32 %ac10, 0.0; mov.f32 %ac11, 0.0;

    mov.u32 %r_ki, 0;
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    setp.lt.u32 %p3, %r_ki, %r0;
    @!%p3 bra L_HCB_RED;
    cp.async.cg.shared.global.L2::256B [%r_st0], [%rd14], 16, %r_sz;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r_ki, %r_ki, 128;

    setp.lt.u32 %p3, %r_ki, %r0;
    @!%p3 bra L_HCB_W0_INIT;
    add.u64 %rd14, %rd14, 256;
    cp.async.cg.shared.global.L2::256B [%r_st1], [%rd14], 16, %r_sz;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r_ki, %r_ki, 128;
    cp.async.wait_group 1;
    bra L_HCB_ENTRY;
L_HCB_W0_INIT:
    cp.async.wait_group 0;
L_HCB_ENTRY:
    bar.sync 0;

L_HCB_KL:
    // Issue k = t + 2 into free stage %r_st2 (zero barrier needed before issue!)
    setp.lt.u32 %p3, %r_ki, %r0;
    @!%p3 bra L_HCB_COMP;
    add.u64 %rd14, %rd14, 256;
    cp.async.cg.shared.global.L2::256B [%r_st2], [%rd14], 16, %r_sz;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r_ki, %r_ki, 128;

L_HCB_COMP:
    ld.shared.u32 %ma0, [%r_rd +    0];
    ld.shared.u32 %ma1, [%r_rd + 2048];
    ld.shared.u32 %ma2, [%r_rd +   16];
    ld.shared.u32 %ma3, [%r_rd + 2064];

    ld.global.nc.u16 %q0, [%rd8 + 0]; ld.global.nc.u16 %q1, [%rd8 + 8];
    cvt.u32.u16 %r13, %q0; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r14, %q1; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%ac0, %ac1, %ac2, %ac3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ac0, %ac1, %ac2, %ac3};

    ld.global.nc.u16 %q2, [%rd9 + 0]; ld.global.nc.u16 %q3, [%rd9 + 8];
    cvt.u32.u16 %r13, %q2; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r14, %q3; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%ac4, %ac5, %ac6, %ac7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ac4, %ac5, %ac6, %ac7};

    ld.global.nc.u16 %q4, [%rd10 + 0]; ld.global.nc.u16 %q5, [%rd10 + 8];
    cvt.u32.u16 %r13, %q4; bfe.s32 %s0, %r13, 0, 8; bfe.s32 %s1, %r13, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r14, %q5; bfe.s32 %s2, %r14, 0, 8; bfe.s32 %s3, %r14, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%ac8, %ac9, %ac10, %ac11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ac8, %ac9, %ac10, %ac11};

    add.u64 %rd8, %rd8, 128; add.u64 %rd9, %rd9, 128; add.u64 %rd10, %rd10, 128;
    sub.u32 %r_infl, %r_infl, 1;
    setp.eq.u32 %p3, %r_infl, 0;
    @%p3 bra L_HCB_RED;
    setp.eq.u32 %p5, %r_infl, 2;
    @%p5 bra L_HCB_W1;
    cp.async.wait_group 0;
    bra L_HCB_SYNC;
L_HCB_W1:
    cp.async.wait_group 1;
L_HCB_SYNC:
    bar.sync 0;
    setp.eq.u32 %p5, %r_stg, 2;
    selp.u32 %r26, 0xFFFFE000, 4096, %p5;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p5;
    add.u32 %r_rd, %r_rd, %r26;
    mov.u32 %r26, %r_st0; mov.u32 %r_st0, %r_st1; mov.u32 %r_st1, %r_st2; mov.u32 %r_st2, %r26;
    bra L_HCB_KL;

L_HCB_RED:
    bar.sync 0;
    mul.lo.u32 %r15, %r4, 384;
    mul.lo.u32 %r16, %r6, 24;
    add.u32 %r15, %r15, %r16; add.u32 %r15, %r15, %r8;
    shl.b32 %r15, %r15, 2;
    mov.u32 %r17, s_mem; add.u32 %r17, %r17, %r15;
    st.shared.v2.f32 [%r17 +   0], {%ac0,  %ac1};
    st.shared.v2.f32 [%r17 +  32], {%ac4,  %ac5};
    st.shared.v2.f32 [%r17 +  64], {%ac8,  %ac9};
    st.shared.v2.f32 [%r17 + 768], {%ac2,  %ac3};
    st.shared.v2.f32 [%r17 + 800], {%ac6,  %ac7};
    st.shared.v2.f32 [%r17 + 832], {%ac10, %ac11};
    bar.sync 0;

    setp.lt.u32 %p4, %r3, 192;
    @!%p4 bra L_HCB_EX;
    div.u32 %r18, %r3, 12;
    rem.u32 %r19, %r3, 12; shl.b32 %r19, %r19, 1;
    add.u32 %r20, %r2, %r18;
    setp.lt.u32 %p5, %r20, %r1;
    @!%p5 bra L_HCB_EX;

    mul.lo.u32 %r21, %r18, 24; add.u32 %r21, %r21, %r19; shl.b32 %r21, %r21, 2;
    mov.u32 %r22, s_mem; add.u32 %r22, %r22, %r21;
    ld.shared.v2.f32 {%ft0, %ft1}, [%r22 + 0];
    mov.u32 %r23, 1;
L_HCB_RL:
    add.u32 %r22, %r22, 1536;
    ld.shared.v2.f32 {%ft2, %ft3}, [%r22 + 0];
    add.f32 %ft0, %ft0, %ft2; add.f32 %ft1, %ft1, %ft3;
    add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %r23, 8;
    @%p4 bra L_HCB_RL;

    cvt.u64.u32 %rd12, %r19; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.v2.f32 {%fs0, %fs1}, [%rd12];
    mul.f32 %ft0, %ft0, %fs0; mul.f32 %ft1, %ft1, %fs1;
    mul.wide.u32 %rd13, %r20, 24; cvt.u64.u32 %rd14, %r19;
    add.u64 %rd13, %rd13, %rd14; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;
    st.global.v2.f32 [%rd13], {%ft0, %ft1};

L_HCB_EX:
    ret;
}

"#,
    );
}

/// 16, 16b, 16c, 16d & 16e (Wave J-C3 + Wave J-R2): `dsv41_moe_reduce_k_mhc_post_f32`, `_oop_f32`, `_bf16`, `_bf16_hbf16`, and `_bf16_hbf16_f16y` (FP16 `p_sub_y`).
/// Grid = (`ceil(dim / 512)`, `batch_m`, 1), Block = (`128`, 1, 1). Requires `dim % 4 == 0`.
fn emit_moe_reduce_k_mhc_post(out: &mut String, entry: &str, lbl: &str, bf16_slots: bool, bf16_h: bool, f16_y: bool, oop: bool) {
    let slot_shift = if bf16_slots { 1 } else { 2 };
    let h_dim_shift = if bf16_h { 1 } else { 2 };
    let h_tok_shift = if bf16_h { 3 } else { 4 };
    let load_sub_y = if f16_y {
        "    mul.wide.u32 %rd9, %r3, %r0; add.u64 %rd9, %rd9, %rd7;\n\
         \x20   shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd1, %rd9;\n\
         \x20   ld.global.nc.v2.u32 {%r7, %r8}, [%rd9];\n\
         \x20   cvt.u16.u32 %rs0, %r7; shr.u32 %r9, %r7, 16; cvt.u16.u32 %rs1, %r9;\n\
         \x20   cvt.u16.u32 %rs2, %r8; shr.u32 %r9, %r8, 16; cvt.u16.u32 %rs3, %r9;\n\
         \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %fb0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %fb1, %hf1;\n\
         \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %fb2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %fb3, %hf3;"
    } else {
        "    mul.wide.u32 %rd9, %r3, %r0; add.u64 %rd9, %rd9, %rd7;\n\
         \x20   shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;\n\
         \x20   ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd9];"
    };
    let store_sub_y = if f16_y {
        "    cvt.rn.f16x2.f32 %bp0, %fa1, %fa0; cvt.rn.f16x2.f32 %bp1, %fa3, %fa2;\n\
         \x20   st.global.v2.b32 [%rd9], {%bp0, %bp1};"
    } else {
        "    st.global.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};"
    };
    let load_fa = if bf16_slots {
        "    ld.global.v2.u32 {%r7, %r8}, [%rd8];\n\
         \x20   shl.b32 %r9, %r7, 16; mov.b32 %fa0, %r9;\n\
         \x20   and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fa1, %r9;\n\
         \x20   shl.b32 %r9, %r8, 16; mov.b32 %fa2, %r9;\n\
         \x20   and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fa3, %r9;"
    } else {
        "    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8];"
    };
    let load_fb = if bf16_slots {
        "    ld.global.v2.u32 {%r7, %r8}, [%rd8];\n\
         \x20   shl.b32 %r9, %r7, 16; mov.b32 %fb0, %r9;\n\
         \x20   and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fb1, %r9;\n\
         \x20   shl.b32 %r9, %r8, 16; mov.b32 %fb2, %r9;\n\
         \x20   and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fb3, %r9;"
    } else {
        "    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8];"
    };
    let load_h = if bf16_h {
        "    ld.global.v2.u32 {%r7, %r8}, [%rd10]; shl.b32 %r9, %r7, 16; mov.b32 %h0_0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %h0_1, %r9; shl.b32 %r9, %r8, 16; mov.b32 %h0_2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %h0_3, %r9;\n\
         \x20   ld.global.v2.u32 {%r7, %r8}, [%rd12]; shl.b32 %r9, %r7, 16; mov.b32 %h1_0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %h1_1, %r9; shl.b32 %r9, %r8, 16; mov.b32 %h1_2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %h1_3, %r9;\n\
         \x20   ld.global.v2.u32 {%r7, %r8}, [%rd13]; shl.b32 %r9, %r7, 16; mov.b32 %h2_0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %h2_1, %r9; shl.b32 %r9, %r8, 16; mov.b32 %h2_2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %h2_3, %r9;\n\
         \x20   ld.global.v2.u32 {%r7, %r8}, [%rd14]; shl.b32 %r9, %r7, 16; mov.b32 %h3_0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %h3_1, %r9; shl.b32 %r9, %r8, 16; mov.b32 %h3_2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %h3_3, %r9;"
    } else {
        "    ld.global.v4.f32 {%h0_0, %h0_1, %h0_2, %h0_3}, [%rd10];\n\
         \x20   ld.global.v4.f32 {%h1_0, %h1_1, %h1_2, %h1_3}, [%rd12];\n\
         \x20   ld.global.v4.f32 {%h2_0, %h2_1, %h2_2, %h2_3}, [%rd13];\n\
         \x20   ld.global.v4.f32 {%h3_0, %h3_1, %h3_2, %h3_3}, [%rd14];"
    };
    let store_h = |ptr: &str| -> String {
        if bf16_h {
            format!(
                "    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;\n\
                 \x20   st.global.v2.b32 [{ptr}], {{%bp0, %bp1}};"
            )
        } else {
            format!("    st.global.v4.f32 [{ptr}], {{%ou0, %ou1, %ou2, %ou3}};")
        }
    };
    let st_h0 = store_h(if oop { "%rd17" } else { "%rd10" });
    let st_h1 = store_h(if oop { "%rd18" } else { "%rd12" });
    let st_h2 = store_h(if oop { "%rd19" } else { "%rd13" });
    let st_h3 = store_h(if oop { "%rd20" } else { "%rd14" });
    let h_param = if oop {
        "    .param .u64 p_h_in,\n    .param .u64 p_h_out,"
    } else {
        "    .param .u64 p_h_io,"
    };
    let h_reg_cnt = if oop { 21 } else { 17 };
    let load_h_out_param = if oop { "    ld.param.u64 %rd17, [p_h_out];\n" } else { "" };
    let load_h_in_param = if oop { "    ld.param.u64 %rd2, [p_h_in];" } else { "    ld.param.u64 %rd2, [p_h_io];" };
    let setup_h_out = if oop {
        format!(
            "    mul.wide.u32 %rd18, %r3, %r0; shl.b64 %rd18, %rd18, {h_tok_shift};\n\
             \x20   add.u64 %rd17, %rd17, %rd18; add.u64 %rd17, %rd17, %rd11;\n\
             \x20   add.u64 %rd18, %rd17, %rd5;\n\
             \x20   add.u64 %rd19, %rd18, %rd5;\n\
             \x20   add.u64 %rd20, %rd19, %rd5;\n"
        )
    } else {
        String::new()
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_moe_slots,
    .param .u64 p_sub_y,
{h_param}
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u32 p_dim,
    .param .u32 p_k_slots
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .u32 %r<10>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<{h_reg_cnt}>;
    .reg .f32 %fa<4>, %fb<4>, %h0_<4>, %h1_<4>, %h2_<4>, %h3_<4>;
    .reg .f32 %ps<4>, %cb<4>, %ou<4>;

    ld.param.u64 %rd0, [p_moe_slots];
    ld.param.u64 %rd1, [p_sub_y];
{load_h_in_param}
{load_h_out_param}    ld.param.u64 %rd3, [p_post];
    ld.param.u64 %rd4, [p_comb];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r6,  [p_k_slots];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra {lbl}_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, {h_dim_shift};
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {slot_shift};
    shl.b32 %r4, %r3, 3;
    mul.wide.u32 %rd6, %r4, %r0; cvt.u64.u32 %rd7, %r1;
    add.u64 %rd6, %rd6, %rd7; shl.b64 %rd6, %rd6, {slot_shift};
    add.u64 %rd8, %rd0, %rd6;

{load_fa}
    mov.u32 %r5, 1;
    setp.lt.u32 %p1, %r5, %r6;
    @!%p1 bra {lbl}_ADD;
{lbl}_K:
    add.u64 %rd8, %rd8, %rd16;
{load_fb}
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, %r6;
    @%p1 bra {lbl}_K;

{lbl}_ADD:
{load_sub_y}
    add.f32 %fa0, %fb0, %fa0; add.f32 %fa1, %fb1, %fa1;
    add.f32 %fa2, %fb2, %fa2; add.f32 %fa3, %fb3, %fa3;

    setp.ne.u64 %p2, %rd2, 0;
    @%p2 bra {lbl}_MHC;
{store_sub_y}
    bra {lbl}_EX;

{lbl}_MHC:
    mul.wide.u32 %rd10, %r3, %r0; shl.b64 %rd10, %rd10, {h_tok_shift};
    shl.b64 %rd11, %rd7, {h_dim_shift}; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd11;
    add.u64 %rd12, %rd10, %rd5;
    add.u64 %rd13, %rd12, %rd5;
    add.u64 %rd14, %rd13, %rd5;
{setup_h_out}{load_h}

    cvt.u64.u32 %rd15, %r3; shl.b64 %rd11, %rd15, 4; add.u64 %rd3, %rd3, %rd11;
    shl.b64 %rd11, %rd15, 6; add.u64 %rd4, %rd4, %rd11;
    ld.global.nc.v4.f32 {{%ps0, %ps1, %ps2, %ps3}}, [%rd3];

    ld.global.nc.f32 %cb0, [%rd4 +  0]; ld.global.nc.f32 %cb1, [%rd4 + 16];
    ld.global.nc.f32 %cb2, [%rd4 + 32]; ld.global.nc.f32 %cb3, [%rd4 + 48];
    mul.f32 %ou0, %ps0, %fa0; mul.f32 %ou1, %ps0, %fa1; mul.f32 %ou2, %ps0, %fa2; mul.f32 %ou3, %ps0, %fa3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
{st_h0}

    ld.global.nc.f32 %cb0, [%rd4 +  4]; ld.global.nc.f32 %cb1, [%rd4 + 20];
    ld.global.nc.f32 %cb2, [%rd4 + 36]; ld.global.nc.f32 %cb3, [%rd4 + 52];
    mul.f32 %ou0, %ps1, %fa0; mul.f32 %ou1, %ps1, %fa1; mul.f32 %ou2, %ps1, %fa2; mul.f32 %ou3, %ps1, %fa3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
{st_h1}

    ld.global.nc.f32 %cb0, [%rd4 +  8]; ld.global.nc.f32 %cb1, [%rd4 + 24];
    ld.global.nc.f32 %cb2, [%rd4 + 40]; ld.global.nc.f32 %cb3, [%rd4 + 56];
    mul.f32 %ou0, %ps2, %fa0; mul.f32 %ou1, %ps2, %fa1; mul.f32 %ou2, %ps2, %fa2; mul.f32 %ou3, %ps2, %fa3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
{st_h2}

    ld.global.nc.f32 %cb0, [%rd4 + 12]; ld.global.nc.f32 %cb1, [%rd4 + 28];
    ld.global.nc.f32 %cb2, [%rd4 + 44]; ld.global.nc.f32 %cb3, [%rd4 + 60];
    mul.f32 %ou0, %ps3, %fa0; mul.f32 %ou1, %ps3, %fa1; mul.f32 %ou2, %ps3, %fa2; mul.f32 %ou3, %ps3, %fa3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
{st_h3}

{lbl}_EX:
    ret;
}}

"#,
    );
}

/// 17 & 18. `dsv41_mqa_prefill_e4m3_64h_bn32_f32` (512 thr, 64 heads/CTA, 1x Spark) and
/// `dsv41_mqa_prefill_e4m3_32h_bn32_f32` (256 thr, 32 heads/CTA, 2x Spark TP=2).
/// Lean 4 Theorem 11.2:
/// - Shares `s_k[32][528 B]` (`16,896 B`) for BOTH `QK^T` and `P @ V` via zero-SMEM `4x4`
///   in-register `shfl.bfly + prmt` byte transpose (`33,540 B` / `25,348 B` total SMEM -> >=2 CTAs/SM!).
/// - Per-128-elem Q scale + per-key K/V scale folded into `P_eff = P * k_scale` + per-head `p_scale`
///   makes BOTH `QK^T` and `P @ V` overflow/underflow-proof at 181 TFLOP/s GB10 FP8 TC!
fn emit_mqa_prefill_e4m3_bn32(
    out: &mut String,
    entry: &str,
    lbl: &str,
    heads_per_cta: u32,
    f16_io: bool,
) {
    let n_wg = heads_per_cta / 16;
    let n_warps = n_wg * 4;
    let keys_per_warp = 32 / n_warps;
    let head_shift = if heads_per_cta == 64 { 6 } else { 5 };
    let s_red_elems = n_wg * 1024;
    let f_regs = if f16_io { 8 } else { 18 };
    let hf_decl = if f16_io {
        "    .reg .u16 %rs<4>;\n    .reg .f16 %hf<4>;\n"
    } else {
        ""
    };
    let q_head_sh = if f16_io { 10 } else { 11 };
    let q_w_sh = if f16_io { 8 } else { 9 };
    let q_r_sh = if f16_io { 3 } else { 4 };
    let q_h8_off = if f16_io { 8192 } else { 16384 };
    let kv_row_sh = if f16_io { 10 } else { 11 };
    let kv_lane_sh = if f16_io { 5 } else { 6 };
    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         \x20   .param .u64 p_q_all,\n\
         \x20   .param .u64 p_w_ring,\n\
         \x20   .param .u64 p_comp,\n\
         \x20   .param .u64 p_c_idx_base,\n\
         \x20   .param .u64 p_sink,\n\
         \x20   .param .u64 p_out_all,\n\
         \x20   .param .u32 p_base_pos,\n\
         \x20   .param .u32 p_sliding_window,\n\
         \x20   .param .u32 p_ring_size,\n\
         \x20   .param .u32 p_idx_stride_elems,\n\
         \x20   .param .u64 p_n_comp_lo,\n\
         \x20   .param .u64 p_n_comp_hi,\n\
         \x20   .param .u32 p_num_heads,\n\
         \x20   .param .u32 p_head_dim,\n\
         \x20   .param .u32 p_pos_step,\n\
         \x20   .param .u64 p_inv_cos,\n\
         \x20   .param .u64 p_inv_sin,\n\
         \x20   .param .u64 p_ubo,\n\
         \x20   .param .u32 p_ubo_ncomp_off\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8  s_k[16896];\n\
         \x20   .shared .align 16 .f32 s_red[{s_red_elems}];\n\
         \x20   .shared .align 16 .f32 s_ksc[32];\n\
         \x20   .shared .align 4  .s32 s_idx[32];\n\
         \x20   .shared .align 4  .u32 s_vmask[1];\n\
         \x20   .reg .pred %p<14>;\n\
         {hf_decl}\
         \x20   .reg .u32 %r<56>;\n\
         \x20   .reg .u32 %r_sk_qk, %r_sk_pv0, %r_red_w, %r_red_r, %r_ksc_p;\n\
         \x20   .reg .u32 %rm_p1, %rm_p2, %rm_ca, %r_src0, %r_src1, %r_t0, %r_t1, %r_u0, %r_u1;\n\
         \x20   .reg .s32 %si<2>;\n\
         \x20   .reg .u64 %rd<26>;\n\
         \x20   .reg .b16 %eb<2>;\n\
         \x20   .reg .b32 %qa<16>, %mb<2>, %pa<4>, %pk0;\n\
         \x20   .reg .f32 %o<64>;\n\
         \x20   .reg .f32 %d<4>, %e<4>, %g<4>, %h<4>;\n\
         \x20   .reg .f32 %f<{f_regs}>;\n\
         \x20   .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;\n\
         \x20   .reg .f32 %qsc0, %qsc1, %psc0, %psc1, %ipsc0, %ipsc1;\n\
         \n\
         \x20   ld.param.u64 %rd0,  [p_q_all];\n\
         \x20   ld.param.u64 %rd4,  [p_sink];\n\
         \x20   ld.param.u32 %r10,  [p_base_pos];\n\
         \x20   ld.param.u32 %r11,  [p_sliding_window];\n\
         \x20   ld.param.u64 %rd14, [p_n_comp_lo];\n\
         \x20   ld.param.u64 %rd15, [p_n_comp_hi];\n\
         \x20   ld.param.u32 %r13,  [p_num_heads];\n\
         \x20   ld.param.u32 %r14,  [p_pos_step];\n\
         \x20   ld.param.u64 %rd20, [p_ubo];\n\
         \x20   ld.param.u32 %r18,  [p_ubo_ncomp_off];\n\
         \n\
         \x20   setp.ne.u64 %p6, %rd20, 0;\n\
         \x20   @%p6 ld.global.nc.u32 %r10, [%rd20];\n\
         \n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7;          // wg 0..n_wg-1\n\
         \x20   and.b32 %r42, %r23, 127;        // tid_in_wg\n\
         \x20   shr.u32 %r24, %r42, 5;          // w_in_wg 0..3 (d_chunk)\n\
         \x20   and.b32 %r6,  %r23, 31;         // lane 0..31\n\
         \x20   shr.u32 %r25, %r6, 2;           // g 0..7\n\
         \x20   and.b32 %r26, %r6, 3;           // r 0..3\n\
         \n\
         \x20   mov.u32 %r5,  %ctaid.x;\n\
         \x20   shl.b32 %r5,  %r5, {head_shift};\n\
         \x20   shl.b32 %r44, %r41, 4;\n\
         \x20   or.b32  %r5,  %r5, %r44;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \n\
         \x20   setp.eq.u32 %p4, %r14, 0;\n\
         \x20   @%p4 bra {lbl}_BIDIR;\n\
         \x20   add.u32 %r16, %r10, %r15;\n\
         \x20   sub.u32 %r17, %r11, 1;\n\
         \x20   setp.gt.u32 %p5, %r16, %r17;\n\
         \x20   sub.u32 %r0, %r16, %r17;\n\
         \x20   selp.u32 %r0, %r0, 0, %p5;\n\
         \x20   add.u32 %r1, %r16, 1;\n\
         \x20   bra {lbl}_NCOMP;\n\
         {lbl}_BIDIR:\n\
         \x20   setp.gt.u32 %p5, %r10, %r11;\n\
         \x20   sub.u32 %r0, %r10, %r11;\n\
         \x20   selp.u32 %r0, %r0, 0, %p5;\n\
         \x20   mov.u32 %r1, %r10;\n\
         \n\
         {lbl}_NCOMP:\n\
         \x20   setp.ne.u64 %p6, %rd20, 0;\n\
         \x20   setp.ne.u32 %p7, %r18, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra {lbl}_NCOMP_IMM;\n\
         \x20   shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;\n\
         \x20   cvt.u64.u32 %rd21, %r19; add.u64 %rd21, %rd20, %rd21;\n\
         \x20   ld.global.nc.u32 %r3, [%rd21];\n\
         \x20   bra {lbl}_NCOMP_DONE;\n\
         {lbl}_NCOMP_IMM:\n\
         \x20   setp.lt.u32 %p3, %r15, 4;\n\
         \x20   selp.u64 %rd16, %rd14, %rd15, %p3;\n\
         \x20   and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;\n\
         \x20   shr.u64 %rd16, %rd16, %r16; cvt.u32.u64 %r3, %rd16; and.b32 %r3, %r3, 0xFFFF;\n\
         {lbl}_NCOMP_DONE:\n\
         \n\
         \x20   // Load Q for heads h0 = r5+g, h1 = r5+g+8, d = w*128 + [0..128) -> 2-pass L1-cached per-128 E4M3!\n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, {q_head_sh};\n\
         \x20   shl.b32 %r19, %r24, {q_w_sh};\n\
         \x20   shl.b32 %r20, %r26, {q_r_sh};\n\
         \x20   add.u32 %r21, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r21; add.u64 %rd7, %rd6, %rd7; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   add.u64 %rd9, %rd7, {q_h8_off};\n\
         \x20   mov.f32 %qsc0, 0.0; mov.f32 %qsc1, 0.0;\n"
    );
    for ki in 0..4u32 {
        if f16_io {
            let o0 = ki * 64;
            let o1 = o0 + 32;
            let _ = write!(
                out,
                "    ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o0}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o1}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
                 \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc0,%qsc0,%f0;\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o0}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o1}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
                 \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc1,%qsc1,%f0;\n"
            );
        } else {
            let o0 = ki * 128;
            let o1 = o0 + 64;
            let _ = write!(
                out,
                "    ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd7 + {o0}]; ld.global.nc.v4.f32 {{%f4,%f5,%f6,%f7}}, [%rd7 + {o1}];\n\
                 \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc0,%qsc0,%f0;\n\
                 \x20   ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd9 + {o0}]; ld.global.nc.v4.f32 {{%f4,%f5,%f6,%f7}}, [%rd9 + {o1}];\n\
                 \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
                 \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc1,%qsc1,%f0;\n"
            );
        }
    }
    let _ = write!(
        out,
        "    shfl.sync.bfly.b32 %f0, %qsc0, 1, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc0, 2, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 1, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 2, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   mul.f32 %qsc0, %qsc0, 0f3b800000; max.f32 %qsc0, %qsc0, 0f358637bd; rcp.approx.ftz.f32 %ipsc0, %qsc0;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3b800000; max.f32 %qsc1, %qsc1, 0f358637bd; rcp.approx.ftz.f32 %ipsc1, %qsc1;\n"
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        if f16_io {
            let o0 = ki * 64;
            let o1 = o0 + 32;
            let _ = write!(
                out,
                "    ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o0}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a0}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o0}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a1}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o1}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a2}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o1}];\n\
                 \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                 \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                 \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                 \x20   mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a3}, {{%eb0,%eb1}};\n"
            );
        } else {
            let o0 = ki * 128;
            let o1 = o0 + 64;
            let _ = write!(
                out,
                "    ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd7 + {o0}]; mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a0}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd9 + {o0}]; mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a1}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd7 + {o1}]; mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a2}, {{%eb0,%eb1}};\n\
                 \x20   ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}}, [%rd9 + {o1}]; mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a3}, {{%eb0,%eb1}};\n"
            );
        }
    }
    let _ = write!(
        out,
        "    // Fold 1/sqrt(512) directly into qsc0/qsc1!\n\
         \x20   mul.f32 %qsc0, %qsc0, 0f3D3504F3;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3D3504F3;\n\
         \x20   cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
         \x20   ld.global.nc.f32 %mc0, [%rd10 +  0];\n\
         \x20   ld.global.nc.f32 %mc1, [%rd10 + 32];\n\
         \x20   mov.f32 %lc0, 1.0; mov.f32 %lc1, 1.0;\n"
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    let _ = write!(
        out,
        "    mov.u32 %r43, 0;\n\
         \x20   mov.u32 %r7, %r0;\n\
         {lbl}_PHASE_CHECK:\n\
         \x20   setp.eq.u32 %p0, %r43, 0;\n\
         \x20   @%p0 bra {lbl}_WIN_HEAD;\n\
         \x20   setp.ge.u32 %p0, %r7, %r3;\n\
         \x20   @%p0 bra {lbl}_STORE;\n\
         \x20   bra {lbl}_LOAD_COMP;\n\
         \n\
         {lbl}_WIN_HEAD:\n\
         \x20   setp.ge.u32 %p0, %r7, %r1;\n\
         \x20   @!%p0 bra {lbl}_LOAD_WIN;\n\
         \x20   mov.u32 %r43, 1; mov.u32 %r7, 0;\n\
         \x20   setp.ge.u32 %p0, %r7, %r3;\n\
         \x20   @%p0 bra {lbl}_STORE;\n\
         \x20   bra {lbl}_LOAD_COMP;\n\
         \n\
         {lbl}_LOAD_WIN:\n\
         \x20   ld.param.u64 %rd1, [p_w_ring];\n\
         \x20   ld.param.u32 %r22, [p_ring_size]; sub.u32 %r22, %r22, 1;\n\
         \x20   mov.u32 %r23, %tid.x; shr.u32 %r45, %r23, 5; and.b32 %r6, %r23, 31;\n\
         \x20   cvt.u64.u32 %rd25, %r6; shl.b64 %rd25, %rd25, {kv_lane_sh};\n\
         \x20   sub.u32 %r32, %r1, %r7; min.u32 %r32, %r32, 32;\n\
         \x20   mov.u32 %r33, 1; shl.b32 %r34, %r33, %r32; sub.u32 %r34, %r34, 1;\n\
         \x20   setp.ge.u32 %p1, %r32, 32; selp.u32 %r40, 0xFFFFFFFF, %r34, %p1;\n"
    );
    // Helper closure-style loop for cooperative 1-warp-per-key quantization into s_k & s_ksc
    let emit_kv_quant_body = |out: &mut String, mode: u32| {
        for it in 0..keys_per_warp {
            let k_add = it * n_warps;
            let _ = write!(
                out,
                "    add.u32 %r35, %r45, {k_add};\n"
            );
            match mode {
                0 => {
                    let _ = write!(
                        out,
                        "    setp.lt.u32 %p1, %r35, %r32;\n\
                         \x20   add.u32 %r36, %r7, %r35; and.b32 %r37, %r36, %r22;\n\
                         \x20   cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, {kv_row_sh}; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;\n"
                    );
                }
                1 => {
                    let _ = write!(
                        out,
                        "    shl.b32 %r36, %r35, 2; mov.u32 %r37, s_idx; add.u32 %r37, %r37, %r36;\n\
                         \x20   ld.shared.s32 %si0, [%r37]; setp.ge.s32 %p1, %si0, 0;\n\
                         \x20   cvt.u64.s32 %rd10, %si0; shl.b64 %rd10, %rd10, {kv_row_sh}; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n"
                    );
                }
                _ => {
                    let _ = write!(
                        out,
                        "    setp.lt.u32 %p1, %r35, %r32;\n\
                         \x20   add.u32 %r36, %r7, %r35;\n\
                         \x20   cvt.u64.u32 %rd10, %r36; shl.b64 %rd10, %rd10, {kv_row_sh}; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;\n"
                    );
                }
            }
            if f16_io {
                // Wave F3 (Lean 4 Theorem 15.3): Pack 16 FP16 K/V into 8 dead regs (%pa0..3, %mb0..1, %r_t0..1)
                // -> eliminates %f8..%f17 (drops live peak <= 128 regs = 2 CTAs/SM on GB10!).
                let _ = write!(
                    out,
                    "    mov.b32 %pa0,0; mov.b32 %pa1,0; mov.b32 %pa2,0; mov.b32 %pa3,0;\n\
                     \x20   mov.b32 %mb0,0; mov.b32 %mb1,0; mov.u32 %r_t0,0; mov.u32 %r_t1,0;\n\
                     \x20   @%p1 ld.global.nc.v4.b32 {{%pa0,%pa1,%pa2,%pa3}}, [%rd10 +  0];\n\
                     \x20   @%p1 ld.global.nc.v4.b32 {{%mb0,%mb1,%r_t0,%r_t1}}, [%rd10 + 16];\n\
                     \x20   mov.f32 %f6, 0.0;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %pa0; mov.b32 {{%rs2,%rs3}}, %pa1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; abs.f32 %f0,%f0; max.f32 %f6,%f6,%f0;\n\
                     \x20   mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1; abs.f32 %f1,%f1; max.f32 %f6,%f6,%f1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; abs.f32 %f2,%f2; max.f32 %f6,%f6,%f2;\n\
                     \x20   mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3; abs.f32 %f3,%f3; max.f32 %f6,%f6,%f3;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %pa2; mov.b32 {{%rs2,%rs3}}, %pa3;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; abs.f32 %f0,%f0; max.f32 %f6,%f6,%f0;\n\
                     \x20   mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1; abs.f32 %f1,%f1; max.f32 %f6,%f6,%f1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; abs.f32 %f2,%f2; max.f32 %f6,%f6,%f2;\n\
                     \x20   mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3; abs.f32 %f3,%f3; max.f32 %f6,%f6,%f3;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %mb0; mov.b32 {{%rs2,%rs3}}, %mb1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; abs.f32 %f0,%f0; max.f32 %f6,%f6,%f0;\n\
                     \x20   mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1; abs.f32 %f1,%f1; max.f32 %f6,%f6,%f1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; abs.f32 %f2,%f2; max.f32 %f6,%f6,%f2;\n\
                     \x20   mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3; abs.f32 %f3,%f3; max.f32 %f6,%f6,%f3;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; abs.f32 %f0,%f0; max.f32 %f6,%f6,%f0;\n\
                     \x20   mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1; abs.f32 %f1,%f1; max.f32 %f6,%f6,%f1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; abs.f32 %f2,%f2; max.f32 %f6,%f6,%f2;\n\
                     \x20   mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3; abs.f32 %f3,%f3; max.f32 %f6,%f6,%f3;\n\
                     \x20   shfl.sync.bfly.b32 %f7, %f6, 16, 0x1f, 0xffffffff; max.f32 %f6, %f6, %f7;\n\
                     \x20   shfl.sync.bfly.b32 %f7, %f6,  8, 0x1f, 0xffffffff; max.f32 %f6, %f6, %f7;\n\
                     \x20   shfl.sync.bfly.b32 %f7, %f6,  4, 0x1f, 0xffffffff; max.f32 %f6, %f6, %f7;\n\
                     \x20   shfl.sync.bfly.b32 %f7, %f6,  2, 0x1f, 0xffffffff; max.f32 %f6, %f6, %f7;\n\
                     \x20   shfl.sync.bfly.b32 %f7, %f6,  1, 0x1f, 0xffffffff; max.f32 %f6, %f6, %f7;\n\
                     \x20   mul.f32 %f6, %f6, 0f3b800000; max.f32 %f6, %f6, 0f358637bd; rcp.approx.ftz.f32 %f7, %f6;\n\
                     \x20   setp.eq.u32 %p2, %r6, 0;\n\
                     \x20   shl.b32 %r36, %r35, 2; mov.u32 %r37, s_ksc; add.u32 %r37, %r37, %r36;\n\
                     \x20   @%p2 st.shared.f32 [%r37], %f6;\n\
                     \x20   mul.lo.u32 %r36, %r35, 528; shl.b32 %r37, %r6, 4; add.u32 %r36, %r36, %r37;\n\
                     \x20   mov.u32 %r37, s_k; add.u32 %r37, %r37, %r36;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %pa0; mov.b32 {{%rs2,%rs3}}, %pa1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                     \x20   mul.f32 %f0,%f0,%f7; mul.f32 %f1,%f1,%f7; mul.f32 %f2,%f2,%f7; mul.f32 %f3,%f3,%f7;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  0], %pk0;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %pa2; mov.b32 {{%rs2,%rs3}}, %pa3;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                     \x20   mul.f32 %f0,%f0,%f7; mul.f32 %f1,%f1,%f7; mul.f32 %f2,%f2,%f7; mul.f32 %f3,%f3,%f7;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  4], %pk0;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %mb0; mov.b32 {{%rs2,%rs3}}, %mb1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                     \x20   mul.f32 %f0,%f0,%f7; mul.f32 %f1,%f1,%f7; mul.f32 %f2,%f2,%f7; mul.f32 %f3,%f3,%f7;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  8], %pk0;\n\
                     \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
                     \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
                     \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
                     \x20   mul.f32 %f0,%f0,%f7; mul.f32 %f1,%f1,%f7; mul.f32 %f2,%f2,%f7; mul.f32 %f3,%f3,%f7;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 + 12], %pk0;\n"
                );
            } else {
                let _ = write!(
                    out,
                    "    mov.f32 %f0,0.0; mov.f32 %f1,0.0; mov.f32 %f2,0.0; mov.f32 %f3,0.0;\n\
                     \x20   mov.f32 %f4,0.0; mov.f32 %f5,0.0; mov.f32 %f6,0.0; mov.f32 %f7,0.0;\n\
                     \x20   mov.f32 %f8,0.0; mov.f32 %f9,0.0; mov.f32 %f10,0.0; mov.f32 %f11,0.0;\n\
                     \x20   mov.f32 %f12,0.0; mov.f32 %f13,0.0; mov.f32 %f14,0.0; mov.f32 %f15,0.0;\n\
                     \x20   @%p1 ld.global.nc.v4.f32 {{%f0,%f1,%f2,%f3}},   [%rd10 +  0];\n\
                     \x20   @%p1 ld.global.nc.v4.f32 {{%f4,%f5,%f6,%f7}},   [%rd10 + 16];\n\
                     \x20   @%p1 ld.global.nc.v4.f32 {{%f8,%f9,%f10,%f11}}, [%rd10 + 32];\n\
                     \x20   @%p1 ld.global.nc.v4.f32 {{%f12,%f13,%f14,%f15}}, [%rd10 + 48];\n\
                     \x20   abs.f32 %f16,%f0; abs.f32 %f17,%f1; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f2; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f3; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f4; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f5; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f6; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f7; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f8; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f9; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f10; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f11; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f12; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f13; max.f32 %f16,%f16,%f17;\n\
                     \x20   abs.f32 %f17,%f14; max.f32 %f16,%f16,%f17; abs.f32 %f17,%f15; max.f32 %f16,%f16,%f17;\n\
                     \x20   shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;\n\
                     \x20   shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;\n\
                     \x20   shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;\n\
                     \x20   shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;\n\
                     \x20   shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; max.f32 %f16, %f16, %f17;\n\
                     \x20   mul.f32 %f16, %f16, 0f3b800000; max.f32 %f16, %f16, 0f358637bd; rcp.approx.ftz.f32 %f17, %f16;\n\
                     \x20   setp.eq.u32 %p2, %r6, 0;\n\
                     \x20   shl.b32 %r36, %r35, 2; mov.u32 %r37, s_ksc; add.u32 %r37, %r37, %r36;\n\
                     \x20   @%p2 st.shared.f32 [%r37], %f16;\n\
                     \x20   mul.lo.u32 %r36, %r35, 528; shl.b32 %r37, %r6, 4; add.u32 %r36, %r36, %r37;\n\
                     \x20   mov.u32 %r37, s_k; add.u32 %r37, %r37, %r36;\n\
                     \x20   mul.f32 %f0,%f0,%f17; mul.f32 %f1,%f1,%f17; mul.f32 %f2,%f2,%f17; mul.f32 %f3,%f3,%f17;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  0], %pk0;\n\
                     \x20   mul.f32 %f4,%f4,%f17; mul.f32 %f5,%f5,%f17; mul.f32 %f6,%f6,%f17; mul.f32 %f7,%f7,%f17;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f5,%f4; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f7,%f6; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  4], %pk0;\n\
                     \x20   mul.f32 %f8,%f8,%f17; mul.f32 %f9,%f9,%f17; mul.f32 %f10,%f10,%f17; mul.f32 %f11,%f11,%f17;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f9,%f8; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f11,%f10; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 +  8], %pk0;\n\
                     \x20   mul.f32 %f12,%f12,%f17; mul.f32 %f13,%f13,%f17; mul.f32 %f14,%f14,%f17; mul.f32 %f15,%f15,%f17;\n\
                     \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f13,%f12; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f15,%f14; mov.b32 %pk0, {{%eb0,%eb1}}; st.shared.u32 [%r37 + 12], %pk0;\n"
                );
            }
        }
    };
    emit_kv_quant_body(out, 0);
    let _ = write!(
        out,
        "    bar.sync 0;\n\
         \x20   bra {lbl}_COMPUTE_TILE;\n\
         \n\
         {lbl}_LOAD_COMP:\n\
         \x20   ld.param.u64 %rd2, [p_comp];\n\
         \x20   ld.param.u32 %r12, [p_idx_stride_elems];\n\
         \x20   mov.u32 %r23, %tid.x; shr.u32 %r45, %r23, 5; and.b32 %r6, %r23, 31;\n\
         \x20   cvt.u64.u32 %rd25, %r6; shl.b64 %rd25, %rd25, {kv_lane_sh};\n\
         \x20   setp.eq.u32 %p9, %r12, 0;\n\
         \x20   @%p9 bra {lbl}_LOAD_COMP_IOTA;\n\
         \x20   setp.lt.u32 %p10, %r23, 32;\n\
         \x20   @!%p10 bra {lbl}_C_IDXSYNC;\n\
         \x20   ld.param.u64 %rd3, [p_c_idx_base];\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd17, %r15, %r12; shl.b64 %rd17, %rd17, 2; add.u64 %rd3, %rd3, %rd17;\n\
         \x20   add.u32 %r36, %r7, %r23; setp.lt.u32 %p9, %r36, %r3;\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
         \x20   @%p9 ld.global.nc.s32 %si0, [%rd12];\n\
         \x20   shl.b32 %r37, %r23, 2; mov.u32 %r38, s_idx; add.u32 %r38, %r38, %r37;\n\
         \x20   st.shared.s32 [%r38], %si0;\n\
         \x20   setp.ge.s32 %p1, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 %r40, %p1, 0xffffffff;\n\
         \x20   setp.eq.u32 %p11, %r23, 0;\n\
         \x20   mov.u32 %r38, s_vmask;\n\
         \x20   @%p11 st.shared.u32 [%r38], %r40;\n\
         {lbl}_C_IDXSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r38, s_vmask; ld.shared.u32 %r40, [%r38];\n\
         \x20   setp.eq.u32 %p1, %r40, 0;\n\
         \x20   @%p1 bra {lbl}_TILE_NEXT;\n"
    );
    emit_kv_quant_body(out, 1);
    let _ = write!(
        out,
        "    bar.sync 0;\n\
         \x20   bra {lbl}_COMPUTE_TILE;\n\
         \n\
         {lbl}_LOAD_COMP_IOTA:\n\
         \x20   sub.u32 %r32, %r3, %r7; min.u32 %r32, %r32, 32;\n\
         \x20   mov.u32 %r33, 1; shl.b32 %r34, %r33, %r32; sub.u32 %r34, %r34, 1;\n\
         \x20   setp.ge.u32 %p1, %r32, 32; selp.u32 %r40, 0xFFFFFFFF, %r34, %p1;\n"
    );
    emit_kv_quant_body(out, 2);
    let _ = write!(
        out,
        "    bar.sync 0;\n\
         \n\
         {lbl}_COMPUTE_TILE:\n\
         \x20   mov.u32 %r23, %tid.x; shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3; shl.b32 %r27, %r26, 1;\n\
         \x20   mul.lo.u32 %r29, %r25, 528; shl.b32 %r30, %r24, 7; shl.b32 %r31, %r26, 2;\n\
         \x20   add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;\n\
         \x20   mov.u32 %r_sk_qk, s_k; add.u32 %r_sk_qk, %r_sk_qk, %r29;\n\
         \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
         \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
         \x20   mov.f32 %g0,0.0; mov.f32 %g1,0.0; mov.f32 %g2,0.0; mov.f32 %g3,0.0;\n\
         \x20   mov.f32 %h0,0.0; mov.f32 %h1,0.0; mov.f32 %h2,0.0; mov.f32 %h3,0.0;\n"
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let d_off = ki * 32;
        for (kb, reg) in [(0u32, "d"), (1, "e"), (2, "g"), (3, "h")] {
            let b0 = kb * 4224 + d_off;
            let b1 = b0 + 16;
            let _ = write!(
                out,
                "    ld.shared.b32 %mb0, [%r_sk_qk + {b0}]; ld.shared.b32 %mb1, [%r_sk_qk + {b1}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%{reg}0,%{reg}1,%{reg}2,%{reg}3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%{reg}0,%{reg}1,%{reg}2,%{reg}3}};\n"
            );
        }
    }
    let _ = write!(
        out,
        "    // Apply per-warp Q scale (* 1/sqrt(512)) BEFORE cross-warp sum\n\
         \x20   mul.f32 %d0,%d0,%qsc0; mul.f32 %d1,%d1,%qsc0; mul.f32 %d2,%d2,%qsc1; mul.f32 %d3,%d3,%qsc1;\n\
         \x20   mul.f32 %e0,%e0,%qsc0; mul.f32 %e1,%e1,%qsc0; mul.f32 %e2,%e2,%qsc1; mul.f32 %e3,%e3,%qsc1;\n\
         \x20   mul.f32 %g0,%g0,%qsc0; mul.f32 %g1,%g1,%qsc0; mul.f32 %g2,%g2,%qsc1; mul.f32 %g3,%g3,%qsc1;\n\
         \x20   mul.f32 %h0,%h0,%qsc0; mul.f32 %h1,%h1,%qsc0; mul.f32 %h2,%h2,%qsc1; mul.f32 %h3,%h3,%qsc1;\n\
         \x20   // 2-half cross-warp sum in s_red (8,192 B for 32h -> 25,472 B total SMEM)\n\
         \x20   shl.b32 %r29, %r41, 12; shl.b32 %r30, %r6, 5; add.u32 %r29, %r29, %r30;\n\
         \x20   mov.u32 %r_red_r, s_red; add.u32 %r_red_r, %r_red_r, %r29;\n\
         \x20   shl.b32 %r30, %r24, 10; add.u32 %r_red_w, %r_red_r, %r30;\n\
         \x20   st.shared.v4.f32 [%r_red_w +  0], {{%d0,%d1,%d2,%d3}};\n\
         \x20   st.shared.v4.f32 [%r_red_w + 16], {{%e0,%e1,%e2,%e3}};\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.v4.f32 {{%d0,%d1,%d2,%d3}}, [%r_red_r +    0];\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 1024]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 2048]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 3072]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%e0,%e1,%e2,%e3}}, [%r_red_r +   16];\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 1040]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 2064]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 3088]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   bar.sync 0;\n\
         \x20   st.shared.v4.f32 [%r_red_w +  0], {{%g0,%g1,%g2,%g3}};\n\
         \x20   st.shared.v4.f32 [%r_red_w + 16], {{%h0,%h1,%h2,%h3}};\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.v4.f32 {{%g0,%g1,%g2,%g3}}, [%r_red_r +    0];\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 1024]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 2048]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 3072]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%h0,%h1,%h2,%h3}}, [%r_red_r +   16];\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 1040]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 2064]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r_red_r + 3088]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \n\
         \x20   // Apply per-key k_scale[0..31] from SMEM (saves 8 live regs!)\n\
         \x20   shl.b32 %r29, %r27, 2; mov.u32 %r_ksc_p, s_ksc; add.u32 %r_ksc_p, %r_ksc_p, %r29;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p +  0]; ld.shared.f32 %f1, [%r_ksc_p +  4];\n\
         \x20   mul.f32 %d0,%d0,%f0; mul.f32 %d1,%d1,%f1; mul.f32 %d2,%d2,%f0; mul.f32 %d3,%d3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 32]; ld.shared.f32 %f1, [%r_ksc_p + 36];\n\
         \x20   mul.f32 %e0,%e0,%f0; mul.f32 %e1,%e1,%f1; mul.f32 %e2,%e2,%f0; mul.f32 %e3,%e3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 64]; ld.shared.f32 %f1, [%r_ksc_p + 68];\n\
         \x20   mul.f32 %g0,%g0,%f0; mul.f32 %g1,%g1,%f1; mul.f32 %g2,%g2,%f0; mul.f32 %g3,%g3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 96]; ld.shared.f32 %f1, [%r_ksc_p + 100];\n\
         \x20   mul.f32 %h0,%h0,%f0; mul.f32 %h1,%h1,%f1; mul.f32 %h2,%h2,%f0; mul.f32 %h3,%h3,%f1;\n\
         \n\
         \x20   // Valid mask predicates (8 keys per lane)\n\
         \x20   shr.u32 %r36, %r40, %r27;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p4,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p5,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p6,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p7,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p8,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p9,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p10, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p11, %r37, 0;\n\
         \n\
         \x20   @!%p4  mov.f32 %d0, 0fFF7FFFFF; @!%p4  mov.f32 %d2, 0fFF7FFFFF;\n\
         \x20   @!%p5  mov.f32 %d1, 0fFF7FFFFF; @!%p5  mov.f32 %d3, 0fFF7FFFFF;\n\
         \x20   @!%p6  mov.f32 %e0, 0fFF7FFFFF; @!%p6  mov.f32 %e2, 0fFF7FFFFF;\n\
         \x20   @!%p7  mov.f32 %e1, 0fFF7FFFFF; @!%p7  mov.f32 %e3, 0fFF7FFFFF;\n\
         \x20   @!%p8  mov.f32 %g0, 0fFF7FFFFF; @!%p8  mov.f32 %g2, 0fFF7FFFFF;\n\
         \x20   @!%p9  mov.f32 %g1, 0fFF7FFFFF; @!%p9  mov.f32 %g3, 0fFF7FFFFF;\n\
         \x20   @!%p10 mov.f32 %h0, 0fFF7FFFFF; @!%p10 mov.f32 %h2, 0fFF7FFFFF;\n\
         \x20   @!%p11 mov.f32 %h1, 0fFF7FFFFF; @!%p11 mov.f32 %h3, 0fFF7FFFFF;\n\
         \n\
         \x20   max.f32 %f0,%d0,%d1; max.f32 %f1,%e0,%e1; max.f32 %f2,%g0,%g1; max.f32 %f3,%h0,%h1;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %mn0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   max.f32 %mn0, %mc0, %mn0;\n\
         \n\
         \x20   max.f32 %f0,%d2,%d3; max.f32 %f1,%e2,%e3; max.f32 %f2,%g2,%g3; max.f32 %f3,%h2,%h3;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %mn1,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f0;\n\
         \x20   max.f32 %mn1, %mc1, %mn1;\n\
         \n\
         \x20   sub.f32 %al0,%mc0,%mn0; mul.f32 %al0,%al0,0f3FB8AA3B; ex2.approx.f32 %al0,%al0;\n\
         \x20   sub.f32 %al1,%mc1,%mn1; mul.f32 %al1,%al1,0f3FB8AA3B; ex2.approx.f32 %al1,%al1;\n\
         \n\
         \x20   sub.f32 %d0,%d0,%mn0; mul.f32 %d0,%d0,0f3FB8AA3B; ex2.approx.f32 %d0,%d0; @!%p4  mov.f32 %d0,0.0;\n\
         \x20   sub.f32 %d1,%d1,%mn0; mul.f32 %d1,%d1,0f3FB8AA3B; ex2.approx.f32 %d1,%d1; @!%p5  mov.f32 %d1,0.0;\n\
         \x20   sub.f32 %e0,%e0,%mn0; mul.f32 %e0,%e0,0f3FB8AA3B; ex2.approx.f32 %e0,%e0; @!%p6  mov.f32 %e0,0.0;\n\
         \x20   sub.f32 %e1,%e1,%mn0; mul.f32 %e1,%e1,0f3FB8AA3B; ex2.approx.f32 %e1,%e1; @!%p7  mov.f32 %e1,0.0;\n\
         \x20   sub.f32 %g0,%g0,%mn0; mul.f32 %g0,%g0,0f3FB8AA3B; ex2.approx.f32 %g0,%g0; @!%p8  mov.f32 %g0,0.0;\n\
         \x20   sub.f32 %g1,%g1,%mn0; mul.f32 %g1,%g1,0f3FB8AA3B; ex2.approx.f32 %g1,%g1; @!%p9  mov.f32 %g1,0.0;\n\
         \x20   sub.f32 %h0,%h0,%mn0; mul.f32 %h0,%h0,0f3FB8AA3B; ex2.approx.f32 %h0,%h0; @!%p10 mov.f32 %h0,0.0;\n\
         \x20   sub.f32 %h1,%h1,%mn0; mul.f32 %h1,%h1,0f3FB8AA3B; ex2.approx.f32 %h1,%h1; @!%p11 mov.f32 %h1,0.0;\n\
         \n\
         \x20   sub.f32 %d2,%d2,%mn1; mul.f32 %d2,%d2,0f3FB8AA3B; ex2.approx.f32 %d2,%d2; @!%p4  mov.f32 %d2,0.0;\n\
         \x20   sub.f32 %d3,%d3,%mn1; mul.f32 %d3,%d3,0f3FB8AA3B; ex2.approx.f32 %d3,%d3; @!%p5  mov.f32 %d3,0.0;\n\
         \x20   sub.f32 %e2,%e2,%mn1; mul.f32 %e2,%e2,0f3FB8AA3B; ex2.approx.f32 %e2,%e2; @!%p6  mov.f32 %e2,0.0;\n\
         \x20   sub.f32 %e3,%e3,%mn1; mul.f32 %e3,%e3,0f3FB8AA3B; ex2.approx.f32 %e3,%e3; @!%p7  mov.f32 %e3,0.0;\n\
         \x20   sub.f32 %g2,%g2,%mn1; mul.f32 %g2,%g2,0f3FB8AA3B; ex2.approx.f32 %g2,%g2; @!%p8  mov.f32 %g2,0.0;\n\
         \x20   sub.f32 %g3,%g3,%mn1; mul.f32 %g3,%g3,0f3FB8AA3B; ex2.approx.f32 %g3,%g3; @!%p9  mov.f32 %g3,0.0;\n\
         \x20   sub.f32 %h2,%h2,%mn1; mul.f32 %h2,%h2,0f3FB8AA3B; ex2.approx.f32 %h2,%h2; @!%p10 mov.f32 %h2,0.0;\n\
         \x20   sub.f32 %h3,%h3,%mn1; mul.f32 %h3,%h3,0f3FB8AA3B; ex2.approx.f32 %h3,%h3; @!%p11 mov.f32 %h3,0.0;\n\
         \n\
         \x20   add.f32 %f0,%d0,%d1; add.f32 %f1,%e0,%e1; add.f32 %f2,%g0,%g1; add.f32 %f3,%h0,%h1;\n\
         \x20   add.f32 %f0,%f0,%f1; add.f32 %f2,%f2,%f3; add.f32 %f0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,1,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,2,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   fma.rn.f32 %lc0,%lc0,%al0,%f0; mov.f32 %mc0,%mn0;\n\
         \n\
         \x20   add.f32 %f0,%d2,%d3; add.f32 %f1,%e2,%e3; add.f32 %f2,%g2,%g3; add.f32 %f3,%h2,%h3;\n\
         \x20   add.f32 %f0,%f0,%f1; add.f32 %f2,%f2,%f3; add.f32 %f0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,1,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,2,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   fma.rn.f32 %lc1,%lc1,%al1,%f0; mov.f32 %mc1,%mn1;\n\
         \n\
         \x20   // P_eff = P * k_scale (reload from SMEM s_ksc!) -> per-head p_scale -> E4M3 -> C->A permute!\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p +  0]; ld.shared.f32 %f1, [%r_ksc_p +  4];\n\
         \x20   mul.f32 %d0,%d0,%f0; mul.f32 %d1,%d1,%f1; mul.f32 %d2,%d2,%f0; mul.f32 %d3,%d3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 32]; ld.shared.f32 %f1, [%r_ksc_p + 36];\n\
         \x20   mul.f32 %e0,%e0,%f0; mul.f32 %e1,%e1,%f1; mul.f32 %e2,%e2,%f0; mul.f32 %e3,%e3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 64]; ld.shared.f32 %f1, [%r_ksc_p + 68];\n\
         \x20   mul.f32 %g0,%g0,%f0; mul.f32 %g1,%g1,%f1; mul.f32 %g2,%g2,%f0; mul.f32 %g3,%g3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 96]; ld.shared.f32 %f1, [%r_ksc_p + 100];\n\
         \x20   mul.f32 %h0,%h0,%f0; mul.f32 %h1,%h1,%f1; mul.f32 %h2,%h2,%f0; mul.f32 %h3,%h3,%f1;\n\
         \x20   max.f32 %f0,%d0,%d1; max.f32 %f1,%e0,%e1; max.f32 %f2,%g0,%g1; max.f32 %f3,%h0,%h1;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %psc0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc0,1,0x1f,0xffffffff; max.f32 %psc0,%psc0,%f0;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc0,2,0x1f,0xffffffff; max.f32 %psc0,%psc0,%f0;\n\
         \x20   mul.f32 %psc0,%psc0,0f3b800000; max.f32 %psc0,%psc0,0f358637bd; rcp.approx.ftz.f32 %ipsc0,%psc0;\n\
         \x20   max.f32 %f0,%d2,%d3; max.f32 %f1,%e2,%e3; max.f32 %f2,%g2,%g3; max.f32 %f3,%h2,%h3;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %psc1,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc1,1,0x1f,0xffffffff; max.f32 %psc1,%psc1,%f0;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc1,2,0x1f,0xffffffff; max.f32 %psc1,%psc1,%f0;\n\
         \x20   mul.f32 %psc1,%psc1,0f3b800000; max.f32 %psc1,%psc1,0f358637bd; rcp.approx.ftz.f32 %ipsc1,%psc1;\n\
         \x20   mul.f32 %d0,%d0,%ipsc0; mul.f32 %d1,%d1,%ipsc0; mul.f32 %e0,%e0,%ipsc0; mul.f32 %e1,%e1,%ipsc0;\n\
         \x20   mul.f32 %g0,%g0,%ipsc0; mul.f32 %g1,%g1,%ipsc0; mul.f32 %h0,%h0,%ipsc0; mul.f32 %h1,%h1,%ipsc0;\n\
         \x20   mul.f32 %d2,%d2,%ipsc1; mul.f32 %d3,%d3,%ipsc1; mul.f32 %e2,%e2,%ipsc1; mul.f32 %e3,%e3,%ipsc1;\n\
         \x20   mul.f32 %g2,%g2,%ipsc1; mul.f32 %g3,%g3,%ipsc1; mul.f32 %h2,%h2,%ipsc1; mul.f32 %h3,%h3,%ipsc1;\n\
         \x20   shl.b32 %r29, %r25, 2; and.b32 %r30, %r26, 1; shl.b32 %r30, %r30, 1;\n\
         \x20   or.b32 %r_src0, %r29, %r30; or.b32 %r_src1, %r_src0, 1;\n\
         \x20   setp.lt.u32 %p0, %r26, 2; selp.u32 %rm_ca, 0x5410, 0x7632, %p0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%d1,%d0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%e1,%e0; mov.b32 %r_t0, {{%eb0,%eb1}};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa0, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%d3,%d2; cvt.rn.satfinite.e4m3x2.f32 %eb1,%e3,%e2; mov.b32 %r_t0, {{%eb0,%eb1}};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa1, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%g1,%g0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%h1,%h0; mov.b32 %r_t0, {{%eb0,%eb1}};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa2, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%g3,%g2; cvt.rn.satfinite.e4m3x2.f32 %eb1,%h3,%h2; mov.b32 %r_t0, {{%eb0,%eb1}};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa3, %r_u0, %r_u1, %rm_ca;\n\
         \x20   // P@V 4x4 transpose B-read base + permute masks\n\
         \x20   shl.b32 %r29, %r26, 2; and.b32 %r31, %r25, 3; add.u32 %r29, %r29, %r31;\n\
         \x20   mul.lo.u32 %r29, %r29, 528; shl.b32 %r30, %r24, 7; add.u32 %r29, %r29, %r30;\n\
         \x20   and.b32 %r31, %r25, 4; add.u32 %r29, %r29, %r31;\n\
         \x20   mov.u32 %r_sk_pv0, s_k; add.u32 %r_sk_pv0, %r_sk_pv0, %r29;\n\
         \x20   and.b32 %r29, %r25, 1; setp.eq.u32 %p0, %r29, 0; selp.u32 %rm_p1, 0x6240, 0x3715, %p0;\n\
         \x20   and.b32 %r29, %r25, 2; setp.eq.u32 %p0, %r29, 0; selp.u32 %rm_p2, 0x5410, 0x3276, %p0;\n\n"
    );
    // P @ V via 16 mma.m16n8k32 with zero-SMEM 4x4 in-register transpose of s_k!
    for nj in 0..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 8;
        let off1 = off + 8448;
        let _ = write!(
            out,
            "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1;\n\
             \x20   ld.shared.u32 %r_t0, [%r_sk_pv0 + {off}]; shfl.sync.bfly.b32 %r_t1, %r_t0, 4, 0x1f, 0xffffffff; prmt.b32 %r_t0, %r_t0, %r_t1, %rm_p1;\n\
             \x20   shfl.sync.bfly.b32 %r_t1, %r_t0, 8, 0x1f, 0xffffffff; prmt.b32 %mb0, %r_t0, %r_t1, %rm_p2;\n\
             \x20   ld.shared.u32 %r_t0, [%r_sk_pv0 + {off1}]; shfl.sync.bfly.b32 %r_t1, %r_t0, 4, 0x1f, 0xffffffff; prmt.b32 %r_t0, %r_t0, %r_t1, %rm_p1;\n\
             \x20   shfl.sync.bfly.b32 %r_t1, %r_t0, 8, 0x1f, 0xffffffff; prmt.b32 %mb1, %r_t0, %r_t1, %rm_p2;\n\
             \x20   mov.f32 %f0,0.0; mov.f32 %f1,0.0; mov.f32 %f2,0.0; mov.f32 %f3,0.0;\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%f0,%f1,%f2,%f3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb0,%mb1}}, {{%f0,%f1,%f2,%f3}};\n\
             \x20   fma.rn.f32 %o{o0},%f0,%psc0,%o{o0}; fma.rn.f32 %o{o1},%f1,%psc0,%o{o1}; fma.rn.f32 %o{o2},%f2,%psc1,%o{o2}; fma.rn.f32 %o{o3},%f3,%psc1,%o{o3};\n"
        );
    }
    let _ = write!(
        out,
        "{lbl}_TILE_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r7, %r7, 32;\n\
         \x20   bra {lbl}_PHASE_CHECK;\n\
         \n\
         {lbl}_STORE:\n\
         \x20   ld.param.u64 %rd5, [p_out_all];\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r23, %tid.x; shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3; shl.b32 %r27, %r26, 1;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {head_shift}; shl.b32 %r44, %r41, 4; or.b32 %r5, %r5, %r44;\n\
         \x20   add.u32 %r28, %r5, %r25; mov.u32 %r15, %ctaid.y;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28; cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, {q_head_sh};\n\
         \x20   shl.b32 %r19, %r24, {q_w_sh}; shl.b32 %r20, %r27, {o_t_sh}; add.u32 %r21, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd8, %r21; add.u64 %rd8, %rd6, %rd8; add.u64 %rd8, %rd5, %rd8;\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n\
         \x20   add.u64 %rd9, %rd8, {q_h8_off};\n",
        o_t_sh = if f16_io { 1 } else { 2 },
    );
    for nj in 0..8u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        if f16_io {
            let off = nj * 16;
            let _ = write!(
                out,
                "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; cvt.rn.f16x2.f32 %pk0,%o{o1},%o{o0}; st.global.u32 [%rd8 + {off}], %pk0;\n\
                 \x20   mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1; cvt.rn.f16x2.f32 %pk0,%o{o3},%o{o2}; st.global.u32 [%rd9 + {off}], %pk0;\n"
            );
        } else {
            let off = nj * 32;
            let _ = write!(
                out,
                "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; st.global.v2.f32 [%rd8 + {off}], {{%o{o0},%o{o1}}};\n\
                 \x20   mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1; st.global.v2.f32 [%rd9 + {off}], {{%o{o2},%o{o3}}};\n"
            );
        }
    }
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let _ = write!(
            out,
            "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1;\n"
        );
    }
    let _ = write!(
        out,
        "    ld.param.u64 %rd18, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd19, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd18, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra {lbl}_STORE_TAIL;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd20, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd20, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd20];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;\n\
         \x20   add.u64 %rd22, %rd18, %rd21; add.u64 %rd23, %rd19, %rd21;\n"
    );
    for j in 0..8u32 {
        let o0 = 32 + j * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd22 + {off}]; ld.global.nc.f32 %f1, [%rd23 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4,%o{o0},%f0; fma.rn.f32 %f4,%o{o1},%f1,%f4; mul.f32 %f5,%o{o1},%f0; fma.rn.f32 %f5,%o{o0},%f2,%f5; mov.f32 %o{o0},%f4; mov.f32 %o{o1},%f5;\n\
             \x20   mul.f32 %f4,%o{o2},%f0; fma.rn.f32 %f4,%o{o3},%f1,%f4; mul.f32 %f5,%o{o3},%f0; fma.rn.f32 %f5,%o{o2},%f2,%f5; mov.f32 %o{o2},%f4; mov.f32 %o{o3},%f5;\n"
        );
    }
    let _ = write!(out, "{lbl}_STORE_TAIL:\n");
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        if f16_io {
            let off = nj * 16;
            let _ = write!(
                out,
                "    cvt.rn.f16x2.f32 %pk0,%o{o1},%o{o0}; st.global.u32 [%rd8 + {off}], %pk0;\n\
                 \x20   cvt.rn.f16x2.f32 %pk0,%o{o3},%o{o2}; st.global.u32 [%rd9 + {off}], %pk0;\n"
            );
        } else {
            let off = nj * 32;
            let _ = write!(
                out,
                "    st.global.v2.f32 [%rd8 + {off}], {{%o{o0},%o{o1}}};\n\
                 \x20   st.global.v2.f32 [%rd9 + {off}], {{%o{o2},%o{o3}}};\n"
            );
        }
    }
    out.push_str("    ret;\n}\n\n");
}

/// 19 & 20. `BM=128, BN=128, BK=64` 8-warp (4x2) 2-stage `cp.async` SMEM-dequant FP8 routed MoE prefill!
/// Lean 4 Theorem 11.3:
/// - ZERO DRAM weight writeback (`1.55 bpw` trellis = `6.6 MiB/exp` vs `33.75 MiB` `vram_l2` = 5.1x less DRAM!),
/// - `34,816 B` SMEM (`s_mem[32768] + s_tile[2048]` -> 2 CTAs/SM), ZERO splitting up to `M=128`,
/// - `w2_scatter` (`dual=false`) fuses 2-pass `Had128(d_w2_svh) * d_rw + scatter_slot` directly inside
///   dead `s_mem[32768]`, completely eliminating `d_y_rot` (`40.2 GB` DRAM) and Step 5 `scatter_slot`!
/// Grid = (`n_blocks / 8`, `dual ? 2 : 1`, `num_experts`), Block = 256.
fn emit_pf_128x128_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool, bf16_out: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_e4m3,\n\
         \x20   .param .u64 p_x1_e4m3,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_e4m3,\n\
         \x20   .param .u64 p_sc,\n\
         \x20   .param .u64 p_tok_idx,\n\
         \x20   .param .u64 p_rk,\n\
         \x20   .param .u64 p_rw,\n\
         \x20   .param .u64 p_slots,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   shl.b32 %r42, %r41, 7;\n\
         \x20   setp.ge.u32 %p0, %r42, %r40; @%p0 bra __SUB_EX__;\n\
         \x20   add.u32 %r45, %r45, %r42;\n\
         \x20   sub.u32 %r40, %r40, %r42;\n\
         \x20   min.u32 %r40, %r40, 128;\n\
         \x20   ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_e4m3];\n\
         \x20   ld.param.u64 %rd26, [p_sc];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64]; // d_w2_svh!"
    };
    let load_ptrs = load_ptrs.replace("__SUB_EX__", &format!("{lbl}_EX"));
    let n_stride_sh = if bf16_out { 5 } else { 6 }; // N*2 vs N*4 (N = n_blocks*16)
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[32768];
    .shared .align 16 .b8  s_tile[8192];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg, %r_nxt, %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sza0, %r_sza1, %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>, %pk<2>;
    .reg .b32 %am<8>, %bn<8>;
    .reg .b32 %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<4>, %sv<4>, %f<16>;
    .reg .f32 %c<64>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=128)
{load_ptrs}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 3;                      // nb0 = ctaid.x * 8 (128 cols)
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4; // K bytes
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, {n_stride_sh}; // N * (2 or 4) bytes
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;   // X_e4m3 base
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23; // scale base
"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
    );
    if dual {
        let _ = write!(out, "    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;\n");
    }
    let _ = write!(
        out,
        r#"    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31
    // Wave D2c (Lean 4 Theorem 14.2): 2-stage cp.async.cg directly into s_tile[2][8][4][128 B] (requires packed_u16 <= 64!)
    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    shl.b32 %r19, %r6, 3; add.u32 %r19, %r19, 257; mul.lo.u32 %r20, %r19, %r8; sub.u32 %r20, %r20, 16;
    shl.b32 %r16, %r8, 1; add.u32 %r16, %r16, 1; shl.b32 %r19, %r6, 2; add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16; add.u32 %r16, %r16, %r8; sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5; setp.ge.u32 %p1, %r22, %r7; sub.u32 %r23, %r22, %r7; selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1; setp.ge.u32 %p1, %r23, %r7; selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1; setp.ge.u32 %p1, %r24, %r7; selp.u32 %r24, 0, %r24, %p1;
    // Wave H2b (Lean 4 Theorem 17.3): Coalesced 8nb 128B-line cp.async into s_tile[2][4][1024 B]!
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r5, %r15; mov.u32 %r16, s_tile; add.u32 %r10, %r10, %r16; // warp decode base within kb-slice
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    // Warps 0..3 load kb=0..3 chunks 0..31, Warps 4..7 load kb=0..3 chunks 32..63 (1 cp.async/warp!)
    and.b32 %r14, %r5, 3;                                    // kb_ld = 0..3
    shr.u32 %r15, %r5, 2; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6; // chk = 0..63
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;          // rem_nb = min(8, n_blocks - nb0)
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;       // chunks16 = (rem_nb * packed_u16) / 8
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;                        // tile0 = kb_ld * n_blocks + nb0
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;     // coalesced 128B global ptr
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 2;                                 // +4 k_blocks stride

    // Swizzled s_B[128x64 B] (at s_mem + 16384) store offsets for c16 = 0,1,2,3!
    shr.u32 %r50, %r6, 2;                                    // g 0..7
    and.b32 %r51, %r6, 3;                                    // t 0..3
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;          // r = w*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;            // sw_mask
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 1; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 16384; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 2x16B cp.async s_A[128x64 B] (at s_mem + 0)
    shr.u32 %r11, %r4, 2;
    and.b32 %r12, %r4, 3;
    sub.u32 %r52, %r40, 1;
    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza0, 16, 0, %p5;
    min.u32 %r53, %r11, %r52;
    cvt.u64.u32 %rd9, %r53; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;
    add.u32 %r54, %r11, 64;
    setp.lt.u32 %p5, %r54, %r40; selp.u32 %r_sza1, 16, 0, %p5;
    min.u32 %r53, %r54, %r52;
    cvt.u64.u32 %rd14, %r53; mul.lo.u64 %rd14, %rd14, %rd16;
    add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;

    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_mem; add.u32 %r_sa_st, %r58, %r55;

    // ldmatrix.x4 read addresses (4x2 warp grid: wm = (w>>1)*32, wn = (w&1)*64)
    shr.u32 %r34, %r5, 1; shl.b32 %r34, %r34, 5;
    and.b32 %r35, %r5, 1; shl.b32 %r35, %r35, 6;
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_mem;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r58, %r58, 16384;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;
"#
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %c{i}, 0.0;");
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    let dec128 = |off: u32| {
        FP8_HALFINT_DECODE8_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b15 = |off: u32| {
        FP8_DECODE8_B15_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b10 = |off: u32| {
        FP8_DECODE8_B10_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b20 = |off: u32| {
        FP8_DECODE8_B20_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b25 = |off: u32| {
        FP8_DECODE8_B25_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b30 = |off: u32| {
        FP8_DECODE8_B30_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b40 = |off: u32| {
        FP8_DECODE8_B40_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec128(0);
    let d1 = dec128(1024);
    let d2 = dec128(2048);
    let d3 = dec128(3072);
    let b0 = dec128_b15(0);
    let b1 = dec128_b15(1024);
    let b2 = dec128_b15(2048);
    let b3 = dec128_b15(3072);
    let t0 = dec128_b10(0);
    let t1 = dec128_b10(1024);
    let t2 = dec128_b10(2048);
    let t3 = dec128_b10(3072);
    let u0 = dec128_b20(0);
    let u1 = dec128_b20(1024);
    let u2 = dec128_b20(2048);
    let u3 = dec128_b20(3072);
    let v0 = dec128_b25(0);
    let v1 = dec128_b25(1024);
    let v2 = dec128_b25(2048);
    let v3 = dec128_b25(3072);
    let w0 = dec128_b30(0);
    let w1 = dec128_b30(1024);
    let w2 = dec128_b30(2048);
    let w3 = dec128_b30(3072);
    let q0 = dec128_b40(0);
    let q1 = dec128_b40(1024);
    let q2 = dec128_b40(2048);
    let q3 = dec128_b40(3072);
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 2;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    // Wave K-D1 (Lean 4 Spark Theorem 49.1): Prologue completes A(0), B(0) AND T(1) into s_tile[1],
    // enabling a 1-barrier single-group cp.async main loop (2x fewer bar.sync, 2x longer T latency hiding!).
    cp.async.cg.shared.global [%r_sa_st +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_sa_st + 4096], [%rd14], 16, %r_sza1;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 4096;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u16 [%r_sb_st0 +   0], %eb0; st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2; st.shared.u16 [%r_sb_st0 + 520], %eb3;
{d1}
    st.shared.u16 [%r_sb_st1 +   0], %eb0; st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2; st.shared.u16 [%r_sb_st1 + 520], %eb3;
{d2}
    st.shared.u16 [%r_sb_st2 +   0], %eb0; st.shared.u16 [%r_sb_st2 + 512], %eb1;
    st.shared.u16 [%r_sb_st2 +   8], %eb2; st.shared.u16 [%r_sb_st2 + 520], %eb3;
{d3}
    st.shared.u16 [%r_sb_st3 +   0], %eb0; st.shared.u16 [%r_sb_st3 + 512], %eb1;
    st.shared.u16 [%r_sb_st3 +   8], %eb2; st.shared.u16 [%r_sb_st3 + 520], %eb3;
    cp.async.wait_group 0;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg, 0; mov.u32 %r_nxt, 8192;
    mov.u32 %r_tstg, 0; mov.u32 %r_tnxt, 4096;
    setp.eq.u32 %p13, %r2, 24;
    @%p13 bra {lbl}_LOOP15;
    setp.eq.u32 %p13, %r2, 16;
    @%p13 bra {lbl}_LOOP10;
    setp.eq.u32 %p13, %r2, 32;
    @%p13 bra {lbl}_LOOP20;
    setp.eq.u32 %p13, %r2, 40;
    @%p13 bra {lbl}_LOOP25;
    setp.eq.u32 %p13, %r2, 48;
    @%p13 bra {lbl}_LOOP30;
    setp.eq.u32 %p13, %r2, 64;
    @%p13 bra {lbl}_LOOP40;
"#,
        lbl = lbl,
        d0 = d0,
        d1 = d1,
        d2 = d2,
        d3 = d3,
    );
    let emit_16_mma = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg; add.u32 %r_cb, {sb_rd}, %r_stg;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0, %c1, %c2, %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4, %c5, %c6, %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4, %c5, %c6, %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8, %c9, %c10,%c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8, %c9, %c10,%c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12,%c13,%c14,%c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12,%c13,%c14,%c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16,%c17,%c18,%c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16,%c17,%c18,%c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20,%c21,%c22,%c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20,%c21,%c22,%c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24,%c25,%c26,%c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24,%c25,%c26,%c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28,%c29,%c30,%c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28,%c29,%c30,%c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c32,%c33,%c34,%c35}}, {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c32,%c33,%c34,%c35}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c36,%c37,%c38,%c39}}, {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c36,%c37,%c38,%c39}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c40,%c41,%c42,%c43}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c40,%c41,%c42,%c43}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c44,%c45,%c46,%c47}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c44,%c45,%c46,%c47}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c48,%c49,%c50,%c51}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c48,%c49,%c50,%c51}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c52,%c53,%c54,%c55}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c52,%c53,%c54,%c55}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c56,%c57,%c58,%c59}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c56,%c57,%c58,%c59}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c60,%c61,%c62,%c63}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c60,%c61,%c62,%c63}};\n"
        );
    };
    for (suf, k0, k1, k2, k3, need_d2) in [
        ("", &d0, &d1, &d2, &d3, true),
        ("15", &b0, &b1, &b2, &b3, false),
        ("10", &t0, &t1, &t2, &t3, false),
        ("20", &u0, &u1, &u2, &u3, false),
        ("25", &v0, &v1, &v2, &v3, true),
        ("30", &w0, &w1, &w2, &w3, true),
        ("40", &q0, &q1, &q2, &q3, true),
    ] {
        let _ = write!(
            out,
            r#"{lbl}_LOOP{suf}:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt;
    cp.async.cg.shared.global [%r_ca +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca + 4096], [%rd14], 16, %r_sza1;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra {lbl}_NO_TPF{suf};
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
{lbl}_NO_TPF{suf}:
    cp.async.commit_group;
"#
        );
        emit_16_mma(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k1}\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n"
        );
        emit_16_mma(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k2}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k3}\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg,  %r_stg,  8192;\n\
             \x20   xor.b32 %r_nxt,  %r_nxt,  8192;\n\
             \x20   xor.b32 %r_tstg, %r_tstg, 4096;\n\
             \x20   xor.b32 %r_tnxt, %r_tnxt, 4096;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_16_mma(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_16_mma(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;          // g = 0..7\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1; // 2*t\n\
         \x20   add.u32 %r52, %r34, %r50;      // row0 = wm + g\n\
         \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n\
         \x20   mov.f32 %sc0,0.0; mov.f32 %sc1,0.0; mov.f32 %sc2,0.0; mov.f32 %sc3,0.0;\n\
         \x20   cvt.u64.u32 %rd10, %r52; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd26, %rd10;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd10 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd10 + 32];\n\
         \x20   @%p8 ld.global.nc.f32 %sc2, [%rd10 + 64];\n\
         \x20   @%p9 ld.global.nc.f32 %sc3, [%rd10 + 96];\n"
    );
    for half in 0..2usize {
        let base_c = half * 32;
        for j in 0..4usize {
            let g0 = base_c + j * 4;
            let g1 = base_c + 16 + j * 4;
            let _ = writeln!(
                out,
                "    mul.f32 %c{a0},%c{a0},%sc0; mul.f32 %c{a1},%c{a1},%sc0; mul.f32 %c{a2},%c{a2},%sc1; mul.f32 %c{a3},%c{a3},%sc1;\n\
                 \x20   mul.f32 %c{b0},%c{b0},%sc2; mul.f32 %c{b1},%c{b1},%sc2; mul.f32 %c{b2},%c{b2},%sc3; mul.f32 %c{b3},%c{b3},%sc3;",
                a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
                b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
            );
        }
    }
    if dual {
        let col_sh = if bf16_out { 1 } else { 2 };
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, {col_sh}; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n"
        );
        for half in 0..2usize {
            let base_c = half * 32;
            let base_n = half * 32;
            let base_b = half * (if bf16_out { 64 } else { 128 });
            let step_b = if bf16_out { 16 } else { 32 };
            let _ = write!(
                out,
                "    add.u32 %r58, %r56, {n0}; setp.lt.u32 %p2, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n1}; setp.lt.u32 %p3, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n2}; setp.lt.u32 %p4, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n3}; setp.lt.u32 %p5, %r58, %r57;\n",
                n0 = base_n, n1 = base_n + 8, n2 = base_n + 16, n3 = base_n + 24,
            );
            let rows = [
                ("%p6", "%rd12", base_c, base_c + 4, base_c + 8, base_c + 12),
                ("%p7", "%rd13", base_c + 2, base_c + 6, base_c + 10, base_c + 14),
                ("%p8", "%rd14", base_c + 16, base_c + 20, base_c + 24, base_c + 28),
                ("%p9", "%rd15", base_c + 18, base_c + 22, base_c + 26, base_c + 30),
            ];
            for (rp, ptr, c0, c1, c2, c3) in rows {
                for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                    let b_off = base_b + j * step_b;
                    if bf16_out {
                        let _ = writeln!(
                            out,
                            "    cvt.rn.bf16x2.f32 %pk0, %c{}, %c{}; and.pred %p10,{rp},{cp}; @%p10 st.global.u32 [{ptr} + {b_off}], %pk0;",
                            c_lo + 1, c_lo
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                            c_lo, c_lo + 1
                        );
                    }
                }
            }
        }
    } else {
        // Zero-extra-SMEM 2-pass fused Had128(d_w2_svh) * d_rw + direct scatter into d_moe_slots_chunk!
        let col_sh = if bf16_out { 1 } else { 2 };
        let store_slots = if bf16_out {
            "    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;\n\
             \x20   st.global.v2.u32 [%rd13], {%pk0, %pk1};"
        } else {
            "    st.global.v4.f32 [%rd13], {%f0,%f1,%f2,%f3};"
        };
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57; // col = nb0*16 + lane*4\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
             \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
             \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, {col_sh}; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   // Shared store base inside dead s_mem[0..32768)\n\
             \x20   and.b32 %r58, %r34, 32; add.u32 %r58, %r58, %r50; shl.b32 %r58, %r58, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, s_mem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   // Shared read base for warp w's 8 rows\n\
             \x20   shl.b32 %r58, %r5, 12; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r61, s_mem; add.u32 %r61, %r61, %r58; add.u32 %r61, %r61, %r59;\n\
             \x20   shl.b32 %r62, %r5, 3; // w * 8\n\
             \x20   bar.sync 0;\n"
        );
        for hm in 0..2usize {
            let m_off = hm * 64;
            let cmp = if hm == 0 { "lt" } else { "ge" };
            let _ = write!(
                out,
                "    setp.{cmp}.u32 %p10, %r5, 4;\n\
                 \x20   @!%p10 bra {lbl}_HS_RD{hm};\n"
            );
            for half in 0..2usize {
                let base_c = half * 32;
                let base_b = half * 128;
                let _ = write!(
                    out,
                    "    st.shared.v2.f32 [%r60 + {b00}], {{%c{c0}, %c{c1}}};  st.shared.v2.f32 [%r60 + {b01}], {{%c{c4}, %c{c5}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b02}], {{%c{c8}, %c{c9}}};  st.shared.v2.f32 [%r60 + {b03}], {{%c{c12},%c{c13}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b10}], {{%c{c2}, %c{c3}}};  st.shared.v2.f32 [%r60 + {b11}], {{%c{c6}, %c{c7}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b12}], {{%c{c10},%c{c11}}}; st.shared.v2.f32 [%r60 + {b13}], {{%c{c14},%c{c15}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b20}], {{%c{c16},%c{c17}}}; st.shared.v2.f32 [%r60 + {b21}], {{%c{c20},%c{c21}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b22}], {{%c{c24},%c{c25}}}; st.shared.v2.f32 [%r60 + {b23}], {{%c{c28},%c{c29}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b30}], {{%c{c18},%c{c19}}}; st.shared.v2.f32 [%r60 + {b31}], {{%c{c22},%c{c23}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b32}], {{%c{c26},%c{c27}}}; st.shared.v2.f32 [%r60 + {b33}], {{%c{c30},%c{c31}}};\n",
                    b00 = base_b,        b01 = base_b + 32,   b02 = base_b + 64,   b03 = base_b + 96,
                    b10 = 4096 + base_b, b11 = 4128 + base_b, b12 = 4160 + base_b, b13 = 4192 + base_b,
                    b20 = 8192 + base_b, b21 = 8224 + base_b, b22 = 8256 + base_b, b23 = 8288 + base_b,
                    b30 = 12288 + base_b, b31 = 12320 + base_b, b32 = 12352 + base_b, b33 = 12384 + base_b,
                    c0 = base_c, c1 = base_c + 1, c2 = base_c + 2, c3 = base_c + 3,
                    c4 = base_c + 4, c5 = base_c + 5, c6 = base_c + 6, c7 = base_c + 7,
                    c8 = base_c + 8, c9 = base_c + 9, c10 = base_c + 10, c11 = base_c + 11,
                    c12 = base_c + 12, c13 = base_c + 13, c14 = base_c + 14, c15 = base_c + 15,
                    c16 = base_c + 16, c17 = base_c + 17, c18 = base_c + 18, c19 = base_c + 19,
                    c20 = base_c + 20, c21 = base_c + 21, c22 = base_c + 22, c23 = base_c + 23,
                    c24 = base_c + 24, c25 = base_c + 25, c26 = base_c + 26, c27 = base_c + 27,
                    c28 = base_c + 28, c29 = base_c + 29, c30 = base_c + 30, c31 = base_c + 31,
                );
            }
            let _ = write!(
                out,
                "{lbl}_HS_RD{hm}:\n\
                 \x20   bar.sync 0;\n\
                 \x20   mov.u32 %r63, 0;\n\
                 \x20   add.u32 %r64, %r62, {m_off};\n\
                 \x20   mov.u32 %r65, %r61;\n\
                 {lbl}_HS_L{hm}:\n\
                 \x20   setp.ge.u32 %p11, %r64, %r40;\n\
                 \x20   @%p11 bra {lbl}_HS_N{hm};\n\
                 \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r65];\n\
                 {had}\
                 \x20   add.u32 %r58, %r45, %r64; cvt.u64.u32 %rd12, %r58; shl.b64 %rd12, %rd12, 2;\n\
                 \x20   add.u64 %rd13, %rd27, %rd12; ld.global.nc.u32 %r58, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd28, %rd12; ld.global.nc.u32 %r59, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd29, %rd12; ld.global.nc.f32 %f15, [%rd13];\n\
                 \x20   mul.f32 %f0,%f0,%sv0; mul.f32 %f0,%f0,%f15;\n\
                 \x20   mul.f32 %f1,%f1,%sv1; mul.f32 %f1,%f1,%f15;\n\
                 \x20   mul.f32 %f2,%f2,%sv2; mul.f32 %f2,%f2,%f15;\n\
                 \x20   mul.f32 %f3,%f3,%sv3; mul.f32 %f3,%f3,%f15;\n\
                 \x20   shl.b32 %r58, %r58, 3; add.u32 %r58, %r58, %r59;\n\
                 \x20   cvt.u64.u32 %rd13, %r58; mul.lo.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd30, %rd13;\n\
                 {store_slots}\n\
                 {lbl}_HS_N{hm}:\n\
                 \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
                 \x20   setp.lt.u32 %p12, %r63, 8; @%p12 bra {lbl}_HS_L{hm};\n",
                had = HAD128_INLINE_PTX,
            );
            if hm == 0 {
                out.push_str("    bar.sync 0;\n");
            }
        }
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// Wave G4 (Lean 4 Spark Theorem 16.4): `BM=256, BN=64, BK=64` 8-warp (4x2) 2-stage `cp.async.cg`
/// SMEM-dequant FP8 routed-MoE prefill dual (`w1` + `w3`, BF16 output) with zero-chain `LOOP15`!
/// - `45,056 B` SMEM (`s_mem[40960] + s_tile[4096]`) -> `2` CTAs/SM (`90,112 <= 101,376 B`)!
/// - Each warp decodes only `2` EXL3 tiles/K-iter (half the decode work of `128x128`) and runs
///   `16` `mma.m16n8k32` per k-half (exact same `64` FP32 accumulators as `128x128`!).
/// - Handles `run_m in 129..=256` hot experts in ONE pass (zero splitting, 2x fewer weight reads!).
/// Grid = (`(n_blocks + 3) / 4`, `2`, `num_experts`), Block = `256`.
fn emit_pf_256x64_e4m3_dual_bf16_grouped(out: &mut String) {
    let dec128 = |off: u32| {
        FP8_HALFINT_DECODE8_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b15 = |off: u32| {
        FP8_DECODE8_B15_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b10 = |off: u32| {
        FP8_DECODE8_B10_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b20 = |off: u32| {
        FP8_DECODE8_B20_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec128_b25 = |off: u32| {
        FP8_DECODE8_B25_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b30 = |off: u32| {
        FP8_DECODE8_B30_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec128_b40 = |off: u32| {
        FP8_DECODE8_B40_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec128(0);
    let d1 = dec128(512);
    let b0 = dec128_b15(0);
    let b1 = dec128_b15(512);
    let t0 = dec128_b10(0);
    let t1 = dec128_b10(512);
    let u0 = dec128_b20(0);
    let u1 = dec128_b20(512);
    let v0 = dec128_b25(0);
    let v1 = dec128_b25(512);
    let w0 = dec128_b30(0);
    let w1 = dec128_b30(512);
    let q0 = dec128_b40(0);
    let q1 = dec128_b40(512);
    let _ = write!(
        out,
        r#".visible .entry dsv41_exl3_pf_256x64_e4m3_dual_bf16_grouped(
    .param .u64 p_desc,
    .param .u64 p_x0_e4m3,
    .param .u64 p_x1_e4m3,
    .param .u64 p_sc0,
    .param .u64 p_sc1,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 64 .b8  s_mem[40960];
    .shared .align 16 .b8  s_tile[4096];
    .reg .pred %p<14>;
    .reg .u32 %r<66>, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sza0, %r_sza1, %r_sza2, %r_sza3, %r_sa_st, %r_sb_st0, %r_sb_st1;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>, %pk0;
    .reg .b32 %am<8>, %bn<8>;
    .reg .b32 %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<4>;
    .reg .f32 %c<64>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=256)
    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 2;                      // nb0 = ctaid.x * 4 (64 cols)
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra L_PF256D_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra L_PF256D_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4; // K bytes
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 5; // N * 2 bytes (BF16)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    shl.b32 %r19, %r6, 3; add.u32 %r19, %r19, 257; mul.lo.u32 %r20, %r19, %r8; sub.u32 %r20, %r20, 16;
    shl.b32 %r16, %r8, 1; add.u32 %r16, %r16, 1; shl.b32 %r19, %r6, 2; add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16; add.u32 %r16, %r16, %r8; sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5; setp.ge.u32 %p1, %r22, %r7; sub.u32 %r23, %r22, %r7; selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1; setp.ge.u32 %p1, %r23, %r7; selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1; setp.ge.u32 %p1, %r24, %r7; selp.u32 %r24, 0, %r24, %p1;
    // Wave H2b (Lean 4 Theorem 17.3): Coalesced 4nb cp.async into s_tile[2][4][512 B]!
    and.b32 %r47, %r5, 3;                      // wn_tile = w & 3 (0..3)
    shr.u32 %r48, %r5, 2;                      // wk_half = w >> 2 (0..1)
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r47, %r15; // wn_tile * tile_bytes
    shl.b32 %r15, %r48, 10; add.u32 %r10, %r10, %r15;  // + wk_half * 1024 (2 kb slices)
    mov.u32 %r15, s_tile; add.u32 %r10, %r10, %r15;
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    // Warps 0..3 load kb=0..3 across all 4 contiguous n_blocks (<= 512 B = 32 chunks -> 1 cp.async/warp!)
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 4;    // rem_nb = min(4, n_blocks - nb0)
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3; // chunks16 = (rem_nb * packed_u16) / 8 (<= 32)
    setp.lt.u32 %p1, %r6, %r16;
    setp.lt.u32 %p2, %r5, 4;
    and.pred %p1, %p1, %p2;
    shl.b32 %r10, %r5, 9; shl.b32 %r15, %r6, 4; add.u32 %r10, %r10, %r15;
    mov.u32 %r15, s_tile; add.u32 %r_st_t, %r15, %r10;
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    mad.lo.u32 %r49, %r5, %r1, %r46;           // tile0 = kb_ld * n_blocks + nb0
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    mul.wide.u32 %rd5, %r49, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 2;                                 // +4 k_blocks stride

    // Swizzled s_B[64x64 B] (at s_mem + 32768) store offsets for c16 = wk_half*2 + (0 or 1)
    shr.u32 %r50, %r6, 2;                      // g 0..7
    and.b32 %r51, %r6, 3;                      // t 0..3
    shl.b32 %r52, %r47, 4; add.u32 %r52, %r52, %r50; // r = wn_tile*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;    // sw_mask
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 1; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 32768; add.u32 %r58, %r58, %r56;
    shl.b32 %r54, %r48, 1;
    xor.b32 %r55, %r53, %r54; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    add.u32 %r54, %r54, 1;
    xor.b32 %r55, %r53, %r54; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;

    // Cooperative 4x16B cp.async s_A[256x64 B] (at s_mem + 0)
    shr.u32 %r11, %r4, 2;                      // r0 = 0..63
    and.b32 %r12, %r4, 3;                      // c16 = 0..3
    sub.u32 %r52, %r40, 1;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;

    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza0, 16, 0, %p5;
    min.u32 %r53, %r11, %r52; cvt.u64.u32 %rd9, %r53; mul.lo.u64 %rd9, %rd9, %rd16; add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    add.u32 %r54, %r11, 64; setp.lt.u32 %p5, %r54, %r40; selp.u32 %r_sza1, 16, 0, %p5;
    min.u32 %r53, %r54, %r52; cvt.u64.u32 %rd14, %r53; mul.lo.u64 %rd14, %rd14, %rd16; add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;

    add.u32 %r54, %r11, 128; setp.lt.u32 %p5, %r54, %r40; selp.u32 %r_sza2, 16, 0, %p5;
    min.u32 %r53, %r54, %r52; cvt.u64.u32 %rd27, %r53; mul.lo.u64 %rd27, %rd27, %rd16; add.u64 %rd27, %rd27, %rd13; add.u64 %rd27, %rd1, %rd27;

    add.u32 %r54, %r11, 192; setp.lt.u32 %p5, %r54, %r40; selp.u32 %r_sza3, 16, 0, %p5;
    min.u32 %r53, %r54, %r52; cvt.u64.u32 %rd28, %r53; mul.lo.u64 %rd28, %rd28, %rd16; add.u64 %rd28, %rd28, %rd13; add.u64 %rd28, %rd1, %rd28;

    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_mem; add.u32 %r_sa_st, %r58, %r55;

    // ldmatrix.x4 read addresses (4x2 warp grid: wm = (w>>1)*64, wn = (w&1)*32)
    shr.u32 %r34, %r5, 1; shl.b32 %r34, %r34, 6; // wm = 0, 64, 128, 192
    and.b32 %r35, %r5, 1; shl.b32 %r35, %r35, 5; // wn = 0, 32
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_mem;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r58, %r58, 32768;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;
"#
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %c{i}, 0.0;");
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 2;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra L_PF256D_STORE;

    // Prologue: G0 = A(0) + coalesced 4nb T(0) into stage 0
    cp.async.cg.shared.global [%r_sa_st +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_sa_st +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_sa_st +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_sa_st + 12288], [%rd28], 16, %r_sza3;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra L_PF256D_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 2048;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_PF256D_P0_DEC;
L_PF256D_P0_WAIT:
    cp.async.wait_group 0;
L_PF256D_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u16 [%r_sb_st0 +   0], %eb0; st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2; st.shared.u16 [%r_sb_st0 + 520], %eb3;
{d1}
    st.shared.u16 [%r_sb_st1 +   0], %eb0; st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2; st.shared.u16 [%r_sb_st1 + 520], %eb3;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 16384;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b, 4096;
    mov.u32 %r_tstg,  0; mov.u32 %r_tnxt,  2048;
    setp.eq.u32 %p13, %r2, 24;
    @%p13 bra L_PF256D_LOOP15;
    setp.eq.u32 %p13, %r2, 16;
    @%p13 bra L_PF256D_LOOP10;
    setp.eq.u32 %p13, %r2, 32;
    @%p13 bra L_PF256D_LOOP20;
    setp.eq.u32 %p13, %r2, 40;
    @%p13 bra L_PF256D_LOOP25;
    setp.eq.u32 %p13, %r2, 48;
    @%p13 bra L_PF256D_LOOP30;
    setp.eq.u32 %p13, %r2, 64;
    @%p13 bra L_PF256D_LOOP40;

L_PF256D_LOOP:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#,
        d0 = d0,
        d1 = d1,
    );
    let emit_16_mma_256 = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0, %c1, %c2, %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4, %c5, %c6, %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4, %c5, %c6, %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8, %c9, %c10,%c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8, %c9, %c10,%c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12,%c13,%c14,%c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12,%c13,%c14,%c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16,%c17,%c18,%c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16,%c17,%c18,%c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20,%c21,%c22,%c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20,%c21,%c22,%c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24,%c25,%c26,%c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24,%c25,%c26,%c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28,%c29,%c30,%c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28,%c29,%c30,%c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 3072];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c32,%c33,%c34,%c35}}, {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c32,%c33,%c34,%c35}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c36,%c37,%c38,%c39}}, {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c36,%c37,%c38,%c39}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c40,%c41,%c42,%c43}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c40,%c41,%c42,%c43}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c44,%c45,%c46,%c47}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c44,%c45,%c46,%c47}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c48,%c49,%c50,%c51}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c48,%c49,%c50,%c51}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c52,%c53,%c54,%c55}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c52,%c53,%c54,%c55}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c56,%c57,%c58,%c59}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c56,%c57,%c58,%c59}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c60,%c61,%c62,%c63}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c60,%c61,%c62,%c63}};\n"
        );
    };
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    let _ = write!(
        out,
        r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
    add.u32 %r_d2, %r_sr2, %r_tnxt;
{d0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#,
        d0 = d0,
    );
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        r#"{d1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP;

L_PF256D_LOOP15:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#,
        d1 = d1,
    );
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    let _ = write!(
        out,
        r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
{b0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#,
        b0 = b0,
    );
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        r#"{b1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF15;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF15:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP15;

L_PF256D_LOOP10:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#,
        b1 = b1,
    );
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    let _ = write!(
        out,
        r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
{t0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#,
        t0 = t0,
    );
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        r#"{t1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF10;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF10:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP10;

L_PF256D_LOOP20:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#,
        t1 = t1,
    );
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    let _ = write!(
        out,
        r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
{u0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#,
        u0 = u0,
    );
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        r#"{u1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF20;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF20:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP20;

L_PF256D_LOOP25:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#,
        u1 = u1,
    );
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    let _ = write!(
        out,
        r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
    add.u32 %r_d2, %r_sr2, %r_tnxt;
{v0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#,
        v0 = v0,
    );
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        r#"{v1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF25;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF25:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP25;
"#,
        v1 = v1,
    );
    for (suf, k0, k1) in [("30", &w0, &w1), ("40", &q0, &q1)] {
        let _ = write!(
            out,
            r#"
L_PF256D_LOOP{suf}:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra L_PF256D_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u64 %rd27, %rd27, 64;
    add.u64 %rd28, %rd28, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +     0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca +  4096], [%rd14], 16, %r_sza1;
    cp.async.cg.shared.global [%r_ca +  8192], [%rd27], 16, %r_sza2;
    cp.async.cg.shared.global [%r_ca + 12288], [%rd28], 16, %r_sza3;
    cp.async.commit_group;
"#
        );
        emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
        let _ = write!(
            out,
            r#"    cp.async.wait_group 1;
    bar.sync 0;
    add.u32 %r_d0, %r_sr0, %r_tnxt;
    add.u32 %r_d1, %r_sr1, %r_tnxt;
    add.u32 %r_d2, %r_sr2, %r_tnxt;
{k0}
    add.u32 %r_cb, %r_sb_st0, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;
"#
        );
        emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            r#"{k1}
    add.u32 %r_cb, %r_sb_st1, %r_nxt_b;
    st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;
    st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;

    cp.async.wait_group 0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra L_PF256D_NO_TPF{suf};
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
L_PF256D_NO_TPF{suf}:
    bar.sync 0;
    xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;
    xor.b32 %r_stg_b, %r_stg_b,  4096; xor.b32 %r_nxt_b, %r_nxt_b,  4096;
    xor.b32 %r_tstg,  %r_tstg,   2048; xor.b32 %r_tnxt,  %r_tnxt,   2048;
    bra L_PF256D_LOOP{suf};
"#
        );
    }
    out.push_str("\nL_PF256D_COMP_ONLY:\n");
    emit_16_mma_256(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_16_mma_256(out, "%r_sa_rd1", "%r_sb_rd1");
    out.push_str(
        "L_PF256D_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;          // g = 0..7\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1; // 2*t\n\
         \x20   shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
         \x20   shl.b32 %r57, %r1, 4;\n\
         \x20   add.u32 %r58, %r56,  0; setp.lt.u32 %p2, %r58, %r57;\n\
         \x20   add.u32 %r58, %r56,  8; setp.lt.u32 %p3, %r58, %r57;\n\
         \x20   add.u32 %r58, %r56, 16; setp.lt.u32 %p4, %r58, %r57;\n\
         \x20   add.u32 %r58, %r56, 24; setp.lt.u32 %p5, %r58, %r57;\n\
         \x20   shl.b64 %rd11, %rd17, 3;       // 8 * row_bytes\n\
         \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, 1; add.u64 %rd2, %rd2, %rd13;\n",
    );
    for half in 0..2usize {
        let base_c = half * 32;
        let row_add = half * 32;
        let _ = write!(
            out,
            "    add.u32 %r52, %r34, %r50; add.u32 %r52, %r52, {row_add};\n\
             \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
             \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
             \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n\
             \x20   mov.f32 %sc0,0.0; mov.f32 %sc1,0.0; mov.f32 %sc2,0.0; mov.f32 %sc3,0.0;\n\
             \x20   cvt.u64.u32 %rd10, %r52; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd26, %rd10;\n\
             \x20   @%p6 ld.global.nc.f32 %sc0, [%rd10 +  0];\n\
             \x20   @%p7 ld.global.nc.f32 %sc1, [%rd10 + 32];\n\
             \x20   @%p8 ld.global.nc.f32 %sc2, [%rd10 + 64];\n\
             \x20   @%p9 ld.global.nc.f32 %sc3, [%rd10 + 96];\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17; add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n"
        );
        for j in 0..4usize {
            let g0 = base_c + j * 4;
            let g1 = base_c + 16 + j * 4;
            let _ = writeln!(
                out,
                "    mul.f32 %c{a0},%c{a0},%sc0; mul.f32 %c{a1},%c{a1},%sc0; mul.f32 %c{a2},%c{a2},%sc1; mul.f32 %c{a3},%c{a3},%sc1;\n\
                 \x20   mul.f32 %c{b0},%c{b0},%sc2; mul.f32 %c{b1},%c{b1},%sc2; mul.f32 %c{b2},%c{b2},%sc3; mul.f32 %c{b3},%c{b3},%sc3;",
                a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
                b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
            );
        }
        let rows = [
            ("%p6", "%rd12", base_c, base_c + 4, base_c + 8, base_c + 12),
            ("%p7", "%rd13", base_c + 2, base_c + 6, base_c + 10, base_c + 14),
            ("%p8", "%rd14", base_c + 16, base_c + 20, base_c + 24, base_c + 28),
            ("%p9", "%rd15", base_c + 18, base_c + 22, base_c + 26, base_c + 30),
        ];
        for (rp, ptr, c0, c1, c2, c3) in rows {
            for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                let b_off = j * 16;
                let _ = writeln!(
                    out,
                    "    cvt.rn.bf16x2.f32 %pk0, %c{}, %c{}; and.pred %p10,{rp},{cp}; @%p10 st.global.u32 [{ptr} + {b_off}], %pk0;",
                    c_lo + 1, c_lo
                );
            }
        }
    }
    out.push_str("L_PF256D_EX:\n    ret;\n}\n\n");
}

/// Wave J-B6 (Lean 4 Spark Theorem 21.3): `BM=256, BN=128, BK=64` 16-warp (`512` threads = `8x2`
/// warp grid, `.maxntid 512, 1, 1`, `<= 128` regs = `0` spills) 2-stage `cp.async.cg` SMEM-dequant
/// FP8 routed-MoE prefill (`dual` `w1`+`w3` AND fused 4-pass `Had128+BF16 scatter` `w2`!).
/// - Dynamic SMEM (`57,344 B <= 101,376 B`): `s_A[0..32768)` + `s_B[32768..49152)` + `s_tile[49152..57344)`.
/// - Each of 16 warps decodes only `2` EXL3 tiles/K-iter (half of `128x128`) and runs `16` `mma.m16n8k32`
///   per k-half (exact same `64` FP32 accumulators as `128x128`).
/// - Handles `run_m in 129..=256` heavy experts in ONE pass for BOTH `dual` AND `w2`!
/// Grid = (`(n_blocks + 7) / 8`, `dual ? 2 : 1`, `num_experts`), Block = `512`, Dynamic SMEM = `57,344 B`.
fn emit_pf_256x128_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_e4m3,\n\
         \x20   .param .u64 p_x1_e4m3,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_e4m3,\n\
         \x20   .param .u64 p_sc,\n\
         \x20   .param .u64 p_tok_idx,\n\
         \x20   .param .u64 p_rk,\n\
         \x20   .param .u64 p_rw,\n\
         \x20   .param .u64 p_slots,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1,  [p_x_e4m3];\n\
         \x20   ld.param.u64 %rd26, [p_sc];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64]; // d_w2_svh!"
    };
    let dec = |off: u32| {
        FP8_HALFINT_DECODE8_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec_b = |tmpl: &str, off: u32| {
        tmpl.replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec(0);
    let d1 = dec(1024);
    let b0 = dec_b(FP8_DECODE8_B15_E4M3_PTX, 0);
    let b1 = dec_b(FP8_DECODE8_B15_E4M3_PTX, 1024);
    let t0 = dec_b(FP8_DECODE8_B10_E4M3_PTX, 0);
    let t1 = dec_b(FP8_DECODE8_B10_E4M3_PTX, 1024);
    let u0 = dec_b(FP8_DECODE8_B20_E4M3_PTX, 0);
    let u1 = dec_b(FP8_DECODE8_B20_E4M3_PTX, 1024);
    let v0 = dec_b(FP8_DECODE8_B25_E4M3_PTX, 0);
    let v1 = dec_b(FP8_DECODE8_B25_E4M3_PTX, 1024);
    let w0 = dec_b(FP8_DECODE8_B30_E4M3_PTX, 0);
    let w1 = dec_b(FP8_DECODE8_B30_E4M3_PTX, 1024);
    let q0 = dec_b(FP8_DECODE8_B40_E4M3_PTX, 0);
    let q1 = dec_b(FP8_DECODE8_B40_E4M3_PTX, 1024);

    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
.maxntid 512, 1, 1
{{
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sza0, %r_sza1, %r_sa_st, %r_sb_st0, %r_sb_st1;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>, %pk<2>;
    .reg .b32 %am<8>, %bn<8>;
    .reg .b32 %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<4>, %sv<4>, %f<16>;
    .reg .f32 %c<64>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=256)
{load_ptrs}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 3;                      // nb0 = ctaid.x * 8 (128 cols)
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4; // K bytes (E4M3)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 5; // N * 2 bytes (BF16)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23;
"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
    );
    if dual {
        out.push_str("    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;\n");
    }
    let _ = write!(
        out,
        r#"    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..15
    and.b32 %r6, %r4, 31;                      // lane 0..31

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    shl.b32 %r19, %r6, 3; add.u32 %r19, %r19, 257; mul.lo.u32 %r20, %r19, %r8; sub.u32 %r20, %r20, 16;
    shl.b32 %r16, %r8, 1; add.u32 %r16, %r16, 1; shl.b32 %r19, %r6, 2; add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16; add.u32 %r16, %r16, %r8; sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5; setp.ge.u32 %p1, %r22, %r7; sub.u32 %r23, %r22, %r7; selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1; setp.ge.u32 %p1, %r23, %r7; selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1; setp.ge.u32 %p1, %r24, %r7; selp.u32 %r24, 0, %r24, %p1;

    // 16 warps cooperatively decode 8nb x 4kb = 32 tiles (2 tiles/warp!) from s_tile at smem+49152:
    // wn_tile = warp & 7 (0..7), wk_half = warp >> 3 (0..1) -> kb = wk_half*2 + (0, 1)
    and.b32 %r47, %r5, 7;
    shr.u32 %r48, %r5, 3;
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r47, %r15; // wn_tile * tile_bytes
    shl.b32 %r15, %r48, 11; add.u32 %r10, %r10, %r15;  // + wk_half * 2048
    mov.u32 %r15, smem; add.u32 %r15, %r15, 49152; add.u32 %r10, %r10, %r15;
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    // Coalesced 8nb cp.async into s_tile[2][4][1024 B]: kb_ld = warp>>2 (0..3), chk = ((warp&3)<<5)|lane (0..127)
    shr.u32 %r14, %r5, 2;
    and.b32 %r15, %r5, 3; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6;
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3; // chunks16 <= 64
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, smem; add.u32 %r16, %r16, 49152; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r49, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r49, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 2;                           // +4 k_blocks stride

    // Swizzled s_B[128 x 64 B] at smem + 32768 (stage stride 8192)
    shr.u32 %r50, %r6, 2;                              // g 0..7
    and.b32 %r51, %r6, 3;                              // t 0..3
    shl.b32 %r52, %r47, 4; add.u32 %r52, %r52, %r50;   // r = wn_tile*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;      // sw_mask
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 1; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, smem; add.u32 %r58, %r58, 32768; add.u32 %r58, %r58, %r56;
    shl.b32 %r54, %r48, 1;
    xor.b32 %r55, %r53, %r54; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    add.u32 %r54, %r54, 1;
    xor.b32 %r55, %r53, %r54; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;

    // Cooperative 2x16B cp.async s_A[256 x 64 B] at smem + 0 (512 thr -> r0 = tid>>2 in 0..127, c16 = tid&3!)
    shr.u32 %r11, %r4, 2;
    and.b32 %r12, %r4, 3;
    sub.u32 %r52, %r40, 1;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;
    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza0, 16, 0, %p5;
    min.u32 %r53, %r11, %r52; cvt.u64.u32 %rd9, %r53; mul.lo.u64 %rd9, %rd9, %rd16; add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;
    add.u32 %r54, %r11, 128; setp.lt.u32 %p5, %r54, %r40; selp.u32 %r_sza1, 16, 0, %p5;
    min.u32 %r53, %r54, %r52; cvt.u64.u32 %rd14, %r53; mul.lo.u64 %rd14, %rd14, %rd16; add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;
    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, smem; add.u32 %r_sa_st, %r58, %r55;

    // ldmatrix.x4 read addresses (8x2 warp grid: wm = (w>>1)*32 in 0..224, wn = (w&1)*64 in 0,64)
    shr.u32 %r34, %r5, 1; shl.b32 %r34, %r34, 5;
    and.b32 %r35, %r5, 1; shl.b32 %r35, %r35, 6;
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, smem;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r58, %r58, 32768;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;
"#
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %c{i}, 0.0;");
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    let emit_16_mma_256x128 = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0, %c1, %c2, %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4, %c5, %c6, %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4, %c5, %c6, %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8, %c9, %c10,%c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8, %c9, %c10,%c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12,%c13,%c14,%c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12,%c13,%c14,%c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16,%c17,%c18,%c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16,%c17,%c18,%c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20,%c21,%c22,%c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20,%c21,%c22,%c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24,%c25,%c26,%c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24,%c25,%c26,%c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28,%c29,%c30,%c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28,%c29,%c30,%c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c32,%c33,%c34,%c35}}, {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c32,%c33,%c34,%c35}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c36,%c37,%c38,%c39}}, {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c36,%c37,%c38,%c39}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c40,%c41,%c42,%c43}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c40,%c41,%c42,%c43}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c44,%c45,%c46,%c47}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c44,%c45,%c46,%c47}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c48,%c49,%c50,%c51}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c48,%c49,%c50,%c51}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c52,%c53,%c54,%c55}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c52,%c53,%c54,%c55}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c56,%c57,%c58,%c59}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c56,%c57,%c58,%c59}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c60,%c61,%c62,%c63}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c60,%c61,%c62,%c63}};\n"
        );
    };
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 2;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    cp.async.cg.shared.global [%r_sa_st +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_sa_st + 8192], [%rd14], 16, %r_sza1;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 4096;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u16 [%r_sb_st0 +   0], %eb0; st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2; st.shared.u16 [%r_sb_st0 + 520], %eb3;
{d1}
    st.shared.u16 [%r_sb_st1 +   0], %eb0; st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2; st.shared.u16 [%r_sb_st1 + 520], %eb3;
    cp.async.wait_group 0;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 16384;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b,  8192;
    mov.u32 %r_tstg,  0; mov.u32 %r_tnxt,   4096;
    setp.eq.u32 %p13, %r2, 24; @%p13 bra {lbl}_LOOP15;
    setp.eq.u32 %p13, %r2, 16; @%p13 bra {lbl}_LOOP10;
    setp.eq.u32 %p13, %r2, 32; @%p13 bra {lbl}_LOOP20;
    setp.eq.u32 %p13, %r2, 40; @%p13 bra {lbl}_LOOP25;
    setp.eq.u32 %p13, %r2, 48; @%p13 bra {lbl}_LOOP30;
    setp.eq.u32 %p13, %r2, 64; @%p13 bra {lbl}_LOOP40;
"#,
        lbl = lbl,
        d0 = d0,
        d1 = d1,
    );
    for (suf, k0, k1, need_d2) in [
        ("", &d0, &d1, true),
        ("15", &b0, &b1, false),
        ("10", &t0, &t1, false),
        ("20", &u0, &u1, false),
        ("25", &v0, &v1, true),
        ("30", &w0, &w1, true),
        ("40", &q0, &q1, true),
    ] {
        let _ = write!(
            out,
            r#"{lbl}_LOOP{suf}:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_COMP_ONLY;

    add.u64 %rd9,  %rd9,  64;
    add.u64 %rd14, %rd14, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca + 8192], [%rd14], 16, %r_sza1;
    add.u32 %r_tmp, %r13, 1; setp.lt.u32 %p0, %r_tmp, %r42; @!%p0 bra {lbl}_NO_TPF{suf};
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
{lbl}_NO_TPF{suf}:
    cp.async.commit_group;
"#
        );
        emit_16_mma_256x128(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n"
        );
        emit_16_mma_256x128(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k1}\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg_a, %r_stg_a, 16384; xor.b32 %r_nxt_a, %r_nxt_a, 16384;\n\
             \x20   xor.b32 %r_stg_b, %r_stg_b,  8192; xor.b32 %r_nxt_b, %r_nxt_b,  8192;\n\
             \x20   xor.b32 %r_tstg,  %r_tstg,   4096; xor.b32 %r_tnxt,  %r_tnxt,   4096;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_16_mma_256x128(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_16_mma_256x128(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n\
         \x20   mov.f32 %sc0,0.0; mov.f32 %sc1,0.0; mov.f32 %sc2,0.0; mov.f32 %sc3,0.0;\n\
         \x20   cvt.u64.u32 %rd10, %r52; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd26, %rd10;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd10 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd10 + 32];\n\
         \x20   @%p8 ld.global.nc.f32 %sc2, [%rd10 + 64];\n\
         \x20   @%p9 ld.global.nc.f32 %sc3, [%rd10 + 96];\n"
    );
    for half in 0..2usize {
        let base_c = half * 32;
        for j in 0..4usize {
            let g0 = base_c + j * 4;
            let g1 = base_c + 16 + j * 4;
            let _ = writeln!(
                out,
                "    mul.f32 %c{a0},%c{a0},%sc0; mul.f32 %c{a1},%c{a1},%sc0; mul.f32 %c{a2},%c{a2},%sc1; mul.f32 %c{a3},%c{a3},%sc1;\n\
                 \x20   mul.f32 %c{b0},%c{b0},%sc2; mul.f32 %c{b1},%c{b1},%sc2; mul.f32 %c{b2},%c{b2},%sc3; mul.f32 %c{b3},%c{b3},%sc3;",
                a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
                b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
            );
        }
    }
    if dual {
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, 1; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n"
        );
        for half in 0..2usize {
            let base_c = half * 32;
            let base_n = half * 32;
            let base_b = half * 64;
            let _ = write!(
                out,
                "    add.u32 %r58, %r56, {n0}; setp.lt.u32 %p2, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n1}; setp.lt.u32 %p3, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n2}; setp.lt.u32 %p4, %r58, %r57;\n\
                 \x20   add.u32 %r58, %r56, {n3}; setp.lt.u32 %p5, %r58, %r57;\n",
                n0 = base_n, n1 = base_n + 8, n2 = base_n + 16, n3 = base_n + 24,
            );
            let rows = [
                ("%p6", "%rd12", base_c, base_c + 4, base_c + 8, base_c + 12),
                ("%p7", "%rd13", base_c + 2, base_c + 6, base_c + 10, base_c + 14),
                ("%p8", "%rd14", base_c + 16, base_c + 20, base_c + 24, base_c + 28),
                ("%p9", "%rd15", base_c + 18, base_c + 22, base_c + 26, base_c + 30),
            ];
            for (rp, ptr, c0, c1, c2, c3) in rows {
                for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                    let b_off = base_b + j * 16;
                    let _ = writeln!(
                        out,
                        "    cvt.rn.bf16x2.f32 %pk0, %c{}, %c{}; and.pred %p10,{rp},{cp}; @%p10 st.global.u32 [{ptr} + {b_off}], %pk0;",
                        c_lo + 1, c_lo
                    );
                }
            }
        }
    } else {
        // 4-pass zero-extra-SMEM fused Had128(d_w2_svh) * d_rw + BF16 scatter in dead s_A[0..32768)!
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
             \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
             \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, 1; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   and.b32 %r58, %r34, 32; add.u32 %r58, %r58, %r50; shl.b32 %r58, %r58, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, smem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   // 16 warps read 4 rows/warp = 64 rows/pass (4 * 512 = 2048 B/warp)\n\
             \x20   shl.b32 %r58, %r5, 11; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r61, smem; add.u32 %r61, %r61, %r58; add.u32 %r61, %r61, %r59;\n\
             \x20   shl.b32 %r62, %r5, 2;\n\
             \x20   shr.u32 %r48, %r5, 2; // warp_grp 0..3\n\
             \x20   bar.sync 0;\n"
        );
        for hm in 0..4usize {
            let m_off = hm * 64;
            let _ = write!(
                out,
                "    setp.eq.u32 %p10, %r48, {hm};\n\
                 \x20   @!%p10 bra {lbl}_HS_RD{hm};\n"
            );
            for half in 0..2usize {
                let base_c = half * 32;
                let base_b = half * 128;
                let _ = write!(
                    out,
                    "    st.shared.v2.f32 [%r60 + {b00}], {{%c{c0}, %c{c1}}};  st.shared.v2.f32 [%r60 + {b01}], {{%c{c4}, %c{c5}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b02}], {{%c{c8}, %c{c9}}};  st.shared.v2.f32 [%r60 + {b03}], {{%c{c12},%c{c13}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b10}], {{%c{c2}, %c{c3}}};  st.shared.v2.f32 [%r60 + {b11}], {{%c{c6}, %c{c7}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b12}], {{%c{c10},%c{c11}}}; st.shared.v2.f32 [%r60 + {b13}], {{%c{c14},%c{c15}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b20}], {{%c{c16},%c{c17}}}; st.shared.v2.f32 [%r60 + {b21}], {{%c{c20},%c{c21}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b22}], {{%c{c24},%c{c25}}}; st.shared.v2.f32 [%r60 + {b23}], {{%c{c28},%c{c29}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b30}], {{%c{c18},%c{c19}}}; st.shared.v2.f32 [%r60 + {b31}], {{%c{c22},%c{c23}}};\n\
                     \x20   st.shared.v2.f32 [%r60 + {b32}], {{%c{c26},%c{c27}}}; st.shared.v2.f32 [%r60 + {b33}], {{%c{c30},%c{c31}}};\n",
                    b00 = base_b,        b01 = base_b + 32,   b02 = base_b + 64,   b03 = base_b + 96,
                    b10 = 4096 + base_b, b11 = 4128 + base_b, b12 = 4160 + base_b, b13 = 4192 + base_b,
                    b20 = 8192 + base_b, b21 = 8224 + base_b, b22 = 8256 + base_b, b23 = 8288 + base_b,
                    b30 = 12288 + base_b, b31 = 12320 + base_b, b32 = 12352 + base_b, b33 = 12384 + base_b,
                    c0 = base_c, c1 = base_c + 1, c2 = base_c + 2, c3 = base_c + 3,
                    c4 = base_c + 4, c5 = base_c + 5, c6 = base_c + 6, c7 = base_c + 7,
                    c8 = base_c + 8, c9 = base_c + 9, c10 = base_c + 10, c11 = base_c + 11,
                    c12 = base_c + 12, c13 = base_c + 13, c14 = base_c + 14, c15 = base_c + 15,
                    c16 = base_c + 16, c17 = base_c + 17, c18 = base_c + 18, c19 = base_c + 19,
                    c20 = base_c + 20, c21 = base_c + 21, c22 = base_c + 22, c23 = base_c + 23,
                    c24 = base_c + 24, c25 = base_c + 25, c26 = base_c + 26, c27 = base_c + 27,
                    c28 = base_c + 28, c29 = base_c + 29, c30 = base_c + 30, c31 = base_c + 31,
                );
            }
            let _ = write!(
                out,
                "{lbl}_HS_RD{hm}:\n\
                 \x20   bar.sync 0;\n\
                 \x20   mov.u32 %r63, 0;\n\
                 \x20   add.u32 %r64, %r62, {m_off};\n\
                 \x20   mov.u32 %r65, %r61;\n\
                 {lbl}_HS_L{hm}:\n\
                 \x20   setp.ge.u32 %p11, %r64, %r40;\n\
                 \x20   @%p11 bra {lbl}_HS_N{hm};\n\
                 \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r65];\n\
                 {had}\
                 \x20   add.u32 %r58, %r45, %r64; cvt.u64.u32 %rd12, %r58; shl.b64 %rd12, %rd12, 2;\n\
                 \x20   add.u64 %rd13, %rd27, %rd12; ld.global.nc.u32 %r58, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd28, %rd12; ld.global.nc.u32 %r59, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd29, %rd12; ld.global.nc.f32 %f15, [%rd13];\n\
                 \x20   mul.f32 %f0,%f0,%sv0; mul.f32 %f0,%f0,%f15;\n\
                 \x20   mul.f32 %f1,%f1,%sv1; mul.f32 %f1,%f1,%f15;\n\
                 \x20   mul.f32 %f2,%f2,%sv2; mul.f32 %f2,%f2,%f15;\n\
                 \x20   mul.f32 %f3,%f3,%sv3; mul.f32 %f3,%f3,%f15;\n\
                 \x20   shl.b32 %r58, %r58, 3; add.u32 %r58, %r58, %r59;\n\
                 \x20   cvt.u64.u32 %rd13, %r58; mul.lo.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd30, %rd13;\n\
                 \x20   cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;\n\
                 \x20   st.global.v2.u32 [%rd13], {{%pk0, %pk1}};\n\
                 {lbl}_HS_N{hm}:\n\
                 \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
                 \x20   setp.lt.u32 %p12, %r63, 4; @%p12 bra {lbl}_HS_L{hm};\n",
                had = HAD128_INLINE_PTX,
            );
            if hm < 3 {
                out.push_str("    bar.sync 0;\n");
            }
        }
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// 21 & 22. Wave D1b: `4step_64x128_e4m3` (`BM=64, BN=128, BK=64`, `2x4` warp grid -> `32` FP32 accum
/// regs, `26,624 B` SMEM -> `3` CTAs/SM = 50% occ!, interleaved EXL3 decode + FP8 MMA, BF16 output/slots!).
/// Lean 4 Theorem 12.2: Eliminates 2x wasted `BM=128` padding on `run_m in 1..=64` (75-95% of 2K-4K experts)!
/// Grid = (`n_blocks / 8`, `dual ? 2 : 1`, `num_experts`), Block = 256.
fn emit_pf_64x128_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool, bf16_out: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_e4m3,\n\
         \x20   .param .u64 p_x1_e4m3,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_e4m3,\n\
         \x20   .param .u64 p_sc,\n\
         \x20   .param .u64 p_tok_idx,\n\
         \x20   .param .u64 p_rk,\n\
         \x20   .param .u64 p_rw,\n\
         \x20   .param .u64 p_slots,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   shl.b32 %r42, %r41, 7;\n\
         \x20   setp.ge.u32 %p0, %r42, %r40; @%p0 bra __SUB_EX__;\n\
         \x20   add.u32 %r45, %r45, %r42;\n\
         \x20   sub.u32 %r40, %r40, %r42;\n\
         \x20   min.u32 %r40, %r40, 128;\n\
         \x20   ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_e4m3];\n\
         \x20   ld.param.u64 %rd26, [p_sc];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64]; // d_w2_svh!"
    };
    let load_ptrs = load_ptrs.replace("__SUB_EX__", &format!("{lbl}_EX"));
    let n_stride_sh = if bf16_out { 5 } else { 6 };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[24576];
    .shared .align 16 .b8  s_tile[8192];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b, %r_sza0;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>, %pk<2>;
    .reg .b32 %am<8>, %bn<8>;
    .reg .b32 %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<4>, %sv<4>, %f<16>;
    .reg .f32 %c<32>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=64)
{load_ptrs}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 3;                      // nb0 = ctaid.x * 8 (128 cols)
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4; // K bytes
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, {n_stride_sh};
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23;
"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
    );
    if dual {
        let _ = write!(out, "    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;\n");
    }
    let _ = write!(
        out,
        r#"    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31
    // Wave D2c (Lean 4 Theorem 14.2): 2-stage cp.async.cg into s_tile[2][8][4][128 B] -> <= 80 regs = 3 CTAs/SM!
    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    shl.b32 %r19, %r6, 3; add.u32 %r19, %r19, 257; mul.lo.u32 %r20, %r19, %r8; sub.u32 %r20, %r20, 16;
    shl.b32 %r16, %r8, 1; add.u32 %r16, %r16, 1; shl.b32 %r19, %r6, 2; add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16; add.u32 %r16, %r16, %r8; sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5; setp.ge.u32 %p1, %r22, %r7; sub.u32 %r23, %r22, %r7; selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1; setp.ge.u32 %p1, %r23, %r7; selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1; setp.ge.u32 %p1, %r24, %r7; selp.u32 %r24, 0, %r24, %p1;
    // Wave H2b (Lean 4 Theorem 17.3): Coalesced 8nb 128B-line cp.async into s_tile[2][4][1024 B]!
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r5, %r15; mov.u32 %r16, s_tile; add.u32 %r10, %r10, %r16;
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    and.b32 %r14, %r5, 3;
    shr.u32 %r15, %r5, 2; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6;
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 2;

    // Swizzled s_B[128x64 B] at s_mem + 8192
    shr.u32 %r50, %r6, 2;
    and.b32 %r51, %r6, 3;
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 1; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 8192; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 1x16B cp.async s_A[64x64 B] at s_mem + 0 (256 * 16 = 4096 B)
    shr.u32 %r11, %r4, 2;
    and.b32 %r12, %r4, 3;
    sub.u32 %r52, %r40, 1;
    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza0, 16, 0, %p5;
    min.u32 %r53, %r11, %r52;
    cvt.u64.u32 %rd9, %r53; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_mem; add.u32 %r_sa_st, %r58, %r55;

    // ldmatrix.x4 read addresses (2x4 warp grid: wm = (w>>2)*32, wn = (w&3)*32)
    shr.u32 %r34, %r5, 2; shl.b32 %r34, %r34, 5;
    and.b32 %r35, %r5, 3; shl.b32 %r35, %r35, 5;
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_mem;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r58, %r58, 8192;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;
"#
    );
    for i in 0..32u32 {
        let _ = write!(out, "    mov.f32 %c{i}, 0.0;");
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    let dec64 = |off: u32| {
        FP8_HALFINT_DECODE8_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec64_b15 = |off: u32| {
        FP8_DECODE8_B15_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec64_b10 = |off: u32| {
        FP8_DECODE8_B10_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec64_b20 = |off: u32| {
        FP8_DECODE8_B20_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec64_b25 = |off: u32| {
        FP8_DECODE8_B25_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec64_b30 = |off: u32| {
        FP8_DECODE8_B30_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec64_b40 = |off: u32| {
        FP8_DECODE8_B40_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec64(0);
    let d1 = dec64(1024);
    let d2 = dec64(2048);
    let d3 = dec64(3072);
    let b0 = dec64_b15(0);
    let b1 = dec64_b15(1024);
    let b2 = dec64_b15(2048);
    let b3 = dec64_b15(3072);
    let t0 = dec64_b10(0);
    let t1 = dec64_b10(1024);
    let t2 = dec64_b10(2048);
    let t3 = dec64_b10(3072);
    let u0 = dec64_b20(0);
    let u1 = dec64_b20(1024);
    let u2 = dec64_b20(2048);
    let u3 = dec64_b20(3072);
    let v0 = dec64_b25(0);
    let v1 = dec64_b25(1024);
    let v2 = dec64_b25(2048);
    let v3 = dec64_b25(3072);
    let w0 = dec64_b30(0);
    let w1 = dec64_b30(1024);
    let w2 = dec64_b30(2048);
    let w3 = dec64_b30(3072);
    let q0 = dec64_b40(0);
    let q1 = dec64_b40(1024);
    let q2 = dec64_b40(2048);
    let q3 = dec64_b40(3072);
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 2;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    cp.async.cg.shared.global [%r_sa_st], [%rd9], 16, %r_sza0;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 4096;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u16 [%r_sb_st0 +   0], %eb0; st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2; st.shared.u16 [%r_sb_st0 + 520], %eb3;
{d1}
    st.shared.u16 [%r_sb_st1 +   0], %eb0; st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2; st.shared.u16 [%r_sb_st1 + 520], %eb3;
{d2}
    st.shared.u16 [%r_sb_st2 +   0], %eb0; st.shared.u16 [%r_sb_st2 + 512], %eb1;
    st.shared.u16 [%r_sb_st2 +   8], %eb2; st.shared.u16 [%r_sb_st2 + 520], %eb3;
{d3}
    st.shared.u16 [%r_sb_st3 +   0], %eb0; st.shared.u16 [%r_sb_st3 + 512], %eb1;
    st.shared.u16 [%r_sb_st3 +   8], %eb2; st.shared.u16 [%r_sb_st3 + 520], %eb3;
    cp.async.wait_group 0;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 4096;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b, 8192;
    mov.u32 %r_tstg, 0;  mov.u32 %r_tnxt, 4096;
    setp.eq.u32 %p13, %r2, 24;
    @%p13 bra {lbl}_LOOP15;
    setp.eq.u32 %p13, %r2, 16;
    @%p13 bra {lbl}_LOOP10;
    setp.eq.u32 %p13, %r2, 32;
    @%p13 bra {lbl}_LOOP20;
    setp.eq.u32 %p13, %r2, 40;
    @%p13 bra {lbl}_LOOP25;
    setp.eq.u32 %p13, %r2, 48;
    @%p13 bra {lbl}_LOOP30;
    setp.eq.u32 %p13, %r2, 64;
    @%p13 bra {lbl}_LOOP40;
"#,
        lbl = lbl,
        d0 = d0,
        d1 = d1,
        d2 = d2,
        d3 = d3,
    );
    let emit_8_mma = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0, %c1, %c2, %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4, %c5, %c6, %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4, %c5, %c6, %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8, %c9, %c10,%c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8, %c9, %c10,%c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12,%c13,%c14,%c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12,%c13,%c14,%c15}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c16,%c17,%c18,%c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16,%c17,%c18,%c19}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c20,%c21,%c22,%c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20,%c21,%c22,%c23}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c24,%c25,%c26,%c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24,%c25,%c26,%c27}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c28,%c29,%c30,%c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28,%c29,%c30,%c31}};\n"
        );
    };
    for (suf, k0, k1, k2, k3, need_d2) in [
        ("", &d0, &d1, &d2, &d3, true),
        ("15", &b0, &b1, &b2, &b3, false),
        ("10", &t0, &t1, &t2, &t3, false),
        ("20", &u0, &u1, &u2, &u3, false),
        ("25", &v0, &v1, &v2, &v3, true),
        ("30", &w0, &w1, &w2, &w3, true),
        ("40", &q0, &q1, &q2, &q3, true),
    ] {
        let _ = write!(
            out,
            r#"{lbl}_LOOP{suf}:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_COMP_ONLY;

    add.u64 %rd9, %rd9, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca], [%rd9], 16, %r_sza0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra {lbl}_NO_TPF{suf};
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
{lbl}_NO_TPF{suf}:
    cp.async.commit_group;
"#
        );
        emit_8_mma(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k1}\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n"
        );
        emit_8_mma(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k2}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k3}\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg_a, %r_stg_a, 4096;\n\
             \x20   xor.b32 %r_nxt_a, %r_nxt_a, 4096;\n\
             \x20   xor.b32 %r_stg_b, %r_stg_b, 8192;\n\
             \x20   xor.b32 %r_nxt_b, %r_nxt_b, 8192;\n\
             \x20   xor.b32 %r_tstg,  %r_tstg,  4096;\n\
             \x20   xor.b32 %r_tnxt,  %r_tnxt,  4096;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_8_mma(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_8_mma(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n\
         \x20   mov.f32 %sc0,0.0; mov.f32 %sc1,0.0; mov.f32 %sc2,0.0; mov.f32 %sc3,0.0;\n\
         \x20   cvt.u64.u32 %rd10, %r52; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd26, %rd10;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd10 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd10 + 32];\n\
         \x20   @%p8 ld.global.nc.f32 %sc2, [%rd10 + 64];\n\
         \x20   @%p9 ld.global.nc.f32 %sc3, [%rd10 + 96];\n"
    );
    for j in 0..4usize {
        let g0 = j * 4;
        let g1 = 16 + j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %c{a0},%c{a0},%sc0; mul.f32 %c{a1},%c{a1},%sc0; mul.f32 %c{a2},%c{a2},%sc1; mul.f32 %c{a3},%c{a3},%sc1;\n\
             \x20   mul.f32 %c{b0},%c{b0},%sc2; mul.f32 %c{b1},%c{b1},%sc2; mul.f32 %c{b2},%c{b2},%sc3; mul.f32 %c{b3},%c{b3},%sc3;",
            a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
            b0 = g1, b1 = g1 + 1, b2 = g1 + 2, b3 = g1 + 3,
        );
    }
    if dual {
        let col_sh = if bf16_out { 1 } else { 2 };
        let step_b = if bf16_out { 16 } else { 32 };
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, {col_sh}; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n\
             \x20   add.u32 %r58, %r56,  0; setp.lt.u32 %p2, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56,  8; setp.lt.u32 %p3, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 16; setp.lt.u32 %p4, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 24; setp.lt.u32 %p5, %r58, %r57;\n"
        );
        let rows = [
            ("%p6", "%rd12", 0usize, 4, 8, 12),
            ("%p7", "%rd13", 2, 6, 10, 14),
            ("%p8", "%rd14", 16, 20, 24, 28),
            ("%p9", "%rd15", 18, 22, 26, 30),
        ];
        for (rp, ptr, c0, c1, c2, c3) in rows {
            for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                let b_off = j * step_b;
                if bf16_out {
                    let _ = writeln!(
                        out,
                        "    cvt.rn.bf16x2.f32 %pk0, %c{}, %c{}; and.pred %p10,{rp},{cp}; @%p10 st.global.u32 [{ptr} + {b_off}], %pk0;",
                        c_lo + 1, c_lo
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                        c_lo, c_lo + 1
                    );
                }
            }
        }
    } else {
        // Zero-extra-SMEM 2-pass (32x128 F32 = 16,384 B <= 24,576 B dead s_mem) fused Had128 + scatter!
        let col_sh = if bf16_out { 1 } else { 2 };
        let store_slots = if bf16_out {
            "    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;\n\
             \x20   st.global.v2.u32 [%rd13], {%pk0, %pk1};"
        } else {
            "    st.global.v4.f32 [%rd13], {%f0,%f1,%f2,%f3};"
        };
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
             \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
             \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, {col_sh}; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   // Store base inside s_mem[0..16384): row = g (0..7) * 512 + (wn + 2*t)*4\n\
             \x20   shl.b32 %r58, %r50, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, s_mem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   // Read base for warp w's 4 rows (w * 2048 + lane * 16)\n\
             \x20   shl.b32 %r58, %r5, 11; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r61, s_mem; add.u32 %r61, %r61, %r58; add.u32 %r61, %r61, %r59;\n\
             \x20   shl.b32 %r62, %r5, 2; // w * 4\n\
             \x20   bar.sync 0;\n"
        );
        for hm in 0..2usize {
            let m_off = hm * 32;
            let cmp = if hm == 0 { "lt" } else { "ge" };
            let _ = write!(
                out,
                "    setp.{cmp}.u32 %p10, %r5, 4;\n\
                 \x20   @!%p10 bra {lbl}_HS_RD{hm};\n\
                 \x20   st.shared.v2.f32 [%r60 +     0], {{%c0,  %c1}};  st.shared.v2.f32 [%r60 +    32], {{%c4,  %c5}};\n\
                 \x20   st.shared.v2.f32 [%r60 +    64], {{%c8,  %c9}};  st.shared.v2.f32 [%r60 +    96], {{%c12, %c13}};\n\
                 \x20   st.shared.v2.f32 [%r60 +  4096], {{%c2,  %c3}};  st.shared.v2.f32 [%r60 +  4128], {{%c6,  %c7}};\n\
                 \x20   st.shared.v2.f32 [%r60 +  4160], {{%c10, %c11}}; st.shared.v2.f32 [%r60 +  4192], {{%c14, %c15}};\n\
                 \x20   st.shared.v2.f32 [%r60 +  8192], {{%c16, %c17}}; st.shared.v2.f32 [%r60 +  8224], {{%c20, %c21}};\n\
                 \x20   st.shared.v2.f32 [%r60 +  8256], {{%c24, %c25}}; st.shared.v2.f32 [%r60 +  8288], {{%c28, %c29}};\n\
                 \x20   st.shared.v2.f32 [%r60 + 12288], {{%c18, %c19}}; st.shared.v2.f32 [%r60 + 12320], {{%c22, %c23}};\n\
                 \x20   st.shared.v2.f32 [%r60 + 12352], {{%c26, %c27}}; st.shared.v2.f32 [%r60 + 12384], {{%c30, %c31}};\n\
                 {lbl}_HS_RD{hm}:\n\
                 \x20   bar.sync 0;\n\
                 \x20   mov.u32 %r63, 0;\n\
                 \x20   add.u32 %r64, %r62, {m_off};\n\
                 \x20   mov.u32 %r65, %r61;\n\
                 {lbl}_HS_L{hm}:\n\
                 \x20   setp.ge.u32 %p11, %r64, %r40;\n\
                 \x20   @%p11 bra {lbl}_HS_N{hm};\n\
                 \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r65];\n\
                 {had}\
                 \x20   add.u32 %r58, %r45, %r64; cvt.u64.u32 %rd12, %r58; shl.b64 %rd12, %rd12, 2;\n\
                 \x20   add.u64 %rd13, %rd27, %rd12; ld.global.nc.u32 %r58, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd28, %rd12; ld.global.nc.u32 %r59, [%rd13];\n\
                 \x20   add.u64 %rd13, %rd29, %rd12; ld.global.nc.f32 %f15, [%rd13];\n\
                 \x20   mul.f32 %f0,%f0,%sv0; mul.f32 %f0,%f0,%f15;\n\
                 \x20   mul.f32 %f1,%f1,%sv1; mul.f32 %f1,%f1,%f15;\n\
                 \x20   mul.f32 %f2,%f2,%sv2; mul.f32 %f2,%f2,%f15;\n\
                 \x20   mul.f32 %f3,%f3,%sv3; mul.f32 %f3,%f3,%f15;\n\
                 \x20   shl.b32 %r58, %r58, 3; add.u32 %r58, %r58, %r59;\n\
                 \x20   cvt.u64.u32 %rd13, %r58; mul.lo.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd30, %rd13;\n\
                 {store_slots}\n\
                 {lbl}_HS_N{hm}:\n\
                 \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
                 \x20   setp.lt.u32 %p12, %r63, 4; @%p12 bra {lbl}_HS_L{hm};\n",
                had = HAD128_INLINE_PTX,
            );
            if hm == 0 {
                out.push_str("    bar.sync 0;\n");
            }
        }
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// 22b. Wave F3 (Lean 4 Theorem 15.3): `4step_32x128_e4m3` (`BM=32, BN=128, BK=64`, `2x4` warp grid ->
/// only `16` FP32 accum regs, `28,672 B` SMEM -> `3` CTAs/SM, 1-pass fused `Had128 + BF16 scatter`,
/// zero-chain `LOOP15` for `1.5 bpw`). Eliminates 2x wasted `BM=64` padding on `run_m in 1..=32`!
/// Grid = (`n_blocks / 8`, `dual ? 2 : 1`, `num_experts`), Block = 256.
fn emit_pf_32x128_e4m3_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool, bf16_out: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_e4m3,\n\
         \x20   .param .u64 p_x1_e4m3,\n\
         \x20   .param .u64 p_sc0,\n\
         \x20   .param .u64 p_sc1,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_e4m3,\n\
         \x20   .param .u64 p_sc,\n\
         \x20   .param .u64 p_tok_idx,\n\
         \x20   .param .u64 p_rk,\n\
         \x20   .param .u64 p_rw,\n\
         \x20   .param .u64 p_slots,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_e4m3]; ld.param.u64 %rd23, [p_x1_e4m3]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_sc0];     ld.param.u64 %rd23, [p_sc1];     selp.u64 %rd26, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_e4m3];\n\
         \x20   ld.param.u64 %rd26, [p_sc];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64];"
    };
    let n_stride_sh = if bf16_out { 5 } else { 6 };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[20480];
    .shared .align 16 .b8  s_tile[8192];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b, %r_sza0;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b16 %eb<4>;
    .reg .b32 %ma<4>, %pk<2>;
    .reg .b32 %am<4>, %bn<8>;
    .reg .b32 %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sc<2>, %sv<4>, %f<16>;
    .reg .f32 %c<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];
{load_ptrs}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 3;
    setp.ge.u32 %p0, %r46, %r1; @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 4;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, {n_stride_sh};
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    shl.b64 %rd23, %rd22, 2;        add.u64 %rd26, %rd26, %rd23;
"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
    );
    if dual {
        let _ = write!(out, "    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;\n");
    }
    let _ = write!(
        out,
        r#"    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;
    shl.b32 %r19, %r6, 3; add.u32 %r19, %r19, 257; mul.lo.u32 %r20, %r19, %r8; sub.u32 %r20, %r20, 16;
    shl.b32 %r16, %r8, 1; add.u32 %r16, %r16, 1; shl.b32 %r19, %r6, 2; add.u32 %r19, %r19, 128;
    mul.lo.u32 %r16, %r19, %r16; add.u32 %r16, %r16, %r8; sub.u32 %r16, %r16, 16;
    selp.u32 %r20, %r16, %r20, %p4;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5; setp.ge.u32 %p1, %r22, %r7; sub.u32 %r23, %r22, %r7; selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1; setp.ge.u32 %p1, %r23, %r7; selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1; setp.ge.u32 %p1, %r24, %r7; selp.u32 %r24, 0, %r24, %p1;
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r5, %r15; mov.u32 %r16, s_tile; add.u32 %r10, %r10, %r16;
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    and.b32 %r14, %r5, 3;
    shr.u32 %r15, %r5, 2; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6;
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x36ee36ee;
    mov.b32 %hc1, 0xe131e131;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 2;

    // Swizzled s_B[128x64 B] at s_mem + 4096 (2 stages = 16,384 B)
    shr.u32 %r50, %r6, 2;
    and.b32 %r51, %r6, 3;
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 1; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 4096; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 1x16B cp.async s_A[32x64 B] at s_mem + 0 (first 128 threads: %p3 = tid < 128)
    setp.lt.u32 %p3, %r4, 128;
    shr.u32 %r11, %r4, 2;
    and.b32 %r12, %r4, 3;
    sub.u32 %r52, %r40, 1;
    setp.lt.u32 %p5, %r11, %r40; selp.u32 %r_sza0, 16, 0, %p5;
    min.u32 %r53, %r11, %r52;
    cvt.u64.u32 %rd9, %r53; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_mem; add.u32 %r_sa_st, %r58, %r55;

    // ldmatrix.x4 read addresses (2x4 warp grid: wm = (w>>2)*16, wn = (w&3)*32)
    shr.u32 %r34, %r5, 2; shl.b32 %r34, %r34, 4;
    and.b32 %r35, %r5, 3; shl.b32 %r35, %r35, 5;
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_mem;
    add.u32 %r_sa_rd0, %r58, %r54; add.u32 %r_sa_rd0, %r_sa_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sa_rd1, %r58, %r54; add.u32 %r_sa_rd1, %r_sa_rd1, %r55;

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r58, %r58, 4096;
    add.u32 %r_sb_rd0, %r58, %r54; add.u32 %r_sb_rd0, %r_sb_rd0, %r55;
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r_sb_rd1, %r58, %r54; add.u32 %r_sb_rd1, %r_sb_rd1, %r55;
"#
    );
    for i in 0..16u32 {
        let _ = write!(out, "    mov.f32 %c{i}, 0.0;");
        if i % 8 == 7 {
            out.push('\n');
        }
    }
    let dec32 = |off: u32| {
        FP8_HALFINT_DECODE8_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec32_b15 = |off: u32| {
        FP8_DECODE8_B15_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec32_b10 = |off: u32| {
        FP8_DECODE8_B10_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec32_b20 = |off: u32| {
        FP8_DECODE8_B20_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
    };
    let dec32_b25 = |off: u32| {
        FP8_DECODE8_B25_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec32_b30 = |off: u32| {
        FP8_DECODE8_B30_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec32_b40 = |off: u32| {
        FP8_DECODE8_B40_E4M3_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec32(0);
    let d1 = dec32(1024);
    let d2 = dec32(2048);
    let d3 = dec32(3072);
    let b0 = dec32_b15(0);
    let b1 = dec32_b15(1024);
    let b2 = dec32_b15(2048);
    let b3 = dec32_b15(3072);
    let t0 = dec32_b10(0);
    let t1 = dec32_b10(1024);
    let t2 = dec32_b10(2048);
    let t3 = dec32_b10(3072);
    let u0 = dec32_b20(0);
    let u1 = dec32_b20(1024);
    let u2 = dec32_b20(2048);
    let u3 = dec32_b20(3072);
    let v0 = dec32_b25(0);
    let v1 = dec32_b25(1024);
    let v2 = dec32_b25(2048);
    let v3 = dec32_b25(3072);
    let w0 = dec32_b30(0);
    let w1 = dec32_b30(1024);
    let w2 = dec32_b30(2048);
    let w3 = dec32_b30(3072);
    let q0 = dec32_b40(0);
    let q1 = dec32_b40(1024);
    let q2 = dec32_b40(2048);
    let q3 = dec32_b40(3072);
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 2;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    @%p3 cp.async.cg.shared.global [%r_sa_st], [%rd9], 16, %r_sza0;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 4096;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u16 [%r_sb_st0 +   0], %eb0; st.shared.u16 [%r_sb_st0 + 512], %eb1;
    st.shared.u16 [%r_sb_st0 +   8], %eb2; st.shared.u16 [%r_sb_st0 + 520], %eb3;
{d1}
    st.shared.u16 [%r_sb_st1 +   0], %eb0; st.shared.u16 [%r_sb_st1 + 512], %eb1;
    st.shared.u16 [%r_sb_st1 +   8], %eb2; st.shared.u16 [%r_sb_st1 + 520], %eb3;
{d2}
    st.shared.u16 [%r_sb_st2 +   0], %eb0; st.shared.u16 [%r_sb_st2 + 512], %eb1;
    st.shared.u16 [%r_sb_st2 +   8], %eb2; st.shared.u16 [%r_sb_st2 + 520], %eb3;
{d3}
    st.shared.u16 [%r_sb_st3 +   0], %eb0; st.shared.u16 [%r_sb_st3 + 512], %eb1;
    st.shared.u16 [%r_sb_st3 +   8], %eb2; st.shared.u16 [%r_sb_st3 + 520], %eb3;
    cp.async.wait_group 0;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 2048;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b, 8192;
    mov.u32 %r_tstg, 0;  mov.u32 %r_tnxt, 4096;
    setp.eq.u32 %p13, %r2, 24;
    @%p13 bra {lbl}_LOOP15;
    setp.eq.u32 %p13, %r2, 16;
    @%p13 bra {lbl}_LOOP10;
    setp.eq.u32 %p13, %r2, 32;
    @%p13 bra {lbl}_LOOP20;
    setp.eq.u32 %p13, %r2, 40;
    @%p13 bra {lbl}_LOOP25;
    setp.eq.u32 %p13, %r2, 48;
    @%p13 bra {lbl}_LOOP30;
    setp.eq.u32 %p13, %r2, 64;
    @%p13 bra {lbl}_LOOP40;
"#,
        lbl = lbl,
        d0 = d0,
        d1 = d1,
        d2 = d2,
        d3 = d3,
    );
    let emit_4_mma = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c0, %c1, %c2, %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c4, %c5, %c6, %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4, %c5, %c6, %c7}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c8, %c9, %c10,%c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8, %c9, %c10,%c11}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%c12,%c13,%c14,%c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12,%c13,%c14,%c15}};\n"
        );
    };
    for (suf, k0, k1, k2, k3, need_d2) in [
        ("", &d0, &d1, &d2, &d3, true),
        ("15", &b0, &b1, &b2, &b3, false),
        ("10", &t0, &t1, &t2, &t3, false),
        ("20", &u0, &u1, &u2, &u3, false),
        ("25", &v0, &v1, &v2, &v3, true),
        ("30", &w0, &w1, &w2, &w3, true),
        ("40", &q0, &q1, &q2, &q3, true),
    ] {
        let _ = write!(
            out,
            r#"{lbl}_LOOP{suf}:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_COMP_ONLY;

    add.u64 %rd9, %rd9, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    @%p3 cp.async.cg.shared.global [%r_ca], [%rd9], 16, %r_sza0;
    add.u32 %r_tmp, %r13, 1;
    setp.lt.u32 %p0, %r_tmp, %r42;
    @!%p0 bra {lbl}_NO_TPF{suf};
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, %r_tstg;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_cb], [%rd5], 16;
{lbl}_NO_TPF{suf}:
    cp.async.commit_group;
"#
        );
        emit_4_mma(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k1}\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n"
        );
        emit_4_mma(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k2}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             {k3}\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt_b;\n\
             \x20   st.shared.u16 [%r_cb +   0], %eb0; st.shared.u16 [%r_cb + 512], %eb1;\n\
             \x20   st.shared.u16 [%r_cb +   8], %eb2; st.shared.u16 [%r_cb + 520], %eb3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg_a, %r_stg_a, 2048;\n\
             \x20   xor.b32 %r_nxt_a, %r_nxt_a, 2048;\n\
             \x20   xor.b32 %r_stg_b, %r_stg_b, 8192;\n\
             \x20   xor.b32 %r_nxt_b, %r_nxt_b, 8192;\n\
             \x20   xor.b32 %r_tstg,  %r_tstg,  4096;\n\
             \x20   xor.b32 %r_tnxt,  %r_tnxt,  4096;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_4_mma(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_4_mma(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   mov.f32 %sc0,0.0; mov.f32 %sc1,0.0;\n\
         \x20   cvt.u64.u32 %rd10, %r52; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd26, %rd10;\n\
         \x20   @%p6 ld.global.nc.f32 %sc0, [%rd10 +  0];\n\
         \x20   @%p7 ld.global.nc.f32 %sc1, [%rd10 + 32];\n"
    );
    for j in 0..4usize {
        let g0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %c{a0},%c{a0},%sc0; mul.f32 %c{a1},%c{a1},%sc0; mul.f32 %c{a2},%c{a2},%sc1; mul.f32 %c{a3},%c{a3},%sc1;",
            a0 = g0, a1 = g0 + 1, a2 = g0 + 2, a3 = g0 + 3,
        );
    }
    if dual {
        let col_sh = if bf16_out { 1 } else { 2 };
        let step_b = if bf16_out { 16 } else { 32 };
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, {col_sh}; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11;\n\
             \x20   add.u32 %r58, %r56,  0; setp.lt.u32 %p2, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56,  8; setp.lt.u32 %p3, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 16; setp.lt.u32 %p4, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 24; setp.lt.u32 %p5, %r58, %r57;\n"
        );
        let rows = [
            ("%p6", "%rd12", 0usize, 4, 8, 12),
            ("%p7", "%rd13", 2, 6, 10, 14),
        ];
        for (rp, ptr, c0, c1, c2, c3) in rows {
            for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                let b_off = j * step_b;
                if bf16_out {
                    let _ = writeln!(
                        out,
                        "    cvt.rn.bf16x2.f32 %pk0, %c{}, %c{}; and.pred %p10,{rp},{cp}; @%p10 st.global.u32 [{ptr} + {b_off}], %pk0;",
                        c_lo + 1, c_lo
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                        c_lo, c_lo + 1
                    );
                }
            }
        }
    } else {
        // 1-PASS fused Had128 + BF16 scatter inside dead s_mem[0..16384) <= 20,480 B!
        let col_sh = if bf16_out { 1 } else { 2 };
        let store_slots = if bf16_out {
            "    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;\n\
             \x20   st.global.v2.u32 [%rd13], {%pk0, %pk1};"
        } else {
            "    st.global.v4.f32 [%rd13], {%f0,%f1,%f2,%f3};"
        };
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0;\n\
             \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2;\n\
             \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, {col_sh}; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   // Store base inside dead s_mem[0..16384): row = (wm + g)*512 + (wn + 2*t)*4\n\
             \x20   add.u32 %r58, %r34, %r50; shl.b32 %r58, %r58, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, s_mem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   bar.sync 0;\n\
             \x20   st.shared.v2.f32 [%r60 +    0], {{%c0,  %c1}};  st.shared.v2.f32 [%r60 +   32], {{%c4,  %c5}};\n\
             \x20   st.shared.v2.f32 [%r60 +   64], {{%c8,  %c9}};  st.shared.v2.f32 [%r60 +   96], {{%c12, %c13}};\n\
             \x20   st.shared.v2.f32 [%r60 + 4096], {{%c2,  %c3}};  st.shared.v2.f32 [%r60 + 4128], {{%c6,  %c7}};\n\
             \x20   st.shared.v2.f32 [%r60 + 4160], {{%c10, %c11}}; st.shared.v2.f32 [%r60 + 4192], {{%c14, %c15}};\n\
             \x20   bar.sync 0;\n\
             \x20   shl.b32 %r58, %r5, 11; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r65, s_mem; add.u32 %r65, %r65, %r58; add.u32 %r65, %r65, %r59;\n\
             \x20   shl.b32 %r64, %r5, 2;\n\
             \x20   mov.u32 %r63, 0;\n\
             {lbl}_HS_L:\n\
             \x20   setp.ge.u32 %p11, %r64, %r40;\n\
             \x20   @%p11 bra {lbl}_HS_N;\n\
             \x20   ld.shared.v4.f32 {{%f0,%f1,%f2,%f3}}, [%r65];\n\
             {had}\
             \x20   add.u32 %r58, %r45, %r64; cvt.u64.u32 %rd12, %r58; shl.b64 %rd12, %rd12, 2;\n\
             \x20   add.u64 %rd13, %rd27, %rd12; ld.global.nc.u32 %r58, [%rd13];\n\
             \x20   add.u64 %rd13, %rd28, %rd12; ld.global.nc.u32 %r59, [%rd13];\n\
             \x20   add.u64 %rd13, %rd29, %rd12; ld.global.nc.f32 %f15, [%rd13];\n\
             \x20   mul.f32 %f0,%f0,%sv0; mul.f32 %f0,%f0,%f15;\n\
             \x20   mul.f32 %f1,%f1,%sv1; mul.f32 %f1,%f1,%f15;\n\
             \x20   mul.f32 %f2,%f2,%sv2; mul.f32 %f2,%f2,%f15;\n\
             \x20   mul.f32 %f3,%f3,%sv3; mul.f32 %f3,%f3,%f15;\n\
             \x20   shl.b32 %r58, %r58, 3; add.u32 %r58, %r58, %r59;\n\
             \x20   cvt.u64.u32 %rd13, %r58; mul.lo.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd30, %rd13;\n\
             {store_slots}\n\
             {lbl}_HS_N:\n\
             \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
             \x20   setp.lt.u32 %p12, %r63, 4; @%p12 bra {lbl}_HS_L;\n",
            had = HAD128_INLINE_PTX,
        );
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// with 1-CTA-per-token LPT-ordered FP16 TC (`32 heads x 32 keys x 128`, `8,832 B` SMEM -> 6+ CTAs/SM).
/// Requires: `ih == 32`, `idim == 128`. Grid = (`batch_m`, 1, 1), Block = (`128`, 1, 1).
fn emit_csa2_indexer_tc_f16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_csa2_indexer_tc_f16_f32(
    .param .u64 p_iq,
    .param .u64 p_iw,
    .param .u64 p_ik,
    .param .u64 p_scores,
    .param .u32 p_base_pos,
    .param .u32 p_ratio,
    .param .u32 p_n_comp_end,
    .param .u32 p_ih,
    .param .f32 p_w_scale,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u16 s_k[4352];    // 32 keys x 136 f16 (stride = 272 B -> 0 bank conflicts!)
    .shared .align 16 .f32 s_sum[32];    // 32 key partial sums across wg=0 and wg=1
    .reg .pred %p<10>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .b32 %qa<32>, %mb<2>;
    .reg .f32 %d<4>, %e<4>, %f<16>, %w0, %w1, %ws;

    ld.param.u64 %rd0, [p_iq];
    ld.param.u64 %rd1, [p_iw];
    ld.param.u64 %rd2, [p_ik];
    ld.param.u64 %rd3, [p_scores];
    ld.param.u32 %r0,  [p_base_pos];
    ld.param.u32 %r1,  [p_ratio];
    ld.param.u32 %r2,  [p_n_comp_end];
    ld.param.f32 %ws,  [p_w_scale];
    ld.param.u32 %r3,  [p_batch_m];

    // LPT schedule: longest tokens run first (zero tail wave!)
    mov.u32 %r4, %ctaid.x;
    sub.u32 %r4, %r3, %r4;
    sub.u32 %r4, %r4, 1;               // m = batch_m - 1 - ctaid.x
    mov.u32 %r5, %tid.x;               // 0..127
    shr.u32 %r6, %r5, 5;               // warp 0..3
    and.b32 %r7, %r5, 31;              // lane 0..31
    shr.u32 %r8, %r6, 1;               // wg 0..1 (head group: 0..15 or 16..31)
    and.b32 %r9, %r6, 1;               // kh 0..1 (key half: 0..15 or 16..31)
    shr.u32 %r10, %r7, 2;              // g 0..7
    and.b32 %r11, %r7, 3;              // t 0..3
    shl.b32 %r12, %r11, 1;             // 2*t

    // vis = min((base_pos + m + 1) / ratio, n_comp_end)
    add.u32 %r13, %r0, %r4;
    add.u32 %r13, %r13, 1;
    div.u32 %r13, %r13, %r1;
    min.u32 %r13, %r13, %r2;

    // Row base in scores: p_scores + m * n_comp_end * 4
    mul.wide.u32 %rd4, %r4, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;

    // Fill -inf for j in vis..n_comp_end
    add.u32 %r14, %r13, %r5;
L_IDXTC_INF:
    setp.ge.u32 %p0, %r14, %r2;
    @%p0 bra L_IDXTC_INF_DONE;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], 0fFF800000;
    add.u32 %r14, %r14, 128;
    bra L_IDXTC_INF;
L_IDXTC_INF_DONE:
    setp.eq.u32 %p0, %r13, 0;
    @%p0 bra L_IDXTC_EX;

    // Preload Q[m, h0 = wg*16 + g, 0..128] and Q[m, h1 = h0 + 8, 0..128] into %qa0..%qa31 (FP16)
    shl.b32 %r15, %r8, 4; add.u32 %r15, %r15, %r10; // h0 = wg*16 + g
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r15; // m*32 + h0
    cvt.u64.u32 %rd5, %r16; shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd1, %rd6; // &iw[m, h0]
    ld.global.nc.f32 %w0, [%rd6 +  0]; mul.f32 %w0, %w0, %ws;
    ld.global.nc.f32 %w1, [%rd6 + 32]; mul.f32 %w1, %w1, %ws;

    shl.b64 %rd5, %rd5, 9; // (m*32 + h0) * 512 B
    shl.b32 %r17, %r12, 2; cvt.u64.u32 %rd7, %r17; // (2*t) * 4 B
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd7; // q_h0_ptr
    add.u64 %rd6, %rd5, 4096;                           // q_h1_ptr (+8*512 B)
"#,
    );
    for k in 0..8u32 {
        let off = k * 64;
        let q0 = k * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd5 + {o0}]; cvt.rn.f16x2.f32 %qa{q0}, %f1, %f0;\n\
             \x20   ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd6 + {o0}]; cvt.rn.f16x2.f32 %qa{q1}, %f3, %f2;\n\
             \x20   ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd5 + {o1}]; cvt.rn.f16x2.f32 %qa{q2}, %f5, %f4;\n\
             \x20   ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd6 + {o1}]; cvt.rn.f16x2.f32 %qa{q3}, %f7, %f6;\n",
            o0 = off,
            o1 = off + 32,
        );
    }
    out.push_str(
        r#"    // Precompute SMEM addresses:
    //   %rd10 = s_k + warp*272 + lane*8  (cooperative load of 8 keys per thread, +1088 per 4 keys)
    //   %rd11 = lane * 16                (global byte offset for thread's 4 floats in ik)
    //   %rd12 = s_k + (kh*16 + g)*272 + t*4  (B-frag base for keys 0..7; +2176 for keys 8..15)
    //   %rd13 = s_sum + (kh*16 + 2*t)*4
    mov.u64 %rd8, s_k;
    mul.lo.u32 %r18, %r6, 272; shl.b32 %r19, %r7, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd10, %r18; add.u64 %rd10, %rd8, %rd10;
    cvt.u64.u32 %rd11, %r7; shl.b64 %rd11, %rd11, 4;

    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r10; // kh*16 + g
    mul.lo.u32 %r18, %r18, 272; shl.b32 %r19, %r11, 2; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd12, %r18; add.u64 %rd12, %rd8, %rd12;

    mov.u64 %rd9, s_sum;
    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r12; // kh*16 + 2*t
    shl.b32 %r19, %r18, 2; cvt.u64.u32 %rd13, %r19; add.u64 %rd13, %rd9, %rd13;

    setp.eq.u32 %p5, %r8, 0;
    setp.lt.u32 %p6, %r7, 4;
    and.pred %p7, %p5, %p6;            // wg == 0 && lane < 4
    setp.eq.u32 %p8, %r8, 1;
    and.pred %p8, %p8, %p6;            // wg == 1 && lane < 4

    mov.u32 %r20, 0;                   // j0 = 0, 32, 64, ...
L_IDXTC_JLOOP:
    // Load 32 keys (2 batches of 4 keys per warp -> 8 keys per thread)
    mov.u32 %r21, 0;
    mov.u64 %rd14, %rd10;
L_IDXTC_KLOAD:
    add.u32 %r22, %r20, %r6; add.u32 %r22, %r22, %r21;
    add.u32 %r23, %r22, 4;
    add.u32 %r24, %r22, 8;
    add.u32 %r25, %r22, 12;
    setp.lt.u32 %p1, %r22, %r13;
    setp.lt.u32 %p2, %r23, %r13;
    setp.lt.u32 %p3, %r24, %r13;
    setp.lt.u32 %p4, %r25, %r13;
    mov.f32 %f0,0.0; mov.f32 %f1,0.0; mov.f32 %f2,0.0; mov.f32 %f3,0.0;
    mov.f32 %f4,0.0; mov.f32 %f5,0.0; mov.f32 %f6,0.0; mov.f32 %f7,0.0;
    mov.f32 %f8,0.0; mov.f32 %f9,0.0; mov.f32 %f10,0.0; mov.f32 %f11,0.0;
    mov.f32 %f12,0.0; mov.f32 %f13,0.0; mov.f32 %f14,0.0; mov.f32 %f15,0.0;
    cvt.u64.u32 %rd15, %r22; shl.b64 %rd15, %rd15, 9; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;
    @%p1 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd15];
    cvt.u64.u32 %rd15, %r23; shl.b64 %rd15, %rd15, 9; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;
    @%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd15];
    cvt.u64.u32 %rd15, %r24; shl.b64 %rd15, %rd15, 9; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;
    @%p3 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd15];
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 9; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;
    @%p4 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd15];
    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd14 +    0], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd14 + 1088], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd14 + 2176], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd14 + 3264], {%mb0, %mb1};
    add.u64 %rd14, %rd14, 4352;
    add.u32 %r21, %r21, 16;
    setp.lt.u32 %p1, %r21, 32;
    @%p1 bra L_IDXTC_KLOAD;
    bar.sync 0;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;
"#,
    );
    for k in 0..8u32 {
        let bo0 = k * 32;
        let bo1 = bo0 + 16;
        let be0 = 2176 + bo0;
        let be1 = be0 + 16;
        let q0 = k * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.shared.b32 %mb0, [%rd12 + {bo0}]; ld.shared.b32 %mb1, [%rd12 + {bo1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   ld.shared.b32 %mb0, [%rd12 + {be0}]; ld.shared.b32 %mb1, [%rd12 + {be1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%e0, %e1, %e2, %e3}};\n"
        );
    }
    out.push_str(
        r#"    max.f32 %d0, %d0, 0.0; max.f32 %d1, %d1, 0.0; max.f32 %d2, %d2, 0.0; max.f32 %d3, %d3, 0.0;
    max.f32 %e0, %e0, 0.0; max.f32 %e1, %e1, 0.0; max.f32 %e2, %e2, 0.0; max.f32 %e3, %e3, 0.0;
    mul.f32 %d0, %d0, %w0; fma.rn.f32 %d0, %d2, %w1, %d0;
    mul.f32 %d1, %d1, %w0; fma.rn.f32 %d1, %d3, %w1, %d1;
    mul.f32 %e0, %e0, %w0; fma.rn.f32 %e0, %e2, %w1, %e0;
    mul.f32 %e1, %e1, %w0; fma.rn.f32 %e1, %e3, %w1, %e1;

    shfl.sync.bfly.b32 %f0, %d0, 16, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1, 16, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0, 16, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1, 16, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    shfl.sync.bfly.b32 %f0, %d0,  8, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1,  8, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0,  8, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1,  8, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    shfl.sync.bfly.b32 %f0, %d0,  4, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1,  4, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0,  4, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1,  4, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    @%p7 st.shared.v2.f32 [%rd13 +  0], {%d0, %d1};
    @%p7 st.shared.v2.f32 [%rd13 + 32], {%e0, %e1};
    bar.sync 0;

    @!%p8 bra L_IDXTC_NEXT;
    ld.shared.v2.f32 {%f0, %f1}, [%rd13 +  0];
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 + 32];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;
    add.f32 %e0, %e0, %f2; add.f32 %e1, %e1, %f3;
    add.u32 %r26, %r20, %r18;          // j_a0 = j0 + kh*16 + 2*t
    cvt.u64.u32 %rd16, %r26; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd4, %rd16;
    setp.lt.u32 %p1, %r26, %r13;       @%p1 st.global.f32 [%rd16 +  0], %d0;
    add.u32 %r27, %r26, 1;
    setp.lt.u32 %p2, %r27, %r13;       @%p2 st.global.f32 [%rd16 +  4], %d1;
    add.u32 %r28, %r26, 8;
    setp.lt.u32 %p3, %r28, %r13;       @%p3 st.global.f32 [%rd16 + 32], %e0;
    add.u32 %r29, %r26, 9;
    setp.lt.u32 %p4, %r29, %r13;       @%p4 st.global.f32 [%rd16 + 36], %e1;

L_IDXTC_NEXT:
    bar.sync 0;
    add.u32 %r20, %r20, 32;
    setp.lt.u32 %p0, %r20, %r13;
    @%p0 bra L_IDXTC_JLOOP;

L_IDXTC_EX:
    ret;
}

"#
    );
}

/// 23b. Wave F3 (Lean 4 Theorem 15.3): `dsv41_csa2_indexer_tc_f16_k16`: 2-stage `cp.async.cg` FP16 TC
/// CSA2 Sparse Indexer reading pre-converted FP16 `d_cik_f16` (`256 B/key`, `17,536 B` SMEM = 5 CTAs/SM,
/// pure FP16 TC, ZERO per-query-CTA F32->F16 key conversion!).
/// Requires: `ih == 32`, `idim == 128`. Grid = (`batch_m`, 1, 1), Block = (`128`, 1, 1).
fn emit_csa2_indexer_tc_f16_k16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_csa2_indexer_tc_f16_k16(
    .param .u64 p_iq,
    .param .u64 p_iw,
    .param .u64 p_ik_f16,
    .param .u64 p_scores,
    .param .u32 p_base_pos,
    .param .u32 p_ratio,
    .param .u32 p_n_comp_end,
    .param .u32 p_ih,
    .param .f32 p_w_scale,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .b8  s_k[17408];    // 2 stages x 32 keys x 272 B (0 bank conflicts!)
    .shared .align 16 .f32 s_sum[32];
    .reg .pred %p<10>;
    .reg .u32 %r<36>, %r_stg, %r_nxt, %r_st, %r_rd, %r_sum, %r_sz, %r_vis1, %r_nj;
    .reg .u64 %rd<18>;
    .reg .b32 %qa<32>, %mb<2>;
    .reg .f32 %d<4>, %e<4>, %f<8>, %w0, %w1, %ws;

    ld.param.u64 %rd0, [p_iq];
    ld.param.u64 %rd1, [p_iw];
    ld.param.u64 %rd2, [p_ik_f16];
    ld.param.u64 %rd3, [p_scores];
    ld.param.u32 %r0,  [p_base_pos];
    ld.param.u32 %r1,  [p_ratio];
    ld.param.u32 %r2,  [p_n_comp_end];
    ld.param.f32 %ws,  [p_w_scale];
    ld.param.u32 %r3,  [p_batch_m];

    mov.u32 %r4, %ctaid.x;
    sub.u32 %r4, %r3, %r4;
    sub.u32 %r4, %r4, 1;
    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r5, 5;
    and.b32 %r7, %r5, 31;
    shr.u32 %r8, %r6, 1;
    and.b32 %r9, %r6, 1;
    shr.u32 %r10, %r7, 2;
    and.b32 %r11, %r7, 3;
    shl.b32 %r12, %r11, 1;

    add.u32 %r13, %r0, %r4;
    add.u32 %r13, %r13, 1;
    div.u32 %r13, %r13, %r1;
    min.u32 %r13, %r13, %r2;

    mul.wide.u32 %rd4, %r4, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;

    add.u32 %r14, %r13, %r5;
L_IDX16_INF:
    setp.ge.u32 %p0, %r14, %r2;
    @%p0 bra L_IDX16_INF_DONE;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], 0fFF800000;
    add.u32 %r14, %r14, 128;
    bra L_IDX16_INF;
L_IDX16_INF_DONE:
    setp.eq.u32 %p0, %r13, 0;
    @%p0 bra L_IDX16_EX;
    sub.u32 %r_vis1, %r13, 1;

    shl.b32 %r15, %r8, 4; add.u32 %r15, %r15, %r10;
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r15;
    cvt.u64.u32 %rd5, %r16; shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd1, %rd6;
    ld.global.nc.f32 %w0, [%rd6 +  0]; mul.f32 %w0, %w0, %ws;
    ld.global.nc.f32 %w1, [%rd6 + 32]; mul.f32 %w1, %w1, %ws;

    shl.b64 %rd5, %rd5, 9;
    shl.b32 %r17, %r12, 2; cvt.u64.u32 %rd7, %r17;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd7;
    add.u64 %rd6, %rd5, 4096;
"#,
    );
    for k in 0..8u32 {
        let off = k * 64;
        let q0 = k * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd5 + {o0}]; cvt.rn.f16x2.f32 %qa{q0}, %f1, %f0;\n\
             \x20   ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd6 + {o0}]; cvt.rn.f16x2.f32 %qa{q1}, %f3, %f2;\n\
             \x20   ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd5 + {o1}]; cvt.rn.f16x2.f32 %qa{q2}, %f5, %f4;\n\
             \x20   ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd6 + {o1}]; cvt.rn.f16x2.f32 %qa{q3}, %f7, %f6;\n",
            o0 = off,
            o1 = off + 32,
        );
    }
    let emit_cp_tile = |out: &mut String, j_reg: &str, st_base: &str| {
        for s in 0..4u32 {
            let k_off = s * 8;
            let sm_off = s * 2176;
            let _ = write!(
                out,
                "    add.u32 %r22, {j_reg}, %r30; add.u32 %r22, %r22, {k_off};\n\
                 \x20   setp.lt.u32 %p1, %r22, %r13; selp.u32 %r_sz, 16, 0, %p1;\n\
                 \x20   min.u32 %r22, %r22, %r_vis1;\n\
                 \x20   cvt.u64.u32 %rd15, %r22; shl.b64 %rd15, %rd15, 8; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;\n\
                 \x20   cp.async.cg.shared.global [{st_base} + {sm_off}], [%rd15], 16, %r_sz;\n"
            );
        }
        out.push_str("    cp.async.commit_group;\n");
    };
    out.push_str(
        r#"    // Cooperative 4x16B cp.async.cg: k_loc0 = tid>>4 (0..7), col_v4 = tid&15 (16 B each = 256 B/key)
    shr.u32 %r30, %r5, 4;
    and.b32 %r31, %r5, 15;
    shl.b32 %r32, %r31, 4; cvt.u64.u32 %rd11, %r32;
    mul.lo.u32 %r33, %r30, 272; add.u32 %r33, %r33, %r32;
    mov.u32 %r_st, s_k; add.u32 %r_st, %r_st, %r33;

    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r10;
    mul.lo.u32 %r19, %r18, 272; shl.b32 %r34, %r11, 2; add.u32 %r19, %r19, %r34;
    mov.u32 %r_rd, s_k; add.u32 %r_rd, %r_rd, %r19;

    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r12;
    shl.b32 %r19, %r18, 2; mov.u32 %r_sum, s_sum; add.u32 %r_sum, %r_sum, %r19;

    setp.eq.u32 %p5, %r8, 0;
    setp.lt.u32 %p6, %r7, 4;
    and.pred %p7, %p5, %p6;
    setp.eq.u32 %p8, %r8, 1;
    and.pred %p8, %p8, %p6;

    mov.u32 %r20, 0;
    mov.u32 %r_stg, 0; mov.u32 %r_nxt, 8704;
"#,
    );
    emit_cp_tile(out, "%r20", "%r_st");
    out.push_str(
        r#"L_IDX16_JLOOP:
    add.u32 %r_nj, %r20, 32;
    setp.lt.u32 %p9, %r_nj, %r13;
    @!%p9 bra L_IDX16_W0;
    add.u32 %r35, %r_st, %r_nxt;
"#,
    );
    emit_cp_tile(out, "%r_nj", "%r35");
    out.push_str(
        r#"    cp.async.wait_group 1;
    bra L_IDX16_SYNC;
L_IDX16_W0:
    cp.async.wait_group 0;
L_IDX16_SYNC:
    bar.sync 0;

    add.u32 %r35, %r_rd, %r_stg;
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;
"#,
    );
    for k in 0..8u32 {
        let bo0 = k * 32;
        let bo1 = bo0 + 16;
        let be0 = 2176 + bo0;
        let be1 = be0 + 16;
        let q0 = k * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.shared.b32 %mb0, [%r35 + {bo0}]; ld.shared.b32 %mb1, [%r35 + {bo1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   ld.shared.b32 %mb0, [%r35 + {be0}]; ld.shared.b32 %mb1, [%r35 + {be1}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%e0, %e1, %e2, %e3}};\n"
        );
    }
    out.push_str(
        r#"    max.f32 %d0, %d0, 0.0; max.f32 %d1, %d1, 0.0; max.f32 %d2, %d2, 0.0; max.f32 %d3, %d3, 0.0;
    max.f32 %e0, %e0, 0.0; max.f32 %e1, %e1, 0.0; max.f32 %e2, %e2, 0.0; max.f32 %e3, %e3, 0.0;
    mul.f32 %d0, %d0, %w0; fma.rn.f32 %d0, %d2, %w1, %d0;
    mul.f32 %d1, %d1, %w0; fma.rn.f32 %d1, %d3, %w1, %d1;
    mul.f32 %e0, %e0, %w0; fma.rn.f32 %e0, %e2, %w1, %e0;
    mul.f32 %e1, %e1, %w0; fma.rn.f32 %e1, %e3, %w1, %e1;

    shfl.sync.bfly.b32 %f0, %d0, 16, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1, 16, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0, 16, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1, 16, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    shfl.sync.bfly.b32 %f0, %d0,  8, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1,  8, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0,  8, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1,  8, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    shfl.sync.bfly.b32 %f0, %d0,  4, 0x1f, 0xffffffff; add.f32 %d0, %d0, %f0;
    shfl.sync.bfly.b32 %f1, %d1,  4, 0x1f, 0xffffffff; add.f32 %d1, %d1, %f1;
    shfl.sync.bfly.b32 %f2, %e0,  4, 0x1f, 0xffffffff; add.f32 %e0, %e0, %f2;
    shfl.sync.bfly.b32 %f3, %e1,  4, 0x1f, 0xffffffff; add.f32 %e1, %e1, %f3;

    @%p7 st.shared.v2.f32 [%r_sum +  0], {%d0, %d1};
    @%p7 st.shared.v2.f32 [%r_sum + 32], {%e0, %e1};
    bar.sync 0;

    @!%p8 bra L_IDX16_NEXT;
    ld.shared.v2.f32 {%f0, %f1}, [%r_sum +  0];
    ld.shared.v2.f32 {%f2, %f3}, [%r_sum + 32];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;
    add.f32 %e0, %e0, %f2; add.f32 %e1, %e1, %f3;
    add.u32 %r26, %r20, %r18;
    cvt.u64.u32 %rd16, %r26; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd4, %rd16;
    setp.lt.u32 %p1, %r26, %r13;       @%p1 st.global.f32 [%rd16 +  0], %d0;
    add.u32 %r27, %r26, 1;
    setp.lt.u32 %p2, %r27, %r13;       @%p2 st.global.f32 [%rd16 +  4], %d1;
    add.u32 %r28, %r26, 8;
    setp.lt.u32 %p3, %r28, %r13;       @%p3 st.global.f32 [%rd16 + 32], %e0;
    add.u32 %r29, %r26, 9;
    setp.lt.u32 %p4, %r29, %r13;       @%p4 st.global.f32 [%rd16 + 36], %e1;

L_IDX16_NEXT:
    bar.sync 0;
    xor.b32 %r_stg, %r_stg, 8704;
    xor.b32 %r_nxt, %r_nxt, 8704;
    mov.u32 %r20, %r_nj;
    @%p9 bra L_IDX16_JLOOP;

L_IDX16_EX:
    ret;
}

"#,
    );
}

/// Wave D2a (Lean 4 Theorem 13.1): In-place FP16 adjacent-pair RoPE on tail `rd` dims.
/// Grid = (`M * H`, 1, 1), Block = (`rd / 2`, 1, 1).
fn emit_rope_tail_f16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_rope_tail_f16(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_base_pos,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_rope_dim,
    .param .u32 p_inverse,
    .param .u64 p_ubo
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<2>;
    .reg .f16 %h<2>;
    .reg .b32 %pk;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u32 %r0,  [p_base_pos];
    ld.param.u32 %r1,  [p_num_heads];
    ld.param.u32 %r2,  [p_head_dim];
    ld.param.u32 %r3,  [p_rope_dim];
    ld.param.u32 %r4,  [p_inverse];
    ld.param.u64 %rd8, [p_ubo];
    setp.ne.u64 %p2, %rd8, 0;
    @%p2 ld.global.nc.u32 %r0, [%rd8];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r3, 1;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_RT16_EX;

    div.u32 %r8, %r5, %r1;
    add.u32 %r9, %r0, %r8;
    mad.lo.u32 %r10, %r9, %r7, %r6;
    cvt.u64.u32 %rd3, %r10; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd5];
    setp.ne.u32 %p1, %r4, 0;
    @%p1 neg.f32 %f1, %f1;

    sub.u32 %r10, %r2, %r3;
    shl.b32 %r11, %r6, 1;
    add.u32 %r10, %r10, %r11;
    mad.lo.u32 %r11, %r5, %r2, %r10;
    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd0, %rd6;

    ld.global.b32 %pk, [%rd7];
    mov.b32 {%rs0, %rs1}, %pk;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f2, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f3, %h1;
    mul.f32 %f4, %f2, %f0; mul.f32 %f5, %f3, %f1; sub.f32 %f4, %f4, %f5;
    mul.f32 %f6, %f2, %f1; fma.rn.f32 %f6, %f3, %f0, %f6;
    cvt.rn.f16x2.f32 %pk, %f6, %f4;
    st.global.b32 [%rd7], %pk;

L_RT16_EX:
    ret;
}

"#,
    );
}

fn emit_mqa_f16_issue_tile(out: &mut String, tag: &str, t_reg: &str, stg_reg: &str, vm_reg: &str) {
    let _ = write!(
        out,
        "    mov.u32 %r36, %tid.x;\n\
         \x20   shr.u32 %r37, %r36, 6;          // k0 = tid / 64\n\
         \x20   and.b32 %r38, %r36, 63; shl.b32 %r38, %r38, 4;\n\
         \x20   cvt.u64.u32 %rd11, %r38;        // c16 * 16\n\
         \x20   mul.lo.u32 %r39, %r37, 1040; add.u32 %r39, %r39, %r38;\n\
         \x20   mov.u32 %r_st, s_k; add.u32 %r_st, %r_st, %r39; add.u32 %r_st, %r_st, {stg_reg};\n\
         \x20   setp.lt.u32 %p1, {t_reg}, %r_twin;\n\
         \x20   @!%p1 bra L_M16_{tag}_C;\n\
         \x20   ld.param.u64 %rd12, [p_ring_f16];\n\
         \x20   ld.param.u32 %r38, [p_ring_size]; sub.u32 %r38, %r38, 1;\n\
         \x20   shl.b32 %r30, {t_reg}, 4; add.u32 %r30, %r0, %r30;\n\
         \x20   sub.u32 %r31, %r1, %r30; min.u32 %r31, %r31, 16;\n\
         \x20   mov.u32 %r32, 1; shl.b32 %r32, %r32, %r31; sub.u32 {vm_reg}, %r32, 1;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 4;
        let sm_off = j * 4160;
        let _ = write!(
            out,
            "    add.u32 %r33, %r37, {k_add}; setp.lt.u32 %p2, %r33, %r31; selp.u32 %r34, 16, 0, %p2;\n\
             \x20   add.u32 %r35, %r30, %r33; and.b32 %r35, %r35, %r38;\n\
             \x20   cvt.u64.u32 %rd10, %r35; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
             \x20   cp.async.cg.shared.global [%r_st + {sm_off}], [%rd10], 16, %r34;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         \x20   bra L_M16_{tag}_D;\n\
         L_M16_{tag}_C:\n\
         \x20   ld.param.u64 %rd12, [p_comp_f16];\n\
         \x20   ld.param.u64 %rd13, [p_c_idx_base];\n\
         \x20   ld.param.u32 %r38,  [p_idx_stride_elems];\n\
         \x20   mov.u32 %r39, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd10, %r39, %r38; shl.b64 %rd10, %rd10, 2; add.u64 %rd13, %rd13, %rd10;\n\
         \x20   and.b32 %r38, %r36, 31;         // lane\n\
         \x20   sub.u32 %r30, {t_reg}, %r_twin; shl.b32 %r30, %r30, 4;\n\
         \x20   add.u32 %r31, %r30, %r38;\n\
         \x20   setp.lt.u32 %p2, %r38, 16; setp.lt.u32 %p3, %r31, %r3; and.pred %p2, %p2, %p3;\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   cvt.u64.u32 %rd10, %r31; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd13, %rd10;\n\
         \x20   @%p2 ld.global.nc.s32 %si0, [%rd10];\n\
         \x20   setp.ge.s32 %p2, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 {vm_reg}, %p2, 0xffffffff;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 4;
        let sm_off = j * 4160;
        let _ = write!(
            out,
            "    add.u32 %r33, %r37, {k_add};\n\
             \x20   shfl.sync.idx.b32 %si1, %si0, %r33, 0x1f, 0xffffffff;\n\
             \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r34, 16, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
             \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
             \x20   cp.async.cg.shared.global [%r_st + {sm_off}], [%rd10], 16, %r34;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         L_M16_{tag}_D:\n"
    );
}

/// Wave D2a (Lean 4 Theorem 13.1): `dsv41_mqa_prefill_f16_32h_2stage`!
/// - `256` thr (`2` warpgroups x `4` warps = `32` heads/CTA -> `2` CTAs/tok 1x Spark, `1` CTA/tok 2x Spark!)
/// - `41,472 B` static SMEM (`s_k[2][16][520 f16]` + `s_red[2][4][32][8 f32]`) -> `2` CTAs/SM = `16` warps/SM!
/// - 1-barrier 2-stage `cp.async.cg` double-buffering, `ldmatrix.m8n8.x4` (QK^T), static `bar.sync 1/2, 128`,
///   warp-uniform `vote.sync.all.pred` skip-rescale, `ldmatrix.m8n8.x4.trans` (PV), inline FP32 Inv-RoPE -> FP16 out!
/// Grid = (`num_heads / 32`, `batch_m`, 1), Block = (`256`, 1, 1).
fn emit_mqa_prefill_f16_32h_2stage(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mqa_prefill_f16_32h_2stage(
    .param .u64 p_q_f16,
    .param .u64 p_ring_f16,
    .param .u64 p_comp_f16,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out_f16,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off
)
{
    .shared .align 16 .b8  s_k[33280];
    .shared .align 16 .f32 s_red[2048];
    .reg .pred %p<12>;
    .reg .s32 %si<2>;
    .reg .u32 %r<44>;
    .reg .u32 %r_st, %r_qk_base, %r_pv_base, %r_qk, %r_pv, %r_red_w, %r_red_r;
    .reg .u32 %r_twin, %r_ttot, %r_tcur, %r_tnxt, %r_stg_c, %r_stg_n, %r_vm_c, %r_vm_n;
    .reg .u64 %rd<16>;
    .reg .b32 %qa<32>, %mb<4>, %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>, %e<4>, %f<8>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;

    ld.param.u64 %rd0,  [p_q_f16];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd12, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd12, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd12];

    mov.u32 %r23, %tid.x;
    shr.u32 %r41, %r23, 7;          // wg 0..1
    and.b32 %r42, %r23, 127;
    shr.u32 %r24, %r42, 5;          // w 0..3
    and.b32 %r6,  %r23, 31;         // lane 0..31
    shr.u32 %r25, %r6, 2;           // g 0..7
    and.b32 %r26, %r6, 3;           // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;
    shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_M16_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_M16_NCOMP;
L_M16_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_M16_NCOMP:
    setp.ne.u64 %p6, %rd12, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_M16_NCOMP_IMM;
    shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.u32 %r3, [%rd10];
    bra L_M16_NCOMP_DONE;
L_M16_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd10, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;
    shr.u64 %rd10, %rd10, %r16; cvt.u32.u64 %r3, %rd10; and.b32 %r3, %r3, 0xFFFF;
L_M16_NCOMP_DONE:

    // Preload FP16 Q[h0, w*128..+127] & Q[h0+8, ...] directly into %qa0..%qa31 (0 conversions!)
    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;
    shl.b32 %r19, %r24, 8;
    shl.b32 %r20, %r26, 2;
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd9, %rd7, 8192;
"#,
    );
    for ki in 0..8u32 {
        let o0 = ki * 32;
        let o1 = o0 + 16;
        let q0 = ki * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.b32 %qa{q0}, [%rd7 + {o0}]; ld.global.nc.b32 %qa{q1}, [%rd9 + {o0}];\n\
             \x20   ld.global.nc.b32 %qa{q2}, [%rd7 + {o1}]; ld.global.nc.b32 %qa{q3}, [%rd9 + {o1}];\n"
        );
    }
    out.push_str(
        r#"    cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.f32 %mc0, [%rd10 +  0];
    ld.global.nc.f32 %mc1, [%rd10 + 32];
    mov.f32 %lc0, 1.0; mov.f32 %lc1, 1.0;
"#,
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        r#"    // Precompute SMEM bases (Lean 4 Theorem 13.1 bijections!)
    mov.u32 %r32, s_k;
    shr.u32 %r30, %r6, 4; shl.b32 %r30, %r30, 3;
    and.b32 %r31, %r6, 7; add.u32 %r30, %r30, %r31;
    mul.lo.u32 %r30, %r30, 1040;
    shr.u32 %r31, %r6, 3; and.b32 %r31, %r31, 1; shl.b32 %r31, %r31, 4;
    shl.b32 %r33, %r24, 8;
    add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, %r33;
    add.u32 %r_qk_base, %r32, %r30;

    and.b32 %r30, %r6, 15; mul.lo.u32 %r30, %r30, 1040;
    shr.u32 %r31, %r6, 4;  shl.b32 %r31, %r31, 4;
    add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, %r33;
    add.u32 %r_pv_base, %r32, %r30;

    mov.u32 %r32, s_red;
    shl.b32 %r30, %r41, 12; add.u32 %r32, %r32, %r30;
    shl.b32 %r31, %r6, 5;   add.u32 %r_red_r, %r32, %r31;
    shl.b32 %r30, %r24, 10; add.u32 %r_red_w, %r_red_r, %r30;

    setp.gt.u32 %p0, %r1, %r0;
    sub.u32 %r30, %r1, %r0; selp.u32 %r30, %r30, 0, %p0;
    add.u32 %r_twin, %r30, 15; shr.u32 %r_twin, %r_twin, 4;
    add.u32 %r31, %r3, 15;     shr.u32 %r31, %r31, 4;
    add.u32 %r_ttot, %r_twin, %r31;
    setp.eq.u32 %p0, %r_ttot, 0;
    @%p0 bra L_M16_STORE;

    mov.u32 %r_tcur, 0;
    mov.u32 %r_stg_c, 0;
"#,
    );
    emit_mqa_f16_issue_tile(out, "P0", "%r_tcur", "%r_stg_c", "%r_vm_c");
    out.push_str(
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_tnxt, 1;\n\
         \x20   mov.u32 %r_vm_n, 0;\n\
         \x20   setp.lt.u32 %p0, %r_tnxt, %r_ttot;\n\
         \x20   @!%p0 bra L_M16_LOOP;\n\
         \x20   mov.u32 %r_stg_n, 16640;\n",
    );
    emit_mqa_f16_issue_tile(out, "P1", "%r_tnxt", "%r_stg_n", "%r_vm_n");
    out.push_str(
        "L_M16_LOOP:\n\
         \x20   setp.eq.u32 %p0, %r_vm_c, 0;\n\
         \x20   @%p0 bra L_M16_NEXT;\n\
         \x20   mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;\n\
         \x20   mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;\n\
         \x20   add.u32 %r_qk, %r_qk_base, %r_stg_c;\n",
    );
    for ki in 0..8u32 {
        let off = ki * 32;
        let q0 = ki * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_qk + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb2, %mb3}}, {{%e0, %e1, %e2, %e3}};\n"
        );
    }
    out.push_str(
        r#"    st.shared.v4.f32 [%r_red_w +  0], {%d0, %d1, %d2, %d3};
    st.shared.v4.f32 [%r_red_w + 16], {%e0, %e1, %e2, %e3};
    mov.u32 %r36, %tid.x; setp.lt.u32 %p11, %r36, 128;
    @%p11 bra L_M16_B1;
    bar.sync 2, 128;
    bra L_M16_BD;
L_M16_B1:
    bar.sync 1, 128;
L_M16_BD:

    ld.shared.v4.f32 {%d0, %d1, %d2, %d3}, [%r_red_r +    0];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 1024];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 2048];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 3072];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;

    ld.shared.v4.f32 {%e0, %e1, %e2, %e3}, [%r_red_r +   16];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 1040];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 2064];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 3088];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;

    mul.f32 %d0, %d0, 0f3D3504F3; mul.f32 %d1, %d1, 0f3D3504F3; mul.f32 %d2, %d2, 0f3D3504F3; mul.f32 %d3, %d3, 0f3D3504F3;
    mul.f32 %e0, %e0, 0f3D3504F3; mul.f32 %e1, %e1, 0f3D3504F3; mul.f32 %e2, %e2, 0f3D3504F3; mul.f32 %e3, %e3, 0f3D3504F3;

    and.b32 %r37, %r36, 3; shl.b32 %r37, %r37, 1;
    shr.u32 %r36, %r_vm_c, %r37;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;
    shr.u32 %r36, %r36, 8;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;
    @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;
    @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;
    @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;
    @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;

    max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    max.f32 %mn0, %mc0, %mn0;

    max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    max.f32 %mn1, %mc1, %mn1;

    sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;
    sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;

    sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;
    sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;
    sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;
    sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;
    sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;
    sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;
    sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;
    sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;

    add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc0, %lc0, %al0, %f0; mov.f32 %mc0, %mn0;

    add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc1, %lc1, %al1, %f0; mov.f32 %mc1, %mn1;

    cvt.rn.f16x2.f32 %pa0, %d1, %d0; cvt.rn.f16x2.f32 %pa1, %d3, %d2;
    cvt.rn.f16x2.f32 %pa2, %e1, %e0; cvt.rn.f16x2.f32 %pa3, %e3, %e2;

    setp.eq.f32 %p8, %al0, 1.0; setp.eq.f32 %p9, %al1, 1.0; and.pred %p8, %p8, %p9;
    vote.sync.all.pred %p10, %p8, 0xffffffff;
    @%p10 bra L_M16_PV;
"#,
    );
    for j in 0..16u32 {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a}, %o{a}, %al0; mul.f32 %o{b}, %o{b}, %al0; mul.f32 %o{c}, %o{c}, %al1; mul.f32 %o{d}, %o{d}, %al1;",
            a = o0, b = o0 + 1, c = o0 + 2, d = o0 + 3,
        );
    }
    out.push_str(
        "L_M16_PV:\n\
         \x20   add.u32 %r_pv, %r_pv_base, %r_stg_c;\n",
    );
    for j in 0..8u32 {
        let off = j * 32;
        let a = j * 8;
        let b = a + 4;
        let _ = write!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_pv + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{a0}, %o{a1}, %o{a2}, %o{a3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%o{a0}, %o{a1}, %o{a2}, %o{a3}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{b0}, %o{b1}, %o{b2}, %o{b3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb2, %mb3}}, {{%o{b0}, %o{b1}, %o{b2}, %o{b3}}};\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3,
        );
    }
    out.push_str(
        "L_M16_NEXT:\n\
         \x20   add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   setp.ge.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_M16_STORE;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   xor.b32 %r_stg_c, %r_stg_c, 16640;\n\
         \x20   mov.u32 %r_vm_c, %r_vm_n;\n\
         \x20   add.u32 %r_tnxt, %r_tcur, 1;\n\
         \x20   setp.lt.u32 %p0, %r_tnxt, %r_ttot;\n\
         \x20   @!%p0 bra L_M16_LOOP;\n\
         \x20   xor.b32 %r_stg_n, %r_stg_c, 16640;\n",
    );
    emit_mqa_f16_issue_tile(out, "LP", "%r_tnxt", "%r_stg_n", "%r_vm_n");
    out.push_str(
        "    bra L_M16_LOOP;\n\
         \n\
         L_M16_STORE:\n\
         \x20   ld.param.u64 %rd5, [p_out_f16];\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5; shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;\n\
         \x20   shl.b32 %r19, %r24, 8; shl.b32 %r20, %r26, 2; add.u32 %r19, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;\n\
         \x20   add.u64 %rd8, %rd5, %rd6;\n\
         \x20   add.u64 %rd9, %rd8, 8192;\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n",
    );
    for j in 0..8u32 {
        let a = j * 4;
        let off = j * 16;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a0}, %o{a0}, %al0; mul.f32 %o{a1}, %o{a1}, %al0; cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.global.b32 [%rd8 + {off}], %mb0;\n\
             \x20   mul.f32 %o{a2}, %o{a2}, %al1; mul.f32 %o{a3}, %o{a3}, %al1; cvt.rn.f16x2.f32 %mb1, %o{a3}, %o{a2}; st.global.b32 [%rd9 + {off}], %mb1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    for j in 8..16u32 {
        let a = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a0}, %o{a0}, %al0; mul.f32 %o{a1}, %o{a1}, %al0; mul.f32 %o{a2}, %o{a2}, %al1; mul.f32 %o{a3}, %o{a3}, %al1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ld.param.u64 %rd11, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd12, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd11, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_M16_ST_TAIL;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd10, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd10, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd10];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd11, %rd11, %rd10; add.u64 %rd12, %rd12, %rd10;\n",
    );
    for j in 0..8u32 {
        let a = 32 + j * 4;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd11 + {off}]; ld.global.nc.f32 %f1, [%rd12 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4, %o{a0}, %f0; fma.rn.f32 %f4, %o{a1}, %f1, %f4; mul.f32 %f5, %o{a1}, %f0; fma.rn.f32 %f5, %o{a0}, %f2, %f5; mov.f32 %o{a0}, %f4; mov.f32 %o{a1}, %f5;\n\
             \x20   mul.f32 %f4, %o{a2}, %f0; fma.rn.f32 %f4, %o{a3}, %f1, %f4; mul.f32 %f5, %o{a3}, %f0; fma.rn.f32 %f5, %o{a2}, %f2, %f5; mov.f32 %o{a2}, %f4; mov.f32 %o{a3}, %f5;\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str("L_M16_ST_TAIL:\n");
    for j in 8..16u32 {
        let a = j * 4;
        let off = j * 16;
        let _ = writeln!(
            out,
            "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.global.b32 [%rd8 + {off}], %mb0;\n\
             \x20   cvt.rn.f16x2.f32 %mb1, %o{a3}, %o{a2}; st.global.b32 [%rd9 + {off}], %mb1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_wg4_bar(out: &mut String, tag: &str) {
    let _ = write!(
        out,
        "    mov.u32 %r36, %tid.x; shr.u32 %r36, %r36, 7;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p11, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p10, %r37, 0;\n\
         \x20   @%p10 bra {tag}_H;\n\
         \x20   @%p11 bra {tag}_1;\n\
         \x20   bar.sync 1, 128; bra {tag}_D;\n\
         {tag}_1:\n\
         \x20   bar.sync 2, 128; bra {tag}_D;\n\
         {tag}_H:\n\
         \x20   @%p11 bra {tag}_3;\n\
         \x20   bar.sync 3, 128; bra {tag}_D;\n\
         {tag}_3:\n\
         \x20   bar.sync 4, 128;\n\
         {tag}_D:\n"
    );
}

fn emit_mqa_f16_64h_issue_tile(out: &mut String, tag: &str, t_reg: &str, stg_reg: &str, vm_reg: &str) {
    let _ = write!(
        out,
        "    mov.u32 %r36, %tid.x;\n\
         \x20   shr.u32 %r37, %r36, 6;          // k0 = tid / 64 (0..7)\n\
         \x20   and.b32 %r38, %r36, 63;         // c16 = tid & 63 (0..63)\n\
         \x20   shl.b32 %r39, %r38, 4; cvt.u64.u32 %rd11, %r39; // c16 * 16 (global byte off)\n\
         \x20   xor.b32 %r38, %r38, %r37;       // 3-bit XOR swizzle: sw_c16 = c16 ^ (k0 & 7)\n\
         \x20   shl.b32 %r38, %r38, 4;\n\
         \x20   shl.b32 %r39, %r37, 10; or.b32 %r39, %r39, %r38;\n\
         \x20   mov.u32 %r_st, s_k; add.u32 %r_st, %r_st, %r39; add.u32 %r_st, %r_st, {stg_reg};\n\
         \x20   setp.lt.u32 %p1, {t_reg}, %r_twin;\n\
         \x20   @!%p1 bra L_M64_{tag}_C;\n\
         \x20   ld.param.u64 %rd12, [p_ring_f16];\n\
         \x20   ld.param.u32 %r38, [p_ring_size]; sub.u32 %r38, %r38, 1;\n\
         \x20   shl.b32 %r30, {t_reg}, 4; add.u32 %r30, %r0, %r30;\n\
         \x20   sub.u32 %r31, %r1, %r30; min.u32 %r31, %r31, 16;\n\
         \x20   mov.u32 %r32, 1; shl.b32 %r32, %r32, %r31; sub.u32 {vm_reg}, %r32, 1;\n\
         \x20   // cp.async #0: row k0 (0..7) -> [%r_st + 0]\n\
         \x20   setp.lt.u32 %p2, %r37, %r31; selp.u32 %r34, 16, 0, %p2;\n\
         \x20   add.u32 %r35, %r30, %r37; and.b32 %r35, %r35, %r38;\n\
         \x20   cvt.u64.u32 %rd10, %r35; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
         \x20   cp.async.cg.shared.global [%r_st + 0], [%rd10], 16, %r34;\n\
         \x20   // cp.async #1: row k0+8 (8..15) -> [%r_st + 8192] since ((k0+8)&7) == k0!\n\
         \x20   add.u32 %r33, %r37, 8; setp.lt.u32 %p2, %r33, %r31; selp.u32 %r34, 16, 0, %p2;\n\
         \x20   add.u32 %r35, %r30, %r33; and.b32 %r35, %r35, %r38;\n\
         \x20   cvt.u64.u32 %rd10, %r35; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
         \x20   cp.async.cg.shared.global [%r_st + 8192], [%rd10], 16, %r34;\n\
         \x20   cp.async.commit_group;\n\
         \x20   bra L_M64_{tag}_D;\n\
         L_M64_{tag}_C:\n\
         \x20   ld.param.u64 %rd12, [p_comp_f16];\n\
         \x20   ld.param.u64 %rd13, [p_c_idx_base];\n\
         \x20   ld.param.u32 %r38,  [p_idx_stride_elems];\n\
         \x20   mov.u32 %r39, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd10, %r39, %r38; shl.b64 %rd10, %rd10, 2; add.u64 %rd13, %rd13, %rd10;\n\
         \x20   and.b32 %r38, %r36, 31;         // lane\n\
         \x20   sub.u32 %r30, {t_reg}, %r_twin; shl.b32 %r30, %r30, 4;\n\
         \x20   add.u32 %r31, %r30, %r38;\n\
         \x20   setp.lt.u32 %p2, %r38, 16; setp.lt.u32 %p3, %r31, %r3; and.pred %p2, %p2, %p3;\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   cvt.u64.u32 %rd10, %r31; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd13, %rd10;\n\
         \x20   @%p2 ld.global.nc.s32 %si0, [%rd10];\n\
         \x20   setp.ge.s32 %p2, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 {vm_reg}, %p2, 0xffffffff;\n\
         \x20   // cp.async #0: row k0\n\
         \x20   shfl.sync.idx.b32 %si1, %si0, %r37, 0x1f, 0xffffffff;\n\
         \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r34, 16, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
         \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
         \x20   cp.async.cg.shared.global [%r_st + 0], [%rd10], 16, %r34;\n\
         \x20   // cp.async #1: row k0+8\n\
         \x20   add.u32 %r33, %r37, 8;\n\
         \x20   shfl.sync.idx.b32 %si1, %si0, %r33, 0x1f, 0xffffffff;\n\
         \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r34, 16, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
         \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 10; add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd12, %rd10;\n\
         \x20   cp.async.cg.shared.global [%r_st + 8192], [%rd10], 16, %r34;\n\
         \x20   cp.async.commit_group;\n\
         L_M64_{tag}_D:\n"
    );
}

/// Wave H2c/H2d (Lean 4 Spark Theorem 17.4): `dsv41_mqa_prefill_f16_64h_2stage`!
/// - `512` threads (`4` warpgroups x `4` warps = `16` warps/SM, `64` heads sharing `1` `s_k` -> `2x` less KV traffic!).
/// - `49,152 B` exact static SMEM: `s_k[2][16][1024 B]` (3-bit XOR swizzled, 0 bank conflicts!) + `s_red[4][4][32][8 f32]`.
/// - `<= 128` regs (`512 * 128 = 65,536` exact), `2` `cp.async.cg`/thr, `bar.sync 1..4, 128`.
/// - Optional fused `wo_a` `suh + Had128 + [E4M3 or pure-FP16] + [G, cm, 4096]` transpose epilogue using dead `s_k`:
///   - `p_woa_suh == 0`: plain FP16 `[m, nh, 512]` store to `p_out`.
///   - `p_woa_suh != 0 && p_woa_sc != 0`: fused `wo_a` E4M3 `[G, cm, 4096]` + row scale `* (1/64)` (BEST!).
///   - `p_woa_suh != 0 && p_woa_sc == 0`: fused `wo_a` pure-FP16 `[G, cm, 4096]` (OFF, ZERO FP8!).
/// Grid = (`num_heads / 64`, `batch_m`, 1), Block = (`512`, 1, 1).
fn emit_mqa_prefill_f16_64h_2stage(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mqa_prefill_f16_64h_2stage(
    .param .u64 p_q_f16,
    .param .u64 p_ring_f16,
    .param .u64 p_comp_f16,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off,
    .param .u64 p_woa_suh,
    .param .u64 p_woa_sc,
    .param .u32 p_woa_cm,
    .param .u32 p_woa_tok_off
)
.maxntid 512, 1, 1
{
    .shared .align 16 .b8  s_k[32768];
    .shared .align 16 .f32 s_red[4096];
    .reg .pred %p<12>, %p_neg;
    .reg .s32 %si<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .b16 %eb<2>;
    .reg .u32 %r<44>;
    .reg .u32 %r_lane, %r_tmp, %r_st, %r_qk_base, %r_qk, %r_pv, %r_red_r;
    .reg .u32 %r_twin, %r_ttot, %r_tcur, %r_stg_c, %r_vm_c, %r_vm_n;
    .reg .u64 %rd<16>;
    .reg .b32 %qa<32>, %mb<4>, %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>, %e<4>, %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;

    ld.param.u64 %rd0,  [p_q_f16];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd12, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd12, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd12];

    mov.u32 %r23, %tid.x;
    shr.u32 %r41, %r23, 7;          // wg 0..3
    and.b32 %r42, %r23, 127;
    shr.u32 %r24, %r42, 5;          // w 0..3
    and.b32 %r6,  %r23, 31;         // lane 0..31
    shr.u32 %r25, %r6, 2;           // g 0..7
    and.b32 %r26, %r6, 3;           // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;
    shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_M64_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_M64_NCOMP;
L_M64_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_M64_NCOMP:
    setp.ne.u64 %p6, %rd12, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_M64_NCOMP_IMM;
    shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.u32 %r3, [%rd10];
    bra L_M64_NCOMP_DONE;
L_M64_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd10, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;
    shr.u64 %rd10, %rd10, %r16; cvt.u32.u64 %r3, %rd10; and.b32 %r3, %r3, 0xFFFF;
L_M64_NCOMP_DONE:

    // Preload FP16 Q[h0, w*128..+127] & Q[h0+8, ...] directly into %qa0..%qa31
    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;
    shl.b32 %r19, %r24, 8;
    shl.b32 %r20, %r26, 2;
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd9, %rd7, 8192;
"#,
    );
    for ki in 0..8u32 {
        let o0 = ki * 32;
        let o1 = o0 + 16;
        let q0 = ki * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.b32 %qa{q0}, [%rd7 + {o0}]; ld.global.nc.b32 %qa{q1}, [%rd9 + {o0}];\n\
             \x20   ld.global.nc.b32 %qa{q2}, [%rd7 + {o1}]; ld.global.nc.b32 %qa{q3}, [%rd9 + {o1}];\n"
        );
    }
    out.push_str(
        r#"    cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.f32 %mc0, [%rd10 +  0];
    ld.global.nc.f32 %mc1, [%rd10 + 32];
    mov.f32 %lc0, 1.0; mov.f32 %lc1, 1.0;
"#,
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        r#"    // Precompute SMEM QK base (`s_k + (kr << 10) + (w << 8)`) and `s_red` base
    mov.u32 %r32, s_k;
    shr.u32 %r30, %r6, 4; shl.b32 %r30, %r30, 3;
    and.b32 %r31, %r6, 7; add.u32 %r30, %r30, %r31;
    shl.b32 %r30, %r30, 10;
    shl.b32 %r33, %r24, 8;
    add.u32 %r30, %r30, %r33;
    add.u32 %r_qk_base, %r32, %r30;

    mov.u32 %r32, s_red;
    shl.b32 %r30, %r41, 12; add.u32 %r32, %r32, %r30;
    shl.b32 %r31, %r6, 5;   add.u32 %r_red_r, %r32, %r31;

    setp.gt.u32 %p0, %r1, %r0;
    sub.u32 %r30, %r1, %r0; selp.u32 %r30, %r30, 0, %p0;
    add.u32 %r_twin, %r30, 15; shr.u32 %r_twin, %r_twin, 4;
    add.u32 %r31, %r3, 15;     shr.u32 %r31, %r31, 4;
    add.u32 %r_ttot, %r_twin, %r31;
    setp.eq.u32 %p0, %r_ttot, 0;
    @%p0 bra L_M64_STORE;

    mov.u32 %r_tcur, 0;
    mov.u32 %r_stg_c, 0;
"#,
    );
    emit_mqa_f16_64h_issue_tile(out, "P0", "%r_tcur", "%r_stg_c", "%r_vm_c");
    out.push_str(
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r40, 1;\n\
         \x20   mov.u32 %r_vm_n, 0;\n\
         \x20   setp.lt.u32 %p0, %r40, %r_ttot;\n\
         \x20   @!%p0 bra L_M64_LOOP;\n\
         \x20   mov.u32 %r43, 16384;\n",
    );
    emit_mqa_f16_64h_issue_tile(out, "P1", "%r40", "%r43", "%r_vm_n");
    out.push_str(
        "L_M64_LOOP:\n\
         \x20   setp.eq.u32 %p0, %r_vm_c, 0;\n\
         \x20   @%p0 bra L_M64_NEXT;\n\
         \x20   mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;\n\
         \x20   mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;\n\
         \x20   add.u32 %r39, %r_qk_base, %r_stg_c;\n\
         \x20   mov.u32 %r36, %tid.x;\n\
         \x20   shr.u32 %r37, %r36, 3; and.b32 %r37, %r37, 1;\n\
         \x20   and.b32 %r38, %r36, 7; xor.b32 %r37, %r37, %r38; shl.b32 %r37, %r37, 4; // sw_qk\n",
    );
    for k4 in 0..4u32 {
        let xmask = k4 << 5;
        let q0 = k4 * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let r0 = (k4 + 4) * 4;
        let r1 = r0 + 1;
        let r2 = r0 + 2;
        let r3 = r0 + 3;
        let _ = write!(
            out,
            "    xor.b32 %r38, %r37, {xmask}; add.u32 %r_qk, %r39, %r38;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_qk + 0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{q0}, %qa{q1}, %qa{q2}, %qa{q3}}}, {{%mb2, %mb3}}, {{%e0, %e1, %e2, %e3}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_qk + 128];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%d0, %d1, %d2, %d3}}, {{%qa{r0}, %qa{r1}, %qa{r2}, %qa{r3}}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%e0, %e1, %e2, %e3}}, {{%qa{r0}, %qa{r1}, %qa{r2}, %qa{r3}}}, {{%mb2, %mb3}}, {{%e0, %e1, %e2, %e3}};\n"
        );
    }
    out.push_str(
        "    mov.u32 %r36, %tid.x; shr.u32 %r37, %r36, 5; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 10;\n\
         \x20   add.u32 %r38, %r_red_r, %r37;\n\
         \x20   st.shared.v4.f32 [%r38 +  0], {%d0, %d1, %d2, %d3};\n\
         \x20   st.shared.v4.f32 [%r38 + 16], {%e0, %e1, %e2, %e3};\n",
    );
    emit_wg4_bar(out, "L_M64_B1");
    out.push_str(
        r#"    ld.shared.v4.f32 {%d0, %d1, %d2, %d3}, [%r_red_r +    0];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 1024];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 2048];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 3072];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;

    ld.shared.v4.f32 {%e0, %e1, %e2, %e3}, [%r_red_r +   16];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 1040];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 2064];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%r_red_r + 3088];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;

    mul.f32 %d0, %d0, 0f3D3504F3; mul.f32 %d1, %d1, 0f3D3504F3; mul.f32 %d2, %d2, 0f3D3504F3; mul.f32 %d3, %d3, 0f3D3504F3;
    mul.f32 %e0, %e0, 0f3D3504F3; mul.f32 %e1, %e1, 0f3D3504F3; mul.f32 %e2, %e2, 0f3D3504F3; mul.f32 %e3, %e3, 0f3D3504F3;

    mov.u32 %r36, %tid.x;
    and.b32 %r37, %r36, 3; shl.b32 %r37, %r37, 1;
    shr.u32 %r36, %r_vm_c, %r37;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;
    shr.u32 %r36, %r36, 8;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;
    @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;
    @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;
    @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;
    @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;

    max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    max.f32 %mn0, %mc0, %mn0;

    max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    max.f32 %mn1, %mc1, %mn1;

    sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;
    sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;

    sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;
    sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;
    sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;
    sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;
    sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;
    sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;
    sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;
    sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;

    add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc0, %lc0, %al0, %f0; mov.f32 %mc0, %mn0;

    add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc1, %lc1, %al1, %f0; mov.f32 %mc1, %mn1;

    cvt.rn.f16x2.f32 %pa0, %d1, %d0; cvt.rn.f16x2.f32 %pa1, %d3, %d2;
    cvt.rn.f16x2.f32 %pa2, %e1, %e0; cvt.rn.f16x2.f32 %pa3, %e3, %e2;

    setp.eq.f32 %p8, %al0, 1.0; setp.eq.f32 %p9, %al1, 1.0; and.pred %p8, %p8, %p9;
    vote.sync.all.pred %p10, %p8, 0xffffffff;
    @%p10 bra L_M64_PV;
"#,
    );
    for j in 0..16u32 {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a}, %o{a}, %al0; mul.f32 %o{b}, %o{b}, %al0; mul.f32 %o{c}, %o{c}, %al1; mul.f32 %o{d}, %o{d}, %al1;",
            a = o0, b = o0 + 1, c = o0 + 2, d = o0 + 3,
        );
    }
    out.push_str(
        "L_M64_PV:\n\
         \x20   mov.u32 %r36, %tid.x;\n\
         \x20   and.b32 %r37, %r36, 15; shl.b32 %r37, %r37, 10;\n\
         \x20   shr.u32 %r38, %r36, 5; and.b32 %r38, %r38, 3; shl.b32 %r38, %r38, 8;\n\
         \x20   add.u32 %r39, %r37, %r38; mov.u32 %r37, s_k; add.u32 %r39, %r39, %r37; add.u32 %r39, %r39, %r_stg_c;\n\
         \x20   and.b32 %r37, %r36, 31; shr.u32 %r38, %r37, 4; and.b32 %r37, %r37, 7;\n\
         \x20   xor.b32 %r37, %r38, %r37; shl.b32 %r37, %r37, 4; // sw_pv\n",
    );
    for j4 in 0..4u32 {
        let xmask = j4 << 5;
        let a = j4 * 8;
        let b = a + 4;
        let c = (j4 + 4) * 8;
        let d = c + 4;
        let _ = write!(
            out,
            "    xor.b32 %r38, %r37, {xmask}; add.u32 %r_pv, %r39, %r38;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_pv + 0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{a0}, %o{a1}, %o{a2}, %o{a3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%o{a0}, %o{a1}, %o{a2}, %o{a3}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{b0}, %o{b1}, %o{b2}, %o{b3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb2, %mb3}}, {{%o{b0}, %o{b1}, %o{b2}, %o{b3}}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_pv + 128];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{c0}, %o{c1}, %o{c2}, %o{c3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb0, %mb1}}, {{%o{c0}, %o{c1}, %o{c2}, %o{c3}}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%o{d0}, %o{d1}, %o{d2}, %o{d3}}}, {{%pa0, %pa1, %pa2, %pa3}}, {{%mb2, %mb3}}, {{%o{d0}, %o{d1}, %o{d2}, %o{d3}}};\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3,
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3,
            d0 = d, d1 = d + 1, d2 = d + 2, d3 = d + 3,
        );
    }
    out.push_str(
        "L_M64_NEXT:\n\
         \x20   add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   setp.ge.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_M64_STORE;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   xor.b32 %r_stg_c, %r_stg_c, 16384;\n\
         \x20   mov.u32 %r_vm_c, %r_vm_n;\n\
         \x20   add.u32 %r40, %r_tcur, 1;\n\
         \x20   setp.lt.u32 %p0, %r40, %r_ttot;\n\
         \x20   @!%p0 bra L_M64_LOOP;\n\
         \x20   xor.b32 %r43, %r_stg_c, 16384;\n",
    );
    emit_mqa_f16_64h_issue_tile(out, "LP", "%r40", "%r43", "%r_vm_n");
    out.push_str(
        "    bra L_M64_LOOP;\n\
         \n\
         L_M64_STORE:\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a0}, %o{a0}, %al0; mul.f32 %o{a1}, %o{a1}, %al0; mul.f32 %o{a2}, %o{a2}, %al1; mul.f32 %o{a3}, %o{a3}, %al1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ld.param.u64 %rd11, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd12, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd11, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_M64_ROPE_DONE;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd10, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd10, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd10];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd11, %rd11, %rd10; add.u64 %rd12, %rd12, %rd10;\n",
    );
    for j in 0..8u32 {
        let a = 32 + j * 4;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd11 + {off}]; ld.global.nc.f32 %f1, [%rd12 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4, %o{a0}, %f0; fma.rn.f32 %f4, %o{a1}, %f1, %f4; mul.f32 %f5, %o{a1}, %f0; fma.rn.f32 %f5, %o{a0}, %f2, %f5; mov.f32 %o{a0}, %f4; mov.f32 %o{a1}, %f5;\n\
             \x20   mul.f32 %f4, %o{a2}, %f0; fma.rn.f32 %f4, %o{a3}, %f1, %f4; mul.f32 %f5, %o{a3}, %f0; fma.rn.f32 %f5, %o{a2}, %f2, %f5; mov.f32 %o{a2}, %f4; mov.f32 %o{a3}, %f5;\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "L_M64_ROPE_DONE:\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd14, [p_woa_suh];\n\
         \x20   setp.ne.u64 %p0, %rd14, 0;\n\
         \x20   @%p0 bra L_M64_FUSED_WOA;\n\
         \x20   // Plain FP16 store [m, nh, 512]\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;\n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;\n\
         \x20   shl.b32 %r19, %r24, 8; shl.b32 %r20, %r26, 2; add.u32 %r19, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;\n\
         \x20   add.u64 %rd8, %rd5, %rd6;\n\
         \x20   add.u64 %rd9, %rd8, 8192;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let off = j * 16;
        let _ = writeln!(
            out,
            "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.global.b32 [%rd8 + {off}], %mb0;\n\
             \x20   cvt.rn.f16x2.f32 %mb1, %o{a3}, %o{a2}; st.global.b32 [%rd9 + {off}], %mb1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ret;\n\
         \n\
         L_M64_FUSED_WOA:\n\
         \x20   // Wave H2d: Fused wo_a suh + Had128 + [E4M3 or pure-FP16] + [G, cm, 4096] transpose using dead s_k!\n\
         \x20   bar.sync 0;\n\
         \x20   ld.param.u64 %rd15, [p_woa_sc];\n\
         \x20   ld.param.u32 %r10,  [p_woa_cm];\n\
         \x20   ld.param.u32 %r11,  [p_woa_tok_off];\n\
         \x20   add.u32 %r11, %r11, %r15;       // tok_in_sub = k + ctaid.y\n\
         \x20   mov.u32 %r_lane, %r6;\n\
         \x20   setp.ne.u64 %p9, %rd15, 0;      // %p9 = true -> E4M3; false -> pure-FP16!\n\
         \x20   shl.b32 %r30, %r41, 13; shl.b32 %r31, %r24, 11; add.u32 %r30, %r30, %r31;\n\
         \x20   mov.u32 %r32, s_k; add.u32 %r33, %r32, %r30; // s_k_warp_base = s_k + wg*8192 + w*2048\n\
         \x20   shl.b32 %r34, %r25, 8; shl.b32 %r35, %r26, 2; add.u32 %r34, %r34, %r35;\n\
         \x20   add.u32 %r34, %r33, %r34;       // scatter ptr = s_k_warp_base + g*256 + t*4\n\
         \x20   shl.b32 %r35, %r6, 3; add.u32 %r35, %r33, %r35; // gather ptr = s_k_warp_base + lane*8\n",
    );
    for pass in 0..2u32 {
        let ptag = if pass == 0 { "P0" } else { "P1" };
        let red_off = pass * 16;
        for j in 0..16u32 {
            let a = j * 4 + pass * 2;
            let off = j * 16;
            let _ = writeln!(
                out,
                "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.shared.b32 [%r34 + {off}], %mb0;",
                a0 = a,
                a1 = a + 1,
            );
        }
        let _ = write!(
            out,
            "    bar.warp.sync 0xffffffff;\n\
             \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; shl.b32 %r30, %r41, 1; add.u32 %r5, %r5, %r30;\n\
             \x20   add.u32 %r5, %r5, {pass};       // g_grp = ctaid.x*8 + wg*2 + pass\n\
             \x20   mad.lo.u32 %r16, %r5, %r10, %r11; // dst_row = g_grp * cm + tok_in_sub\n\
             \x20   shl.b32 %r19, %r24, 7; shl.b32 %r20, %r6, 2; add.u32 %r19, %r19, %r20; // w*128 + lane*4\n\
             \x20   shl.b32 %r21, %r5, 12; add.u32 %r21, %r21, %r19;\n\
             \x20   cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd14, %rd6; // suh ptr\n\
             \x20   mov.u32 %r22, %r35;             // sm ptr\n\
             \x20   @%p9 bra L_M64_{ptag}_E8;\n\
             \x20   // Pure-FP16 fused wo_a path (ZERO FP8, ZERO bar.sync!)\n\
             \x20   cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 12; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             \x20   shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd5, %rd7; // dst FP16 ptr\n\
             \x20   mov.u32 %r27, 0;\n\
             L_M64_{ptag}_F16L:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r28, %r29}}, [%rd6];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f4, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f5, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f6, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f7, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;\n\
             {had}\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1, %f0; cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n\
             \x20   st.global.v2.u32 [%rd7], {{%mb0, %mb1}};\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd6, %rd6, 1024; add.u64 %rd7, %rd7, 1024;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_M64_{ptag}_F16L;\n\
             \x20   bra L_M64_{ptag}_DONE;\n\
             L_M64_{ptag}_E8:\n\
             \x20   mov.f32 %mn0, 0.0;              // warp f_max\n\
             \x20   mov.u32 %r27, 0;\n\
             L_M64_{ptag}_E8L1:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r28, %r29}}, [%rd6];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f4, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f5, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f6, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f7, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;\n\
             {had}\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1, %f0; cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n\
             \x20   st.shared.v2.u32 [%r22], {{%mb0, %mb1}};\n\
             \x20   abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;\n\
             \x20   max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %mn0, %mn0, %f0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd6, %rd6, 1024;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_M64_{ptag}_E8L1;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0, 16, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  8, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  4, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mov.u32 %r30, s_red; shl.b32 %r31, %r41, 12; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, {red_off};\n\
             \x20   shl.b32 %r31, %r24, 2; add.u32 %r31, %r30, %r31;\n\
             \x20   setp.eq.u32 %p1, %r6, 0; @%p1 st.shared.f32 [%r31], %mn0;\n",
            had = HAD128_INLINE_PTX,
        );
        emit_wg4_bar(out, &format!("L_M64_{ptag}_BW"));
        let _ = write!(
            out,
            "    ld.shared.f32 %mn0, [%r30 +  0]; ld.shared.f32 %f0, [%r30 +  4]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 +  8]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 + 12]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mul.f32 %mn1, %mn0, 0f3b800000; max.f32 %mn1, %mn1, 0f358637bd;\n\
             \x20   rcp.approx.ftz.f32 %al0, %mn1;\n\
             \x20   mul.f32 %f0, %mn1, 0f3C800000;  // * (1/64)\n\
             \x20   setp.eq.u32 %p1, %r42, 0;\n\
             \x20   cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd15, %rd8;\n\
             \x20   @%p1 st.global.f32 [%rd8], %f0;\n\
             \x20   cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 12; cvt.u64.u32 %rd8, %r19;\n\
             \x20   add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd5, %rd7; // dst E4M3 ptr\n\
             \x20   mov.u32 %r22, %r35;\n\
             \x20   mov.u32 %r27, 0;\n\
             L_M64_{ptag}_E8L2:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %al0; mul.f32 %f1, %f1, %al0; mul.f32 %f2, %f2, %al0; mul.f32 %f3, %f3, %al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %eb1, %f3, %f2;\n\
             \x20   mov.b32 %mb0, {{%eb0, %eb1}};\n\
             \x20   st.global.u32 [%rd7], %mb0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd7, %rd7, 512;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_M64_{ptag}_E8L2;\n\
             L_M64_{ptag}_DONE:\n"
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_mqa_kv8_issue_tile(out: &mut String, tag: &str, t_reg: &str, stgk_reg: &str, vm_reg: &str) {
    let _ = write!(
        out,
        "    mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r29, %r23, 5;          // k0 = warp 0..7\n\
         \x20   and.b32 %r30, %r23, 31;         // c16 = lane 0..31\n\
         \x20   setp.eq.u32 %p_l0, %r30, 0;\n\
         \x20   shl.b32 %r31, %r30, 4; cvt.u64.u32 %rd11, %r31; // c16 * 16\n\
         \x20   mul.lo.u32 %r32, %r29, 528; add.u32 %r32, %r32, %r31;\n\
         \x20   mov.u32 %r_st, s_k; add.u32 %r_st, %r_st, %r32; add.u32 %r_st, %r_st, {stgk_reg};\n\
         \x20   setp.eq.u32 %p1, {stgk_reg}, 0; selp.u32 %r32, 0, 128, %p1;\n\
         \x20   shl.b32 %r31, %r29, 2; add.u32 %r32, %r32, %r31;\n\
         \x20   mov.u32 %r_sts, s_ksc; add.u32 %r_sts, %r_sts, %r32;\n\
         \x20   setp.lt.u32 %p1, {t_reg}, %r_twin;\n\
         \x20   @!%p1 bra L_MK8_{tag}_C;\n\
         \x20   ld.param.u64 %rd12, [p_ring_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_ring_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_ring_size]; sub.u32 %r33, %r33, 1;\n\
         \x20   shl.b32 %r34, {t_reg}, 5; add.u32 %r34, %r0, %r34; // start_k\n\
         \x20   sub.u32 %r35, %r1, %r34; min.u32 %r35, %r35, 32;   // cnt\n\
         \x20   mov.u32 %r36, 1; shl.b32 %r36, %r36, %r35; sub.u32 %r36, %r36, 1;\n\
         \x20   setp.ge.u32 %p2, %r35, 32; selp.u32 {vm_reg}, 0xFFFFFFFF, %r36, %p2;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 8;
        let sm_off = j * 4224;
        let sc_off = j * 32;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add}; setp.lt.u32 %p2, %r36, %r35;\n\
             \x20   selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2;\n\
             \x20   add.u32 %r39, %r34, %r36; and.b32 %r39, %r39, %r33;\n\
             \x20   cvt.u64.u32 %rd10, %r39; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r_st + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r_sts + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         \x20   bra L_MK8_{tag}_D;\n\
         L_MK8_{tag}_C:\n\
         \x20   ld.param.u64 %rd12, [p_comp_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_comp_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_idx_stride_elems];\n\
         \x20   sub.u32 %r34, {t_reg}, %r_twin; shl.b32 %r34, %r34, 5;\n\
         \x20   add.u32 %r35, %r34, %r30;       // comp_off + lane\n\
         \x20   setp.lt.u32 %p2, %r35, %r3;\n\
         \x20   setp.eq.u32 %p3, %r33, 0;\n\
         \x20   @!%p3 bra L_MK8_{tag}_CI;\n\
         \x20   selp.s32 %si0, %r35, -1, %p2;\n\
         \x20   bra L_MK8_{tag}_CV;\n\
         L_MK8_{tag}_CI:\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   @!%p2 bra L_MK8_{tag}_CV;\n\
         \x20   ld.param.u64 %rd14, [p_c_idx_base];\n\
         \x20   mov.u32 %r36, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd10, %r36, %r33; cvt.u64.u32 %rd15, %r35; add.u64 %rd10, %rd10, %rd15;\n\
         \x20   shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd14, %rd10;\n\
         \x20   ld.global.nc.s32 %si0, [%rd10];\n\
         L_MK8_{tag}_CV:\n\
         \x20   setp.ge.s32 %p2, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 {vm_reg}, %p2, 0xffffffff;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 8;
        let sm_off = j * 4224;
        let sc_off = j * 32;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add};\n\
             \x20   shfl.sync.idx.b32 %si1, %si0, %r36, 0x1f, 0xffffffff;\n\
             \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
             \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r_st + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r_sts + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         L_MK8_{tag}_D:\n"
    );
}

/// Wave G3 (Lean 4 Spark Theorem 16.2): `dsv41_mqa_prefill_e4m3_32h_kv8_2stage`!
/// - Consumes ONCE-per-layer pre-quantized E4M3 `p_ring_kv8`/`p_comp_kv8` + `f32` row scales (`-512x` KV quant!).
/// - `42,240 B` static SMEM (`s_k[2][32][528 B]` + `s_ksc[2][32 f32]` + `s_red[2048 f32]`) -> `2` CTAs/SM (`16` warps/SM)!
/// - 2-stage `cp.async.cg/ca` double-buffering (`4x16B`/thr exact), warpgroup-independent `bar.sync 1/2, 128`,
///   warp-uniform `vote.sync.all.pred` skip-rescale, 241 TFLOP/s FP8 TC QK^T & PV, inline FP32 Inv-RoPE!
/// Grid = (`num_heads / 32`, `batch_m`, 1), Block = (`256`, 1, 1).
fn emit_mqa_prefill_e4m3_32h_kv8_2stage(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mqa_prefill_e4m3_32h_kv8_2stage(
    .param .u64 p_q_f16,
    .param .u64 p_ring_kv8,
    .param .u64 p_ring_ksc,
    .param .u64 p_comp_kv8,
    .param .u64 p_comp_ksc,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out_f16,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off
)
{
    .shared .align 16 .b8  s_k[33792];
    .shared .align 16 .f32 s_ksc[64];
    .shared .align 16 .f32 s_red[2048];
    .reg .pred %p<12>, %p_l0;
    .reg .s32 %si<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .b16 %eb<2>;
    .reg .u32 %r<42>;
    .reg .u32 %r_st, %r_sts, %r_sk_qk, %r_sk_pv, %r_ksc_p, %r_red_w, %r_red_r;
    .reg .u32 %r_twin, %r_ttot, %r_tcur, %r_tnxt, %r_stg_c, %r_stg_n, %r_vm_c, %r_vm_n;
    .reg .u32 %r_src0, %r_src1, %rm_ca, %rm_p1, %rm_p2, %r_t0, %r_t1, %r_u0, %r_u1;
    .reg .u64 %rd<16>;
    .reg .b32 %qa<16>, %mb<2>, %pa<4>, %pk0;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>, %e<4>, %g<4>, %h<4>, %f<8>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;
    .reg .f32 %qsc0, %qsc1, %psc0, %psc1, %ipsc0, %ipsc1;

    ld.param.u64 %rd0,  [p_q_f16];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd12, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd12, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd12];

    mov.u32 %r23, %tid.x;
    shr.u32 %r40, %r23, 7;          // wg 0..1
    and.b32 %r41, %r23, 127;
    shr.u32 %r24, %r41, 5;          // w 0..3
    and.b32 %r6,  %r23, 31;         // lane 0..31
    shr.u32 %r25, %r6, 2;           // g 0..7
    and.b32 %r26, %r6, 3;           // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;
    shl.b32 %r30, %r40, 4; or.b32 %r5, %r5, %r30;
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MK8_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MK8_NCOMP;
L_MK8_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MK8_NCOMP:
    setp.ne.u64 %p6, %rd12, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MK8_NCOMP_IMM;
    shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.u32 %r3, [%rd10];
    bra L_MK8_NCOMP_DONE;
L_MK8_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd10, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;
    shr.u64 %rd10, %rd10, %r16; cvt.u32.u64 %r3, %rd10; and.b32 %r3, %r3, 0xFFFF;
L_MK8_NCOMP_DONE:

    // Load FP16 Q for heads h0 = r5+g, h1 = r5+g+8 -> per-128 E4M3 in %qa0..%qa15!
    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;
    shl.b32 %r19, %r24, 8;
    shl.b32 %r20, %r26, 3;
    add.u32 %r21, %r19, %r20;
    cvt.u64.u32 %rd7, %r21; add.u64 %rd7, %rd6, %rd7; add.u64 %rd7, %rd0, %rd7;
    add.u64 %rd9, %rd7, 8192;
    mov.f32 %qsc0, 0.0; mov.f32 %qsc1, 0.0;
"#,
    );
    for ki in 0..4u32 {
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc0,%qsc0,%f0;\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc1,%qsc1,%f0;\n"
        );
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f0, %qsc0, 1, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc0, 2, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 1, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 2, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   mul.f32 %qsc0, %qsc0, 0f3b800000; max.f32 %qsc0, %qsc0, 0f358637bd; rcp.approx.ftz.f32 %ipsc0, %qsc0;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3b800000; max.f32 %qsc1, %qsc1, 0f358637bd; rcp.approx.ftz.f32 %ipsc1, %qsc1;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a0}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a1}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%ipsc0; mul.f32 %f1,%f1,%ipsc0; mul.f32 %f2,%f2,%ipsc0; mul.f32 %f3,%f3,%ipsc0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a2}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r_t0,%r_t1}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r_t0; mov.b32 {{%rs2,%rs3}}, %r_t1;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%ipsc1; mul.f32 %f1,%f1,%ipsc1; mul.f32 %f2,%f2,%ipsc1; mul.f32 %f3,%f3,%ipsc1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a3}, {{%eb0,%eb1}};\n"
        );
    }
    out.push_str(
        "    mul.f32 %qsc0, %qsc0, 0f3D3504F3;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3D3504F3;\n\
         \x20   // Lean 4 Spark Theorem 50.1: static-SMEM 32h kernel keeps mc0/mc1/lc0/lc1 in registers (0 dynamic smem[]!).\n\
         \x20   cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
         \x20   ld.global.nc.f32 %mc0, [%rd10 +  0];\n\
         \x20   ld.global.nc.f32 %mc1, [%rd10 + 32];\n\
         \x20   mov.f32 %lc0, 1.0; mov.f32 %lc1, 1.0;\n",
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        "    // Precompute SMEM bases & shuffle masks\n\
         \x20   shl.b32 %r29, %r40, 12; shl.b32 %r30, %r6, 5; add.u32 %r29, %r29, %r30;\n\
         \x20   mov.u32 %r_red_r, s_red; add.u32 %r_red_r, %r_red_r, %r29;\n\
         \x20   shl.b32 %r30, %r24, 10; add.u32 %r_red_w, %r_red_r, %r30;\n\
         \x20   shl.b32 %r29, %r25, 2; and.b32 %r30, %r26, 1; shl.b32 %r30, %r30, 1;\n\
         \x20   or.b32 %r_src0, %r29, %r30; or.b32 %r_src1, %r_src0, 1;\n\
         \x20   setp.lt.u32 %p0, %r26, 2; selp.u32 %rm_ca, 0x5410, 0x7632, %p0;\n\
         \x20   and.b32 %r29, %r25, 1; setp.eq.u32 %p0, %r29, 0; selp.u32 %rm_p1, 0x6240, 0x3715, %p0;\n\
         \x20   and.b32 %r29, %r25, 2; setp.eq.u32 %p0, %r29, 0; selp.u32 %rm_p2, 0x5410, 0x3276, %p0;\n\
         \x20   setp.gt.u32 %p0, %r1, %r0;\n\
         \x20   sub.u32 %r30, %r1, %r0; selp.u32 %r30, %r30, 0, %p0;\n\
         \x20   add.u32 %r_twin, %r30, 31; shr.u32 %r_twin, %r_twin, 5;\n\
         \x20   add.u32 %r31, %r3, 31;     shr.u32 %r31, %r31, 5;\n\
         \x20   add.u32 %r_ttot, %r_twin, %r31;\n\
         \x20   setp.eq.u32 %p0, %r_ttot, 0;\n\
         \x20   @%p0 bra L_MK8_STORE;\n\
         \x20   mov.u32 %r_tcur, 0;\n\
         \x20   mov.u32 %r_stg_c, 0;\n",
    );
    emit_mqa_kv8_issue_tile(out, "P0", "%r_tcur", "%r_stg_c", "%r_vm_c");
    out.push_str(
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r_tnxt, 1;\n\
         \x20   mov.u32 %r_vm_n, 0;\n\
         \x20   setp.lt.u32 %p0, %r_tnxt, %r_ttot;\n\
         \x20   @!%p0 bra L_MK8_LOOP;\n\
         \x20   mov.u32 %r_stg_n, 16896;\n",
    );
    emit_mqa_kv8_issue_tile(out, "P1", "%r_tnxt", "%r_stg_n", "%r_vm_n");
    out.push_str(
        "L_MK8_LOOP:\n\
         \x20   setp.eq.u32 %p0, %r_vm_c, 0;\n\
         \x20   @%p0 bra L_MK8_NEXT;\n\
         \x20   mul.lo.u32 %r29, %r25, 528; shl.b32 %r30, %r24, 7; shl.b32 %r31, %r26, 2;\n\
         \x20   add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;\n\
         \x20   mov.u32 %r_sk_qk, s_k; add.u32 %r_sk_qk, %r_sk_qk, %r29; add.u32 %r_sk_qk, %r_sk_qk, %r_stg_c;\n\
         \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
         \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
         \x20   mov.f32 %g0,0.0; mov.f32 %g1,0.0; mov.f32 %g2,0.0; mov.f32 %g3,0.0;\n\
         \x20   mov.f32 %h0,0.0; mov.f32 %h1,0.0; mov.f32 %h2,0.0; mov.f32 %h3,0.0;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let d_off = ki * 32;
        for (kb, reg) in [(0u32, "d"), (1, "e"), (2, "g"), (3, "h")] {
            let b0 = kb * 4224 + d_off;
            let b1 = b0 + 16;
            let _ = write!(
                out,
                "    ld.shared.b32 %mb0, [%r_sk_qk + {b0}]; ld.shared.b32 %mb1, [%r_sk_qk + {b1}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%{reg}0,%{reg}1,%{reg}2,%{reg}3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%{reg}0,%{reg}1,%{reg}2,%{reg}3}};\n"
            );
        }
    }
    out.push_str(
        "    mul.f32 %d0,%d0,%qsc0; mul.f32 %d1,%d1,%qsc0; mul.f32 %d2,%d2,%qsc1; mul.f32 %d3,%d3,%qsc1;\n\
         \x20   mul.f32 %e0,%e0,%qsc0; mul.f32 %e1,%e1,%qsc0; mul.f32 %e2,%e2,%qsc1; mul.f32 %e3,%e3,%qsc1;\n\
         \x20   mul.f32 %g0,%g0,%qsc0; mul.f32 %g1,%g1,%qsc0; mul.f32 %g2,%g2,%qsc1; mul.f32 %g3,%g3,%qsc1;\n\
         \x20   mul.f32 %h0,%h0,%qsc0; mul.f32 %h1,%h1,%qsc0; mul.f32 %h2,%h2,%qsc1; mul.f32 %h3,%h3,%qsc1;\n\
         \x20   st.shared.v4.f32 [%r_red_w +  0], {%d0,%d1,%d2,%d3};\n\
         \x20   st.shared.v4.f32 [%r_red_w + 16], {%e0,%e1,%e2,%e3};\n\
         \x20   setp.eq.u32 %p11, %r40, 0; @%p11 bra L_MK8_B1A; bar.sync 2, 128; bra L_MK8_B1D;\n\
         L_MK8_B1A:\n\
         \x20   bar.sync 1, 128;\n\
         L_MK8_B1D:\n\
         \x20   ld.shared.v4.f32 {%d0,%d1,%d2,%d3}, [%r_red_r +    0];\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 1024]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 2048]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 3072]; add.f32 %d0,%d0,%f0; add.f32 %d1,%d1,%f1; add.f32 %d2,%d2,%f2; add.f32 %d3,%d3,%f3;\n\
         \x20   ld.shared.v4.f32 {%e0,%e1,%e2,%e3}, [%r_red_r +   16];\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 1040]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 2064]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 3088]; add.f32 %e0,%e0,%f0; add.f32 %e1,%e1,%f1; add.f32 %e2,%e2,%f2; add.f32 %e3,%e3,%f3;\n\
         \x20   @%p11 bra L_MK8_B2A; bar.sync 2, 128; bra L_MK8_B2D;\n\
         L_MK8_B2A:\n\
         \x20   bar.sync 1, 128;\n\
         L_MK8_B2D:\n\
         \x20   st.shared.v4.f32 [%r_red_w +  0], {%g0,%g1,%g2,%g3};\n\
         \x20   st.shared.v4.f32 [%r_red_w + 16], {%h0,%h1,%h2,%h3};\n\
         \x20   @%p11 bra L_MK8_B3A; bar.sync 2, 128; bra L_MK8_B3D;\n\
         L_MK8_B3A:\n\
         \x20   bar.sync 1, 128;\n\
         L_MK8_B3D:\n\
         \x20   ld.shared.v4.f32 {%g0,%g1,%g2,%g3}, [%r_red_r +    0];\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 1024]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 2048]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 3072]; add.f32 %g0,%g0,%f0; add.f32 %g1,%g1,%f1; add.f32 %g2,%g2,%f2; add.f32 %g3,%g3,%f3;\n\
         \x20   ld.shared.v4.f32 {%h0,%h1,%h2,%h3}, [%r_red_r +   16];\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 1040]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 2064]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \x20   ld.shared.v4.f32 {%f0,%f1,%f2,%f3}, [%r_red_r + 3088]; add.f32 %h0,%h0,%f0; add.f32 %h1,%h1,%f1; add.f32 %h2,%h2,%f2; add.f32 %h3,%h3,%f3;\n\
         \x20   shl.b32 %r27, %r26, 1;\n\
         \x20   setp.eq.u32 %p0, %r_stg_c, 0; selp.u32 %r30, 0, 128, %p0;\n\
         \x20   shl.b32 %r29, %r27, 2; add.u32 %r29, %r29, %r30;\n\
         \x20   mov.u32 %r_ksc_p, s_ksc; add.u32 %r_ksc_p, %r_ksc_p, %r29;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p +  0]; ld.shared.f32 %f1, [%r_ksc_p +  4];\n\
         \x20   mul.f32 %d0,%d0,%f0; mul.f32 %d1,%d1,%f1; mul.f32 %d2,%d2,%f0; mul.f32 %d3,%d3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 32]; ld.shared.f32 %f1, [%r_ksc_p + 36];\n\
         \x20   mul.f32 %e0,%e0,%f0; mul.f32 %e1,%e1,%f1; mul.f32 %e2,%e2,%f0; mul.f32 %e3,%e3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 64]; ld.shared.f32 %f1, [%r_ksc_p + 68];\n\
         \x20   mul.f32 %g0,%g0,%f0; mul.f32 %g1,%g1,%f1; mul.f32 %g2,%g2,%f0; mul.f32 %g3,%g3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 96]; ld.shared.f32 %f1, [%r_ksc_p + 100];\n\
         \x20   mul.f32 %h0,%h0,%f0; mul.f32 %h1,%h1,%f1; mul.f32 %h2,%h2,%f0; mul.f32 %h3,%h3,%f1;\n\
         \x20   shr.u32 %r36, %r_vm_c, %r27;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p4,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p5,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p6,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p7,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p8,  %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p9,  %r37, 0;\n\
         \x20   shr.u32 %r36, %r36, 8;\n\
         \x20   and.b32 %r37, %r36, 1; setp.ne.u32 %p10, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 2; setp.ne.u32 %p11, %r37, 0;\n\
         \x20   @!%p4  mov.f32 %d0, 0fFF7FFFFF; @!%p4  mov.f32 %d2, 0fFF7FFFFF;\n\
         \x20   @!%p5  mov.f32 %d1, 0fFF7FFFFF; @!%p5  mov.f32 %d3, 0fFF7FFFFF;\n\
         \x20   @!%p6  mov.f32 %e0, 0fFF7FFFFF; @!%p6  mov.f32 %e2, 0fFF7FFFFF;\n\
         \x20   @!%p7  mov.f32 %e1, 0fFF7FFFFF; @!%p7  mov.f32 %e3, 0fFF7FFFFF;\n\
         \x20   @!%p8  mov.f32 %g0, 0fFF7FFFFF; @!%p8  mov.f32 %g2, 0fFF7FFFFF;\n\
         \x20   @!%p9  mov.f32 %g1, 0fFF7FFFFF; @!%p9  mov.f32 %g3, 0fFF7FFFFF;\n\
         \x20   @!%p10 mov.f32 %h0, 0fFF7FFFFF; @!%p10 mov.f32 %h2, 0fFF7FFFFF;\n\
         \x20   @!%p11 mov.f32 %h1, 0fFF7FFFFF; @!%p11 mov.f32 %h3, 0fFF7FFFFF;\n\
         \x20   max.f32 %f0,%d0,%d1; max.f32 %f1,%e0,%e1; max.f32 %f2,%g0,%g1; max.f32 %f3,%h0,%h1;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %mn0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   max.f32 %mn0, %mc0, %mn0;\n\
         \x20   max.f32 %f0,%d2,%d3; max.f32 %f1,%e2,%e3; max.f32 %f2,%g2,%g3; max.f32 %f3,%h2,%h3;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %mn1,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f0;\n\
         \x20   max.f32 %mn1, %mc1, %mn1;\n\
         \x20   sub.f32 %al0,%mc0,%mn0; mul.f32 %al0,%al0,0f3FB8AA3B; ex2.approx.f32 %al0,%al0;\n\
         \x20   sub.f32 %al1,%mc1,%mn1; mul.f32 %al1,%al1,0f3FB8AA3B; ex2.approx.f32 %al1,%al1;\n\
         \x20   sub.f32 %d0,%d0,%mn0; mul.f32 %d0,%d0,0f3FB8AA3B; ex2.approx.f32 %d0,%d0; @!%p4  mov.f32 %d0,0.0;\n\
         \x20   sub.f32 %d1,%d1,%mn0; mul.f32 %d1,%d1,0f3FB8AA3B; ex2.approx.f32 %d1,%d1; @!%p5  mov.f32 %d1,0.0;\n\
         \x20   sub.f32 %e0,%e0,%mn0; mul.f32 %e0,%e0,0f3FB8AA3B; ex2.approx.f32 %e0,%e0; @!%p6  mov.f32 %e0,0.0;\n\
         \x20   sub.f32 %e1,%e1,%mn0; mul.f32 %e1,%e1,0f3FB8AA3B; ex2.approx.f32 %e1,%e1; @!%p7  mov.f32 %e1,0.0;\n\
         \x20   sub.f32 %g0,%g0,%mn0; mul.f32 %g0,%g0,0f3FB8AA3B; ex2.approx.f32 %g0,%g0; @!%p8  mov.f32 %g0,0.0;\n\
         \x20   sub.f32 %g1,%g1,%mn0; mul.f32 %g1,%g1,0f3FB8AA3B; ex2.approx.f32 %g1,%g1; @!%p9  mov.f32 %g1,0.0;\n\
         \x20   sub.f32 %h0,%h0,%mn0; mul.f32 %h0,%h0,0f3FB8AA3B; ex2.approx.f32 %h0,%h0; @!%p10 mov.f32 %h0,0.0;\n\
         \x20   sub.f32 %h1,%h1,%mn0; mul.f32 %h1,%h1,0f3FB8AA3B; ex2.approx.f32 %h1,%h1; @!%p11 mov.f32 %h1,0.0;\n\
         \x20   sub.f32 %d2,%d2,%mn1; mul.f32 %d2,%d2,0f3FB8AA3B; ex2.approx.f32 %d2,%d2; @!%p4  mov.f32 %d2,0.0;\n\
         \x20   sub.f32 %d3,%d3,%mn1; mul.f32 %d3,%d3,0f3FB8AA3B; ex2.approx.f32 %d3,%d3; @!%p5  mov.f32 %d3,0.0;\n\
         \x20   sub.f32 %e2,%e2,%mn1; mul.f32 %e2,%e2,0f3FB8AA3B; ex2.approx.f32 %e2,%e2; @!%p6  mov.f32 %e2,0.0;\n\
         \x20   sub.f32 %e3,%e3,%mn1; mul.f32 %e3,%e3,0f3FB8AA3B; ex2.approx.f32 %e3,%e3; @!%p7  mov.f32 %e3,0.0;\n\
         \x20   sub.f32 %g2,%g2,%mn1; mul.f32 %g2,%g2,0f3FB8AA3B; ex2.approx.f32 %g2,%g2; @!%p8  mov.f32 %g2,0.0;\n\
         \x20   sub.f32 %g3,%g3,%mn1; mul.f32 %g3,%g3,0f3FB8AA3B; ex2.approx.f32 %g3,%g3; @!%p9  mov.f32 %g3,0.0;\n\
         \x20   sub.f32 %h2,%h2,%mn1; mul.f32 %h2,%h2,0f3FB8AA3B; ex2.approx.f32 %h2,%h2; @!%p10 mov.f32 %h2,0.0;\n\
         \x20   sub.f32 %h3,%h3,%mn1; mul.f32 %h3,%h3,0f3FB8AA3B; ex2.approx.f32 %h3,%h3; @!%p11 mov.f32 %h3,0.0;\n\
         \x20   add.f32 %f0,%d0,%d1; add.f32 %f1,%e0,%e1; add.f32 %f2,%g0,%g1; add.f32 %f3,%h0,%h1;\n\
         \x20   add.f32 %f0,%f0,%f1; add.f32 %f2,%f2,%f3; add.f32 %f0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,1,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,2,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   fma.rn.f32 %lc0,%lc0,%al0,%f0; mov.f32 %mc0,%mn0;\n\
         \x20   add.f32 %f0,%d2,%d3; add.f32 %f1,%e2,%e3; add.f32 %f2,%g2,%g3; add.f32 %f3,%h2,%h3;\n\
         \x20   add.f32 %f0,%f0,%f1; add.f32 %f2,%f2,%f3; add.f32 %f0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,1,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   shfl.sync.bfly.b32 %f1,%f0,2,0x1f,0xffffffff; add.f32 %f0,%f0,%f1;\n\
         \x20   fma.rn.f32 %lc1,%lc1,%al1,%f0; mov.f32 %mc1,%mn1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p +  0]; ld.shared.f32 %f1, [%r_ksc_p +  4];\n\
         \x20   mul.f32 %d0,%d0,%f0; mul.f32 %d1,%d1,%f1; mul.f32 %d2,%d2,%f0; mul.f32 %d3,%d3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 32]; ld.shared.f32 %f1, [%r_ksc_p + 36];\n\
         \x20   mul.f32 %e0,%e0,%f0; mul.f32 %e1,%e1,%f1; mul.f32 %e2,%e2,%f0; mul.f32 %e3,%e3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 64]; ld.shared.f32 %f1, [%r_ksc_p + 68];\n\
         \x20   mul.f32 %g0,%g0,%f0; mul.f32 %g1,%g1,%f1; mul.f32 %g2,%g2,%f0; mul.f32 %g3,%g3,%f1;\n\
         \x20   ld.shared.f32 %f0, [%r_ksc_p + 96]; ld.shared.f32 %f1, [%r_ksc_p + 100];\n\
         \x20   mul.f32 %h0,%h0,%f0; mul.f32 %h1,%h1,%f1; mul.f32 %h2,%h2,%f0; mul.f32 %h3,%h3,%f1;\n\
         \x20   max.f32 %f0,%d0,%d1; max.f32 %f1,%e0,%e1; max.f32 %f2,%g0,%g1; max.f32 %f3,%h0,%h1;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %psc0,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc0,1,0x1f,0xffffffff; max.f32 %psc0,%psc0,%f0;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc0,2,0x1f,0xffffffff; max.f32 %psc0,%psc0,%f0;\n\
         \x20   mul.f32 %psc0,%psc0,0f3b800000; max.f32 %psc0,%psc0,0f358637bd; rcp.approx.ftz.f32 %ipsc0,%psc0;\n\
         \x20   max.f32 %f0,%d2,%d3; max.f32 %f1,%e2,%e3; max.f32 %f2,%g2,%g3; max.f32 %f3,%h2,%h3;\n\
         \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %psc1,%f0,%f2;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc1,1,0x1f,0xffffffff; max.f32 %psc1,%psc1,%f0;\n\
         \x20   shfl.sync.bfly.b32 %f0,%psc1,2,0x1f,0xffffffff; max.f32 %psc1,%psc1,%f0;\n\
         \x20   mul.f32 %psc1,%psc1,0f3b800000; max.f32 %psc1,%psc1,0f358637bd; rcp.approx.ftz.f32 %ipsc1,%psc1;\n\
         \x20   mul.f32 %d0,%d0,%ipsc0; mul.f32 %d1,%d1,%ipsc0; mul.f32 %e0,%e0,%ipsc0; mul.f32 %e1,%e1,%ipsc0;\n\
         \x20   mul.f32 %g0,%g0,%ipsc0; mul.f32 %g1,%g1,%ipsc0; mul.f32 %h0,%h0,%ipsc0; mul.f32 %h1,%h1,%ipsc0;\n\
         \x20   mul.f32 %d2,%d2,%ipsc1; mul.f32 %d3,%d3,%ipsc1; mul.f32 %e2,%e2,%ipsc1; mul.f32 %e3,%e3,%ipsc1;\n\
         \x20   mul.f32 %g2,%g2,%ipsc1; mul.f32 %g3,%g3,%ipsc1; mul.f32 %h2,%h2,%ipsc1; mul.f32 %h3,%h3,%ipsc1;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%d1,%d0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%e1,%e0; mov.b32 %r_t0, {%eb0,%eb1};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa0, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%d3,%d2; cvt.rn.satfinite.e4m3x2.f32 %eb1,%e3,%e2; mov.b32 %r_t0, {%eb0,%eb1};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa1, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%g1,%g0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%h1,%h0; mov.b32 %r_t0, {%eb0,%eb1};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa2, %r_u0, %r_u1, %rm_ca;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%g3,%g2; cvt.rn.satfinite.e4m3x2.f32 %eb1,%h3,%h2; mov.b32 %r_t0, {%eb0,%eb1};\n\
         \x20   shfl.sync.idx.b32 %r_u0, %r_t0, %r_src0, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %r_u1, %r_t0, %r_src1, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %pa3, %r_u0, %r_u1, %rm_ca;\n\
         \x20   setp.eq.f32 %p8, %al0, 1.0; setp.eq.f32 %p9, %al1, 1.0; and.pred %p8, %p8, %p9;\n\
         \x20   vote.sync.all.pred %p10, %p8, 0xffffffff;\n\
         \x20   @%p10 bra L_MK8_PV;\n",
    );
    for j in 0..16u32 {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a}, %o{a}, %al0; mul.f32 %o{b}, %o{b}, %al0; mul.f32 %o{c}, %o{c}, %al1; mul.f32 %o{d}, %o{d}, %al1;",
            a = o0, b = o0 + 1, c = o0 + 2, d = o0 + 3,
        );
    }
    out.push_str(
        "L_MK8_PV:\n\
         \x20   shl.b32 %r29, %r26, 2; and.b32 %r31, %r25, 3; add.u32 %r29, %r29, %r31;\n\
         \x20   mul.lo.u32 %r29, %r29, 528; shl.b32 %r30, %r24, 7; add.u32 %r29, %r29, %r30;\n\
         \x20   and.b32 %r31, %r25, 4; add.u32 %r29, %r29, %r31;\n\
         \x20   mov.u32 %r_sk_pv, s_k; add.u32 %r_sk_pv, %r_sk_pv, %r29; add.u32 %r_sk_pv, %r_sk_pv, %r_stg_c;\n",
    );
    for nj in 0..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 8;
        let off1 = off + 8448;
        let _ = write!(
            out,
            "    ld.shared.u32 %r_t0, [%r_sk_pv + {off}]; shfl.sync.bfly.b32 %r_t1, %r_t0, 4, 0x1f, 0xffffffff; prmt.b32 %r_t0, %r_t0, %r_t1, %rm_p1;\n\
             \x20   shfl.sync.bfly.b32 %r_t1, %r_t0, 8, 0x1f, 0xffffffff; prmt.b32 %mb0, %r_t0, %r_t1, %rm_p2;\n\
             \x20   ld.shared.u32 %r_t0, [%r_sk_pv + {off1}]; shfl.sync.bfly.b32 %r_t1, %r_t0, 4, 0x1f, 0xffffffff; prmt.b32 %r_t0, %r_t0, %r_t1, %rm_p1;\n\
             \x20   shfl.sync.bfly.b32 %r_t1, %r_t0, 8, 0x1f, 0xffffffff; prmt.b32 %mb1, %r_t0, %r_t1, %rm_p2;\n\
             \x20   mov.f32 %f0,0.0; mov.f32 %f1,0.0; mov.f32 %f2,0.0; mov.f32 %f3,0.0;\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%f0,%f1,%f2,%f3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb0,%mb1}}, {{%f0,%f1,%f2,%f3}};\n\
             \x20   fma.rn.f32 %o{o0},%f0,%psc0,%o{o0}; fma.rn.f32 %o{o1},%f1,%psc0,%o{o1}; fma.rn.f32 %o{o2},%f2,%psc1,%o{o2}; fma.rn.f32 %o{o3},%f3,%psc1,%o{o3};\n"
        );
    }
    out.push_str(
        "L_MK8_NEXT:\n\
         \x20   add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   setp.ge.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_MK8_STORE;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   xor.b32 %r_stg_c, %r_stg_c, 16896;\n\
         \x20   mov.u32 %r_vm_c, %r_vm_n;\n\
         \x20   add.u32 %r_tnxt, %r_tcur, 1;\n\
         \x20   setp.lt.u32 %p0, %r_tnxt, %r_ttot;\n\
         \x20   @!%p0 bra L_MK8_LOOP;\n\
         \x20   xor.b32 %r_stg_n, %r_stg_c, 16896;\n",
    );
    emit_mqa_kv8_issue_tile(out, "LP", "%r_tnxt", "%r_stg_n", "%r_vm_n");
    out.push_str(
        "    bra L_MK8_LOOP;\n\
         \n\
         L_MK8_STORE:\n\
         \x20   ld.param.u64 %rd5, [p_out_f16];\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r23, %tid.x; shr.u32 %r40, %r23, 7; and.b32 %r41, %r23, 127; shr.u32 %r24, %r41, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3; shl.b32 %r27, %r26, 1;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5; shl.b32 %r30, %r40, 4; or.b32 %r5, %r5, %r30;\n\
         \x20   add.u32 %r28, %r5, %r25; mov.u32 %r15, %ctaid.y;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28; cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;\n\
         \x20   shl.b32 %r19, %r24, 8; shl.b32 %r20, %r27, 1; add.u32 %r21, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd8, %r21; add.u64 %rd8, %rd6, %rd8; add.u64 %rd8, %rd5, %rd8;\n\
         \x20   add.u64 %rd9, %rd8, 8192;\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n",
    );
    for nj in 0..8u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 16;
        let _ = write!(
            out,
            "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; cvt.rn.f16x2.f32 %pk0,%o{o1},%o{o0}; st.global.u32 [%rd8 + {off}], %pk0;\n\
             \x20   mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1; cvt.rn.f16x2.f32 %pk0,%o{o3},%o{o2}; st.global.u32 [%rd9 + {off}], %pk0;\n"
        );
    }
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let _ = write!(
            out,
            "    mul.f32 %o{o0},%o{o0},%al0; mul.f32 %o{o1},%o{o1},%al0; mul.f32 %o{o2},%o{o2},%al1; mul.f32 %o{o3},%o{o3},%al1;\n"
        );
    }
    out.push_str(
        "    ld.param.u64 %rd11, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd12, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd11, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_MK8_ST_TAIL;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd10, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd10, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd10];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd11, %rd11, %rd10; add.u64 %rd12, %rd12, %rd10;\n",
    );
    for j in 0..8u32 {
        let o0 = 32 + j * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd11 + {off}]; ld.global.nc.f32 %f1, [%rd12 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4,%o{o0},%f0; fma.rn.f32 %f4,%o{o1},%f1,%f4; mul.f32 %f5,%o{o1},%f0; fma.rn.f32 %f5,%o{o0},%f2,%f5; mov.f32 %o{o0},%f4; mov.f32 %o{o1},%f5;\n\
             \x20   mul.f32 %f4,%o{o2},%f0; fma.rn.f32 %f4,%o{o3},%f1,%f4; mul.f32 %f5,%o{o3},%f0; fma.rn.f32 %f5,%o{o2},%f2,%f5; mov.f32 %o{o2},%f4; mov.f32 %o{o3},%f5;\n"
        );
    }
    out.push_str("L_MK8_ST_TAIL:\n");
    for nj in 8..16u32 {
        let o0 = nj * 4;
        let o1 = o0 + 1;
        let o2 = o0 + 2;
        let o3 = o0 + 3;
        let off = nj * 16;
        let _ = write!(
            out,
            "    cvt.rn.f16x2.f32 %pk0,%o{o1},%o{o0}; st.global.u32 [%rd8 + {off}], %pk0;\n\
             \x20   cvt.rn.f16x2.f32 %pk0,%o{o3},%o{o2}; st.global.u32 [%rd9 + {off}], %pk0;\n"
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_mqa_kv8_64h_issue_tile(out: &mut String, tag: &str, t_reg: &str, stgk_reg: &str, vm_reg: &str) {
    // Wave J-B4 (Lean 4 Spark Theorem 21.2): 3-bit XOR-swizzled s_k[2][32][512 B] (stage stride 16384 B)
    // + s_ksc at smem + 32768 (stage stride 128 B). ((k0 + 16) & 7) == (k0 & 7) -> same swizzle!
    let _ = write!(
        out,
        "    mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r29, %r23, 5;          // k0 = warp 0..15\n\
         \x20   and.b32 %r30, %r23, 31;         // c16 = lane 0..31\n\
         \x20   setp.eq.u32 %p_l0, %r30, 0;\n\
         \x20   shl.b32 %r31, %r30, 4; cvt.u64.u32 %rd11, %r31; // c16 * 16 (global byte off)\n\
         \x20   and.b32 %r32, %r29, 7; xor.b32 %r32, %r30, %r32; shl.b32 %r32, %r32, 4; // sw_c16 * 16\n\
         \x20   shl.b32 %r31, %r29, 9; add.u32 %r32, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r32; add.u32 %r27, %r27, {stgk_reg}; // r_st\n\
         \x20   setp.eq.u32 %p1, {stgk_reg}, 0; selp.u32 %r32, 0, 128, %p1;\n\
         \x20   shl.b32 %r31, %r29, 2; add.u32 %r32, %r32, %r31;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 32768; add.u32 %r28, %r28, %r32; // r_sts\n\
         \x20   setp.lt.u32 %p1, {t_reg}, %r_twin;\n\
         \x20   @!%p1 bra L_MK64_{tag}_C;\n\
         \x20   ld.param.u64 %rd12, [p_ring_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_ring_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_ring_size]; sub.u32 %r33, %r33, 1;\n\
         \x20   shl.b32 %r34, {t_reg}, 5; add.u32 %r34, %r0, %r34;\n\
         \x20   sub.u32 %r35, %r1, %r34; min.u32 %r35, %r35, 32;\n\
         \x20   mov.u32 %r36, 1; shl.b32 %r36, %r36, %r35; sub.u32 %r36, %r36, 1;\n\
         \x20   setp.ge.u32 %p2, %r35, 32; selp.u32 {vm_reg}, 0xFFFFFFFF, %r36, %p2;\n"
    );
    for j in 0..2u32 {
        let k_add = j * 16;
        let sm_off = j * 8192;
        let sc_off = j * 64;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add}; setp.lt.u32 %p2, %r36, %r35;\n\
             \x20   selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2;\n\
             \x20   add.u32 %r39, %r34, %r36; and.b32 %r39, %r39, %r33;\n\
             \x20   cvt.u64.u32 %rd10, %r39; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r27 + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r28 + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         \x20   bra L_MK64_{tag}_D;\n\
         L_MK64_{tag}_C:\n\
         \x20   ld.param.u64 %rd12, [p_comp_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_comp_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_idx_stride_elems];\n\
         \x20   sub.u32 %r34, {t_reg}, %r_twin; shl.b32 %r34, %r34, 5;\n\
         \x20   add.u32 %r35, %r34, %r30;\n\
         \x20   setp.lt.u32 %p2, %r35, %r3;\n\
         \x20   setp.eq.u32 %p3, %r33, 0;\n\
         \x20   @!%p3 bra L_MK64_{tag}_CI;\n\
         \x20   selp.s32 %si0, %r35, -1, %p2;\n\
         \x20   bra L_MK64_{tag}_CV;\n\
         L_MK64_{tag}_CI:\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   @!%p2 bra L_MK64_{tag}_CV;\n\
         \x20   ld.param.u64 %rd14, [p_c_idx_base];\n\
         \x20   mov.u32 %r36, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd10, %r36, %r33; cvt.u64.u32 %rd15, %r35; add.u64 %rd10, %rd10, %rd15;\n\
         \x20   shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd14, %rd10;\n\
         \x20   ld.global.nc.s32 %si0, [%rd10];\n\
         L_MK64_{tag}_CV:\n\
         \x20   setp.ge.s32 %p2, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 {vm_reg}, %p2, 0xffffffff;\n"
    );
    for j in 0..2u32 {
        let k_add = j * 16;
        let sm_off = j * 8192;
        let sc_off = j * 64;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add};\n\
             \x20   shfl.sync.idx.b32 %si1, %si0, %r36, 0x1f, 0xffffffff;\n\
             \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
             \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r27 + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r28 + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         L_MK64_{tag}_D:\n"
    );
}

/// Wave J-B4 + J-C2 (Lean 4 Spark Theorems 21.2 & 22.2): `dsv41_mqa_prefill_e4m3_64h_kv8_2stage`!
/// - `512` threads (`4` wg x `4` warps = `16` warps/SM, `.maxntid 512, 1, 1`, `<= 128` regs = `0` spills),
///   `64` heads/CTA.
/// - `85,248 B` dynamic SMEM (`s_k[32768]` + `s_ksc[256]` + `s_red[32768]` + `s_vt[16384]` + `s_p[2048]` + `s_al_psc[512]` + `s_mc_lc[512]`).
/// - 4-warp head-partitioned softmax (`5` `ex2.approx`/lane vs `18`, 4x fewer SMEM reads, `mc/lc` in SMEM -> 0 spills, `1x ldmatrix.x4` `s_p`!).
/// Grid = (`num_heads / 64`, `batch_m`, 1), Block = (`512`, 1, 1), Dynamic SMEM = `85,248 B`.
fn emit_mqa_prefill_e4m3_64h_kv8_2stage(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mqa_prefill_e4m3_64h_kv8_2stage(
    .param .u64 p_q_f16,
    .param .u64 p_ring_kv8,
    .param .u64 p_ring_ksc,
    .param .u64 p_comp_kv8,
    .param .u64 p_comp_ksc,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off,
    .param .u64 p_woa_suh,
    .param .u64 p_woa_sc,
    .param .u32 p_woa_cm,
    .param .u32 p_woa_tok_off
)
.maxntid 512, 1, 1
{
    .reg .pred %p<12>, %p_l0, %p_neg;
    .reg .s32 %si<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .b16 %eb<2>;
    .reg .u32 %r<44>, %r_lane, %r_tmp;
    .reg .u32 %r_twin, %r_ttot, %r_tcur, %r_stg_c, %r_vm_c, %r_vm_n;
    .reg .u64 %rd<16>;
    .reg .b32 %qa<16>, %mb<4>, %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>, %e<4>, %g<4>, %h<4>, %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;
    .reg .f32 %qsc0, %qsc1, %psc0, %psc1;

    ld.param.u64 %rd0,  [p_q_f16];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd12, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd12, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd12];

    mov.u32 %r23, %tid.x;
    shr.u32 %r40, %r23, 7;          // wg 0..3
    and.b32 %r41, %r23, 127;
    shr.u32 %r24, %r41, 5;          // w 0..3
    and.b32 %r6,  %r23, 31;         // lane 0..31
    shr.u32 %r25, %r6, 2;           // g 0..7
    and.b32 %r26, %r6, 3;           // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;
    shl.b32 %r30, %r40, 4; or.b32 %r5, %r5, %r30;
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MK64_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MK64_NCOMP;
L_MK64_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MK64_NCOMP:
    setp.ne.u64 %p6, %rd12, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MK64_NCOMP_IMM;
    shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.u32 %r3, [%rd10];
    bra L_MK64_NCOMP_DONE;
L_MK64_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd10, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;
    shr.u64 %rd10, %rd10, %r16; cvt.u32.u64 %r3, %rd10; and.b32 %r3, %r3, 0xFFFF;
L_MK64_NCOMP_DONE:

    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;
    shl.b32 %r19, %r24, 8;
    shl.b32 %r20, %r26, 3;
    add.u32 %r21, %r19, %r20;
    cvt.u64.u32 %rd7, %r21; add.u64 %rd7, %rd6, %rd7; add.u64 %rd7, %rd0, %rd7;
    add.u64 %rd9, %rd7, 8192;
    mov.f32 %qsc0, 0.0; mov.f32 %qsc1, 0.0;
"#,
    );
    for ki in 0..4u32 {
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc0,%qsc0,%f0;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc1,%qsc1,%f0;\n"
        );
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f0, %qsc0, 1, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc0, 2, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 1, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 2, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   mul.f32 %qsc0, %qsc0, 0f3b800000; max.f32 %qsc0, %qsc0, 0f358637bd; rcp.approx.ftz.f32 %al0, %qsc0;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3b800000; max.f32 %qsc1, %qsc1, 0f358637bd; rcp.approx.ftz.f32 %al1, %qsc1;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al0; mul.f32 %f1,%f1,%al0; mul.f32 %f2,%f2,%al0; mul.f32 %f3,%f3,%al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a0}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al1; mul.f32 %f1,%f1,%al1; mul.f32 %f2,%f2,%al1; mul.f32 %f3,%f3,%al1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a1}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al0; mul.f32 %f1,%f1,%al0; mul.f32 %f2,%f2,%al0; mul.f32 %f3,%f3,%al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a2}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al1; mul.f32 %f1,%f1,%al1; mul.f32 %f2,%f2,%al1; mul.f32 %f3,%f3,%al1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a3}, {{%eb0,%eb1}};\n"
        );
    }
    out.push_str(
        "    mul.f32 %qsc0, %qsc0, 0f3D3504F3;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3D3504F3;\n\
         \x20   // Wave J-C2 (Theorem 22.2): Store per-head mc/lc in s_mc_lc[84736..85248) -> 0 register spills!\n\
         \x20   and.b32 %r30, %r6, 7; setp.eq.u32 %p0, %r30, 0;\n\
         \x20   @!%p0 bra L_MK64_INIT_SKIP;\n\
         \x20   shr.u32 %r30, %r6, 3; and.b32 %r31, %r30, 1; shr.u32 %r32, %r30, 1; shl.b32 %r32, %r32, 3;\n\
         \x20   shl.b32 %r33, %r24, 1; add.u32 %r30, %r33, %r31; add.u32 %r30, %r30, %r32; // h_in_16 (0..15)\n\
         \x20   add.u32 %r31, %r5, %r30;\n\
         \x20   cvt.u64.u32 %rd10, %r31; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
         \x20   ld.global.nc.f32 %mc0, [%rd10];\n\
         \x20   shl.b32 %r32, %r40, 6; shl.b32 %r33, %r30, 2; add.u32 %r32, %r32, %r33;\n\
         \x20   mov.u32 %r31, smem; add.u32 %r31, %r31, 84736; add.u32 %r31, %r31, %r32;\n\
         \x20   st.shared.f32 [%r31 +   0], %mc0;\n\
         \x20   mov.f32 %lc0, 1.0;\n\
         \x20   st.shared.f32 [%r31 + 256], %lc0;\n\
         L_MK64_INIT_SKIP:\n\
         \x20   bar.sync 0;\n",
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        "    setp.gt.u32 %p0, %r1, %r0;\n\
         \x20   sub.u32 %r30, %r1, %r0; selp.u32 %r30, %r30, 0, %p0;\n\
         \x20   add.u32 %r_twin, %r30, 31; shr.u32 %r_twin, %r_twin, 5;\n\
         \x20   add.u32 %r31, %r3, 31;     shr.u32 %r31, %r31, 5;\n\
         \x20   add.u32 %r_ttot, %r_twin, %r31;\n\
         \x20   setp.eq.u32 %p0, %r_ttot, 0;\n\
         \x20   @%p0 bra L_MK64_STORE;\n\
         \x20   mov.u32 %r_tcur, 0;\n\
         \x20   mov.u32 %r_stg_c, 0;\n",
    );
    emit_mqa_kv8_64h_issue_tile(out, "P0", "%r_tcur", "%r_stg_c", "%r_vm_c");
    out.push_str(
        "    cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r42, 1;\n\
         \x20   mov.u32 %r_vm_n, 0;\n\
         \x20   setp.lt.u32 %p0, %r42, %r_ttot;\n\
         \x20   @!%p0 bra L_MK64_LOOP;\n\
         \x20   mov.u32 %r43, 16384;\n",
    );
    emit_mqa_kv8_64h_issue_tile(out, "P1", "%r42", "%r43", "%r_vm_n");
    out.push_str(
        "L_MK64_LOOP:\n\
         \x20   setp.eq.u32 %p0, %r_vm_c, 0;\n\
         \x20   @%p0 bra L_MK64_NEXT;\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r40, %r23, 7; and.b32 %r41, %r23, 127; shr.u32 %r24, %r41, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   // Wave J-B4: 8x ldmatrix.x4 QK from 3-bit XOR-swizzled s_k[2][32][512 B] (0 bank conflicts!)\n\
         \x20   shr.u32 %r29, %r6, 3; and.b32 %r30, %r6, 7; // r29=lane>>3 (0..3), r30=lane&7 (0..7)\n\
         \x20   and.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 2; add.u32 %r31, %r31, %r30; // k_in_16 (0..15)\n\
         \x20   shl.b32 %r31, %r31, 9; shl.b32 %r32, %r24, 7; add.u32 %r31, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r_stg_c; add.u32 %r27, %r27, %r31; // base for ki=0\n\
         \x20   and.b32 %r29, %r29, 1; xor.b32 %r29, %r29, %r30; shl.b32 %r29, %r29, 4; // sw_lo * 16\n\
         \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
         \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
         \x20   mov.f32 %g0,0.0; mov.f32 %g1,0.0; mov.f32 %g2,0.0; mov.f32 %g3,0.0;\n\
         \x20   mov.f32 %h0,0.0; mov.f32 %h1,0.0; mov.f32 %h2,0.0; mov.f32 %h3,0.0;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let xmask = ki << 5;
        let wsync = if ki == 2 { "    bar.warp.sync 0xffffffff;\n" } else { "" };
        let _ = write!(
            out,
            "{wsync}    xor.b32 %r30, %r29, {xmask}; add.u32 %r31, %r27, %r30;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r31 +    0];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%d0,%d1,%d2,%d3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%d0,%d1,%d2,%d3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%e0,%e1,%e2,%e3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb2,%mb3}}, {{%e0,%e1,%e2,%e3}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r31 + 8192];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%g0,%g1,%g2,%g3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%g0,%g1,%g2,%g3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%h0,%h1,%h2,%h3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb2,%mb3}}, {{%h0,%h1,%h2,%h3}};\n"
        );
    }
    out.push_str(
        "    mul.f32 %d0,%d0,%qsc0; mul.f32 %d1,%d1,%qsc0; mul.f32 %d2,%d2,%qsc1; mul.f32 %d3,%d3,%qsc1;\n\
         \x20   mul.f32 %e0,%e0,%qsc0; mul.f32 %e1,%e1,%qsc0; mul.f32 %e2,%e2,%qsc1; mul.f32 %e3,%e3,%qsc1;\n\
         \x20   mul.f32 %g0,%g0,%qsc0; mul.f32 %g1,%g1,%qsc0; mul.f32 %g2,%g2,%qsc1; mul.f32 %g3,%g3,%qsc1;\n\
         \x20   mul.f32 %h0,%h0,%qsc0; mul.f32 %h1,%h1,%qsc0; mul.f32 %h2,%h2,%qsc1; mul.f32 %h3,%h3,%qsc1;\n\
         \x20   // Single-barrier 64-byte/lane reduction in smem + 33024 (32768 B)\n\
         \x20   shl.b32 %r29, %r40, 13; shl.b32 %r30, %r6, 6; add.u32 %r29, %r29, %r30;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 33024; add.u32 %r28, %r28, %r29; // r_red_r (preserved!)\n\
         \x20   shl.b32 %r30, %r24, 11; add.u32 %r29, %r28, %r30;\n\
         \x20   st.shared.v4.f32 [%r29 +  0], {%d0,%d1,%d2,%d3};\n\
         \x20   st.shared.v4.f32 [%r29 + 16], {%e0,%e1,%e2,%e3};\n\
         \x20   st.shared.v4.f32 [%r29 + 32], {%g0,%g1,%g2,%g3};\n\
         \x20   st.shared.v4.f32 [%r29 + 48], {%h0,%h1,%h2,%h3};\n\
         \x20   // Wave J-B4 (Lean 4 Theorem 21.2): Cooperative 512-thr zero-shfl 4x4 byte transpose s_k -> s_vt[65792..82176)!\n\
         \x20   shr.u32 %r29, %r23, 5;          // tw = tid>>5 (0..15)\n\
         \x20   shr.u32 %r30, %r6,  3;          // r4 = lane>>3 (0..3)\n\
         \x20   and.b32 %r31, %r6,  7;          // c4 = lane&7  (0..7)\n\
         \x20   // Source c16 = tw*2 + (c4>>2), in16_byte = (c4&3)*4, k_base = r4*4\n\
         \x20   shl.b32 %r32, %r29, 1; shr.u32 %r33, %r31, 2; add.u32 %r32, %r32, %r33; // c16\n\
         \x20   and.b32 %r33, %r31, 3; shl.b32 %r33, %r33, 2;                           // in16_byte\n\
         \x20   and.b32 %r34, %r30, 1; shl.b32 %r34, %r34, 2;                           // (r4&1)*4 = 0 or 4\n\
         \x20   shl.b32 %r35, %r30, 11;                                                 // (r4*4)*512\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r_stg_c; add.u32 %r27, %r27, %r35; add.u32 %r27, %r27, %r33;\n\
         \x20   // 4 source row ptrs for j=0..3 (identical sw_c16 for pass=0 and pass=1 (+8192)!)\n\
         \x20   xor.b32 %r33, %r32, %r34; shl.b32 %r33, %r33, 4; add.u32 %r33, %r27, %r33;\n\
         \x20   add.u32 %r35, %r34, 1; xor.b32 %r35, %r32, %r35; shl.b32 %r35, %r35, 4; add.u32 %r35, %r27, %r35; add.u32 %r35, %r35, 512;\n\
         \x20   add.u32 %r40, %r34, 2; xor.b32 %r40, %r32, %r40; shl.b32 %r40, %r40, 4; add.u32 %r40, %r27, %r40; add.u32 %r40, %r40, 1024;\n\
         \x20   add.u32 %r41, %r34, 3; xor.b32 %r41, %r32, %r41; shl.b32 %r41, %r41, 4; add.u32 %r41, %r27, %r41; add.u32 %r41, %r41, 1536;\n\
         \x20   // Dest s_vt base for pass=0: smem + 65792 + (tw*32 + c4*4)*32 + ((c4&1)*16) + r4*4\n\
         \x20   shl.b32 %r32, %r29, 10; shl.b32 %r34, %r31, 7; add.u32 %r32, %r32, %r34;\n\
         \x20   and.b32 %r34, %r31, 1; shl.b32 %r34, %r34, 4; add.u32 %r32, %r32, %r34;\n\
         \x20   shl.b32 %r34, %r30, 2; add.u32 %r32, %r32, %r34;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, 65792; add.u32 %r27, %r27, %r32; // vt_p0\n\
         \x20   // Pass 0 (k = r4*4 + 0..3 -> c16 = 0)\n\
         \x20   ld.shared.u32 %r36, [%r33]; ld.shared.u32 %r37, [%r35];\n\
         \x20   ld.shared.u32 %r38, [%r40]; ld.shared.u32 %r39, [%r41];\n\
         \x20   prmt.b32 %r42, %r36, %r37, 0x5140; prmt.b32 %r43, %r38, %r39, 0x5140;\n\
         \x20   prmt.b32 %r30, %r36, %r37, 0x7362; prmt.b32 %r31, %r38, %r39, 0x7362;\n\
         \x20   prmt.b32 %r36, %r42, %r43, 0x5410; prmt.b32 %r37, %r42, %r43, 0x7632;\n\
         \x20   prmt.b32 %r38, %r30, %r31, 0x5410; prmt.b32 %r39, %r30, %r31, 0x7632;\n\
         \x20   st.shared.u32 [%r27 +  0], %r36; st.shared.u32 [%r27 + 32], %r37;\n\
         \x20   st.shared.u32 [%r27 + 64], %r38; st.shared.u32 [%r27 + 96], %r39;\n\
         \x20   // Pass 1 (k = 16 + r4*4 + 0..3 -> c16 = 1, vt_p1 = vt_p0 ^ 16)\n\
         \x20   ld.shared.u32 %r36, [%r33 + 8192]; ld.shared.u32 %r37, [%r35 + 8192];\n\
         \x20   ld.shared.u32 %r38, [%r40 + 8192]; ld.shared.u32 %r39, [%r41 + 8192];\n\
         \x20   xor.b32 %r27, %r27, 16;\n\
         \x20   prmt.b32 %r42, %r36, %r37, 0x5140; prmt.b32 %r43, %r38, %r39, 0x5140;\n\
         \x20   prmt.b32 %r30, %r36, %r37, 0x7362; prmt.b32 %r31, %r38, %r39, 0x7362;\n\
         \x20   prmt.b32 %r36, %r42, %r43, 0x5410; prmt.b32 %r37, %r42, %r43, 0x7632;\n\
         \x20   prmt.b32 %r38, %r30, %r31, 0x5410; prmt.b32 %r39, %r30, %r31, 0x7632;\n\
         \x20   st.shared.u32 [%r27 +  0], %r36; st.shared.u32 [%r27 + 32], %r37;\n\
         \x20   st.shared.u32 [%r27 + 64], %r38; st.shared.u32 [%r27 + 96], %r39;\n\
         \x20   bar.sync 0;\n",
    );
    out.push_str(
        "    // Wave J-C2 (Lean 4 Spark Theorem 22.2): 4-warp head-partitioned softmax (0 spills!)\n\
         \x20   // Warp w (0..3) owns heads {w*2, w*2+1, w*2+8, w*2+9}; 8 lanes/head x 4 keys/lane -> 5 ex2/lane!\n\
         \x20   shr.u32 %r40, %r23, 7;                                    // wg (0..3)\n\
         \x20   shr.u32 %r29, %r6,  3;                                    // h_idx (0..3)\n\
         \x20   and.b32 %r30, %r29, 1;                                    // h_lo_bit (0..1)\n\
         \x20   shr.u32 %r31, %r29, 1;                                    // row_hi (0..1)\n\
         \x20   shl.b32 %r32, %r24, 1; add.u32 %r32, %r32, %r30;          // g_src = w*2 + (h_idx&1)\n\
         \x20   shl.b32 %r33, %r31, 3; add.u32 %r33, %r32, %r33;          // h_in_16 (0..15)\n\
         \x20   shr.u32 %r34, %r6,  2; and.b32 %r34, %r34, 1;             // half (0: k=0..15, 1: k=16..31)\n\
         \x20   shl.b32 %r35, %r32, 2; add.u32 %r35, %r35, %r26;          // src_lane = g_src*4 + t\n\
         \x20   shl.b32 %r35, %r35, 6;\n\
         \x20   shl.b32 %r36, %r40, 13; add.u32 %r35, %r35, %r36;\n\
         \x20   shl.b32 %r36, %r34,  5; add.u32 %r35, %r35, %r36;\n\
         \x20   shl.b32 %r36, %r31,  3; add.u32 %r35, %r35, %r36;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 33024; add.u32 %r28, %r28, %r35;\n\
         \x20   ld.shared.v2.f32 {%d0, %d1}, [%r28 +    0];\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 2048]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 4096]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 6144]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%d2, %d3}, [%r28 +   16];\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 2064]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 4112]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 6160]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   shl.b32 %r27, %r34, 4; shl.b32 %r35, %r26, 1; add.u32 %r27, %r27, %r35; // k0 = half*16 + 2*t\n\
         \x20   setp.eq.u32 %p0, %r_stg_c, 0; selp.u32 %r35, 0, 128, %p0;\n\
         \x20   shl.b32 %r36, %r27, 2; add.u32 %r36, %r36, %r35;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 32768; add.u32 %r28, %r28, %r36;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 +  0]; mul.f32 %d0, %d0, %f0; mul.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 32]; mul.f32 %d2, %d2, %f0; mul.f32 %d3, %d3, %f1;\n\
         \x20   shr.u32 %r36, %r_vm_c, %r27;\n\
         \x20   and.b32 %r37, %r36,   1; setp.ne.u32 %p4, %r37, 0;\n\
         \x20   and.b32 %r37, %r36,   2; setp.ne.u32 %p5, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 256; setp.ne.u32 %p6, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 512; setp.ne.u32 %p7, %r37, 0;\n\
         \x20   @!%p4 mov.f32 %d0, 0fFF7FFFFF;\n\
         \x20   @!%p5 mov.f32 %d1, 0fFF7FFFFF;\n\
         \x20   @!%p6 mov.f32 %d2, 0fFF7FFFFF;\n\
         \x20   @!%p7 mov.f32 %d3, 0fFF7FFFFF;\n\
         \x20   max.f32 %f0, %d0, %d1; max.f32 %f1, %d2, %d3; max.f32 %mn0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 4, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shl.b32 %r38, %r40, 6; shl.b32 %r39, %r33, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r39, smem; add.u32 %r39, %r39, 84736; add.u32 %r39, %r39, %r38;\n\
         \x20   ld.shared.f32 %mc0, [%r39];\n\
         \x20   max.f32 %mn0, %mc0, %mn0;\n\
         \x20   sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;\n\
         \x20   sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;\n\
         \x20   sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;\n\
         \x20   sub.f32 %d2, %d2, %mn0; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p6 mov.f32 %d2, 0.0;\n\
         \x20   sub.f32 %d3, %d3, %mn0; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p7 mov.f32 %d3, 0.0;\n\
         \x20   add.f32 %f0, %d0, %d1; add.f32 %f1, %d2, %d3; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   and.b32 %r37, %r6, 7; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   @!%p0 bra L_MK64_MCLC_SKIP;\n\
         \x20   ld.shared.f32 %lc0, [%r39 + 256];\n\
         \x20   fma.rn.f32 %lc0, %lc0, %al0, %f0;\n\
         \x20   st.shared.f32 [%r39 +   0], %mn0;\n\
         \x20   st.shared.f32 [%r39 + 256], %lc0;\n\
         L_MK64_MCLC_SKIP:\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 +  0]; mul.f32 %d0, %d0, %f0; mul.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 32]; mul.f32 %d2, %d2, %f0; mul.f32 %d3, %d3, %f1;\n\
         \x20   max.f32 %f0, %d0, %d1; max.f32 %f1, %d2, %d3; max.f32 %psc0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 1, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 2, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 4, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   mul.f32 %psc0, %psc0, 0f3b800000; max.f32 %psc0, %psc0, 0f358637bd; rcp.approx.ftz.f32 %mn0, %psc0;\n\
         \x20   mul.f32 %d0, %d0, %mn0; mul.f32 %d1, %d1, %mn0;\n\
         \x20   mul.f32 %d2, %d2, %mn0; mul.f32 %d3, %d3, %mn0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0, %d1, %d0; cvt.rn.satfinite.e4m3x2.f32 %eb1, %d3, %d2;\n\
         \x20   mov.b32 %r35, {%eb0, %eb1};\n\
         \x20   shfl.sync.bfly.b32 %r36, %r35, 1, 0x1f, 0xffffffff;\n\
         \x20   and.b32 %r37, %r26, 1; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   selp.u32 %r38, %r35, %r36, %p0; selp.u32 %r39, %r36, %r35, %p0;\n\
         \x20   selp.u32 %r28, 0x5410, 0x7632, %p0;\n\
         \x20   prmt.b32 %r35, %r38, %r39, %r28;\n\
         \x20   shr.u32 %r36, %r33, 2; and.b32 %r36, %r36, 1; xor.b32 %r36, %r34, %r36; shl.b32 %r36, %r36, 4;\n\
         \x20   shl.b32 %r38, %r37, 3; and.b32 %r39, %r26, 2; shl.b32 %r39, %r39, 1; or.b32 %r38, %r38, %r39;\n\
         \x20   shl.b32 %r39, %r40, 9; shl.b32 %r28, %r33, 5; add.u32 %r39, %r39, %r28;\n\
         \x20   add.u32 %r39, %r39, %r36; add.u32 %r39, %r39, %r38;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 82176; add.u32 %r28, %r28, %r39;\n\
         \x20   st.shared.u32 [%r28], %r35;\n\
         \x20   and.b32 %r37, %r6, 7; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   @!%p0 bra L_MK64_SM_SKIP;\n\
         \x20   shl.b32 %r38, %r40, 7; shl.b32 %r39, %r33, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 84224; add.u32 %r28, %r28, %r38;\n\
         \x20   st.shared.f32 [%r28 +  0], %al0;\n\
         \x20   st.shared.f32 [%r28 + 64], %psc0;\n\
         L_MK64_SM_SKIP:
             bar.sync 0;
             shr.u32 %r29, %r6, 3; and.b32 %r30, %r6, 7;
             and.b32 %r31, %r29, 1; shl.b32 %r31, %r31, 3; add.u32 %r31, %r31, %r30;
             shr.u32 %r32, %r29, 1;
             shr.u32 %r33, %r31, 2; and.b32 %r33, %r33, 1; xor.b32 %r32, %r32, %r33; shl.b32 %r32, %r32, 4;
             shl.b32 %r33, %r40, 9; shl.b32 %r34, %r31, 5; add.u32 %r33, %r33, %r34; add.u32 %r33, %r33, %r32;
             mov.u32 %r28, smem; add.u32 %r28, %r28, 82176; add.u32 %r28, %r28, %r33;
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%pa0, %pa1, %pa2, %pa3}, [%r28];
             shr.u32 %r25, %r6, 2;
             shl.b32 %r33, %r40, 7; shl.b32 %r34, %r25, 2; add.u32 %r33, %r33, %r34;
             mov.u32 %r28, smem; add.u32 %r28, %r28, 84224; add.u32 %r28, %r28, %r33;
             ld.shared.f32 %al0,  [%r28 +  0];
             ld.shared.f32 %al1,  [%r28 + 32];
             ld.shared.f32 %psc0, [%r28 + 64];
             ld.shared.f32 %psc1, [%r28 + 96];
             setp.eq.f32 %p8, %al0, 1.0; setp.eq.f32 %p9, %al1, 1.0; and.pred %p8, %p8, %p9;
             vote.sync.all.pred %p10, %p8, 0xffffffff;
             @%p10 bra L_MK64_PV;
",
    );
    for j in 0..16u32 {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a}, %o{a}, %al0; mul.f32 %o{b}, %o{b}, %al0; mul.f32 %o{c}, %o{c}, %al1; mul.f32 %o{d}, %o{d}, %al1;",
            a = o0, b = o0 + 1, c = o0 + 2, d = o0 + 3,
        );
    }
    out.push_str(
        "L_MK64_PV:\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   // Wave J-B4: 8x ldmatrix.x4 PV from 1-bit XOR-swizzled s_vt[65792..82176) (0 bank conflicts, 0 shfl, 0 spills!)\n\
         \x20   mov.u32 %r29, %tid.x;\n\
         \x20   and.b32 %r30, %r29, 7;\n\
         \x20   shr.u32 %r33, %r29, 5; and.b32 %r33, %r33, 3; shl.b32 %r33, %r33, 12;\n\
         \x20   and.b32 %r29, %r29, 31; shr.u32 %r29, %r29, 3;\n\
         \x20   and.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 2; add.u32 %r31, %r31, %r30;\n\
         \x20   and.b32 %r32, %r29, 1; shr.u32 %r29, %r31, 2; and.b32 %r29, %r29, 1;\n\
         \x20   xor.b32 %r32, %r32, %r29; shl.b32 %r32, %r32, 4;\n\
         \x20   shl.b32 %r31, %r31, 5; add.u32 %r31, %r31, %r33; add.u32 %r31, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, 65792; add.u32 %r27, %r27, %r31;\n",
    );
    // Wave J-E4 (Lean 4 Spark Theorem 24.3): 2-bank dual-MMA PV (`%d0..3, %e0..3`) with per-tile
    // `bar.warp.sync` scheduler fence (prevents ptxas cross-tile ldmatrix hoisting -> <=128 regs, 0 spills, 0-ULP exact!).
    for j in 0..8u32 {
        let a0 = j * 8;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let b0 = a0 + 4;
        let b1 = a0 + 5;
        let b2 = a0 + 6;
        let b3 = a0 + 7;
        let off = j * 512;
        let wsync = if j > 0 { "    bar.warp.sync 0xffffffff;\n" } else { "" };
        let _ = write!(
            out,
            "{wsync}    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r27 + {off}];\n\
             \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
             \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%d0,%d1,%d2,%d3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb0,%mb1}}, {{%d0,%d1,%d2,%d3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%e0,%e1,%e2,%e3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb2,%mb3}}, {{%e0,%e1,%e2,%e3}};\n\
             \x20   fma.rn.f32 %o{a0},%d0,%psc0,%o{a0}; fma.rn.f32 %o{a1},%d1,%psc0,%o{a1}; fma.rn.f32 %o{a2},%d2,%psc1,%o{a2}; fma.rn.f32 %o{a3},%d3,%psc1,%o{a3};\n\
             \x20   fma.rn.f32 %o{b0},%e0,%psc0,%o{b0}; fma.rn.f32 %o{b1},%e1,%psc0,%o{b1}; fma.rn.f32 %o{b2},%e2,%psc1,%o{b2}; fma.rn.f32 %o{b3},%e3,%psc1,%o{b3};\n"
        );
    }
    out.push_str(
        "L_MK64_NEXT:\n\
         \x20   add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   setp.ge.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_MK64_STORE;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   xor.b32 %r_stg_c, %r_stg_c, 16384;\n\
         \x20   mov.u32 %r_vm_c, %r_vm_n;\n\
         \x20   add.u32 %r42, %r_tcur, 1;\n\
         \x20   setp.lt.u32 %p0, %r42, %r_ttot;\n\
         \x20   @!%p0 bra L_MK64_LOOP;\n\
         \x20   xor.b32 %r43, %r_stg_c, 16384;\n",
    );
    emit_mqa_kv8_64h_issue_tile(out, "LP", "%r42", "%r43", "%r_vm_n");
    out.push_str(
        "    bra L_MK64_LOOP;\n\
         \n\
         L_MK64_STORE:\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \x20   shl.b32 %r38, %r41, 6; shl.b32 %r39, %r25, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 84992; add.u32 %r28, %r28, %r38;\n\
         \x20   ld.shared.f32 %lc0, [%r28 +  0];\n\
         \x20   ld.shared.f32 %lc1, [%r28 + 32];\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a0}, %o{a0}, %al0; mul.f32 %o{a1}, %o{a1}, %al0; mul.f32 %o{a2}, %o{a2}, %al1; mul.f32 %o{a3}, %o{a3}, %al1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ld.param.u64 %rd11, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd12, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd11, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_MK64_ROPE_DONE;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd10, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd10, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd10];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd11, %rd11, %rd10; add.u64 %rd12, %rd12, %rd10;\n",
    );
    for j in 0..8u32 {
        let a = 32 + j * 4;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd11 + {off}]; ld.global.nc.f32 %f1, [%rd12 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4, %o{a0}, %f0; fma.rn.f32 %f4, %o{a1}, %f1, %f4; mul.f32 %f5, %o{a1}, %f0; fma.rn.f32 %f5, %o{a0}, %f2, %f5; mov.f32 %o{a0}, %f4; mov.f32 %o{a1}, %f5;\n\
             \x20   mul.f32 %f4, %o{a2}, %f0; fma.rn.f32 %f4, %o{a3}, %f1, %f4; mul.f32 %f5, %o{a3}, %f0; fma.rn.f32 %f5, %o{a2}, %f2, %f5; mov.f32 %o{a2}, %f4; mov.f32 %o{a3}, %f5;\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "L_MK64_ROPE_DONE:\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd14, [p_woa_suh];\n\
         \x20   setp.ne.u64 %p0, %rd14, 0;\n\
         \x20   @%p0 bra L_MK64_FUSED_WOA;\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;\n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;\n\
         \x20   shl.b32 %r19, %r24, 8; shl.b32 %r20, %r26, 2; add.u32 %r19, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;\n\
         \x20   add.u64 %rd8, %rd5, %rd6;\n\
         \x20   add.u64 %rd9, %rd8, 8192;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let off = j * 16;
        let _ = writeln!(
            out,
            "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.global.b32 [%rd8 + {off}], %mb0;\n\
             \x20   cvt.rn.f16x2.f32 %mb1, %o{a3}, %o{a2}; st.global.b32 [%rd9 + {off}], %mb1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ret;\n\
         \n\
         L_MK64_FUSED_WOA:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.param.u64 %rd15, [p_woa_sc];\n\
         \x20   ld.param.u32 %r10,  [p_woa_cm];\n\
         \x20   ld.param.u32 %r11,  [p_woa_tok_off];\n\
         \x20   add.u32 %r11, %r11, %r15;\n\
         \x20   mov.u32 %r_lane, %r6;\n\
         \x20   shl.b32 %r30, %r41, 13; shl.b32 %r31, %r24, 11; add.u32 %r30, %r30, %r31;\n\
         \x20   mov.u32 %r32, smem; add.u32 %r33, %r32, %r30;\n\
         \x20   shl.b32 %r34, %r25, 8; shl.b32 %r35, %r26, 2; add.u32 %r34, %r34, %r35;\n\
         \x20   add.u32 %r34, %r33, %r34;\n\
         \x20   shl.b32 %r35, %r6, 3; add.u32 %r35, %r33, %r35;\n",
    );
    for pass in 0..2u32 {
        let ptag = if pass == 0 { "P0" } else { "P1" };
        let red_off = pass * 16;
        for j in 0..16u32 {
            let a = j * 4 + pass * 2;
            let off = j * 16;
            let _ = writeln!(
                out,
                "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.shared.b32 [%r34 + {off}], %mb0;",
                a0 = a,
                a1 = a + 1,
            );
        }
        let _ = write!(
            out,
            "    bar.warp.sync 0xffffffff;\n\
             \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; shl.b32 %r30, %r41, 1; add.u32 %r5, %r5, %r30;\n\
             \x20   add.u32 %r5, %r5, {pass};\n\
             \x20   mad.lo.u32 %r16, %r5, %r10, %r11;\n\
             \x20   shl.b32 %r19, %r24, 7; shl.b32 %r20, %r6, 2; add.u32 %r19, %r19, %r20;\n\
             \x20   shl.b32 %r21, %r5, 12; add.u32 %r21, %r21, %r19;\n\
             \x20   cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd14, %rd6;\n\
             \x20   mov.u32 %r22, %r35;\n\
             \x20   mov.f32 %mn0, 0.0;\n\
             \x20   mov.u32 %r27, 0;\n\
             L_MK64_{ptag}_L1:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r28, %r29}}, [%rd6];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f4, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f5, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f6, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f7, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;\n\
             {had}\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1, %f0; cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n\
             \x20   st.shared.v2.u32 [%r22], {{%mb0, %mb1}};\n\
             \x20   abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;\n\
             \x20   max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %mn0, %mn0, %f0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd6, %rd6, 1024;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_MK64_{ptag}_L1;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0, 16, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  8, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  4, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mov.u32 %r30, smem; add.u32 %r30, %r30, 33024; shl.b32 %r31, %r41, 12; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, {red_off};\n\
             \x20   shl.b32 %r31, %r24, 2; add.u32 %r31, %r30, %r31;\n\
             \x20   setp.eq.u32 %p1, %r6, 0; @%p1 st.shared.f32 [%r31], %mn0;\n",
            had = HAD128_INLINE_PTX,
        );
        emit_wg4_bar(out, &format!("L_MK64_{ptag}_BW"));
        let _ = write!(
            out,
            "    ld.shared.f32 %mn0, [%r30 +  0]; ld.shared.f32 %f0, [%r30 +  4]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 +  8]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 + 12]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mul.f32 %mn1, %mn0, 0f3b800000; max.f32 %mn1, %mn1, 0f358637bd;\n\
             \x20   rcp.approx.ftz.f32 %al0, %mn1;\n\
             \x20   mul.f32 %f0, %mn1, 0f3C800000;\n\
             \x20   setp.eq.u32 %p1, %r42, 0;\n\
             \x20   cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd15, %rd8;\n\
             \x20   @%p1 st.global.f32 [%rd8], %f0;\n\
             \x20   cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 12; cvt.u64.u32 %rd8, %r19;\n\
             \x20   add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd5, %rd7;\n\
             \x20   mov.u32 %r22, %r35;\n\
             \x20   mov.u32 %r27, 0;\n\
             L_MK64_{ptag}_L2:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %al0; mul.f32 %f1, %f1, %al0; mul.f32 %f2, %f2, %al0; mul.f32 %f3, %f3, %al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %eb1, %f3, %f2;\n\
             \x20   mov.b32 %mb0, {{%eb0, %eb1}};\n\
             \x20   st.global.u32 [%rd7], %mb0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd7, %rd7, 512;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_MK64_{ptag}_L2;\n"
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_mqa_kv8_32h_fast_issue_tile(out: &mut String, tag: &str, t_reg: &str, vm_reg: &str) {
    // Wave K-F1 (Lean 4 Spark Theorem 51.1): 256-thr (8-warp) single-stage 3-bit XOR-swizzled
    // s_k[32][512 B] at smem[0..16384) + s_ksc[32 f32] at smem[49152..49280).
    // Each warp k0 in 0..7 loads 4 rows k0 + {0, 8, 16, 24}: ((k0 + 8*j) & 7) == (k0 & 7) -> identical swizzle!
    let _ = write!(
        out,
        "    mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r29, %r23, 5;          // k0 = warp 0..7\n\
         \x20   and.b32 %r30, %r23, 31;         // c16 = lane 0..31\n\
         \x20   setp.eq.u32 %p_l0, %r30, 0;\n\
         \x20   shl.b32 %r31, %r30, 4; cvt.u64.u32 %rd11, %r31; // c16 * 16 (global byte off)\n\
         \x20   and.b32 %r32, %r29, 7; xor.b32 %r32, %r30, %r32; shl.b32 %r32, %r32, 4; // sw_c16 * 16\n\
         \x20   shl.b32 %r31, %r29, 9; add.u32 %r32, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r32;\n\
         \x20   shl.b32 %r31, %r29, 2;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 49152; add.u32 %r28, %r28, %r31;\n\
         \x20   setp.lt.u32 %p1, {t_reg}, %r_twin;\n\
         \x20   @!%p1 bra L_MK32F_{tag}_C;\n\
         \x20   ld.param.u64 %rd12, [p_ring_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_ring_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_ring_size]; sub.u32 %r33, %r33, 1;\n\
         \x20   shl.b32 %r34, {t_reg}, 5; add.u32 %r34, %r0, %r34;\n\
         \x20   sub.u32 %r35, %r1, %r34; min.u32 %r35, %r35, 32;\n\
         \x20   mov.u32 %r36, 1; shl.b32 %r36, %r36, %r35; sub.u32 %r36, %r36, 1;\n\
         \x20   setp.ge.u32 %p2, %r35, 32; selp.u32 {vm_reg}, 0xFFFFFFFF, %r36, %p2;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 8;
        let sm_off = j * 4096;
        let sc_off = j * 32;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add}; setp.lt.u32 %p2, %r36, %r35;\n\
             \x20   selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2;\n\
             \x20   add.u32 %r39, %r34, %r36; and.b32 %r39, %r39, %r33;\n\
             \x20   cvt.u64.u32 %rd10, %r39; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r27 + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r28 + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         \x20   bra L_MK32F_{tag}_D;\n\
         L_MK32F_{tag}_C:\n\
         \x20   ld.param.u64 %rd12, [p_comp_kv8];\n\
         \x20   ld.param.u64 %rd13, [p_comp_ksc];\n\
         \x20   ld.param.u32 %r33,  [p_idx_stride_elems];\n\
         \x20   sub.u32 %r34, {t_reg}, %r_twin; shl.b32 %r34, %r34, 5;\n\
         \x20   add.u32 %r35, %r34, %r30;\n\
         \x20   setp.lt.u32 %p2, %r35, %r3;\n\
         \x20   setp.eq.u32 %p3, %r33, 0;\n\
         \x20   @!%p3 bra L_MK32F_{tag}_CI;\n\
         \x20   selp.s32 %si0, %r35, -1, %p2;\n\
         \x20   bra L_MK32F_{tag}_CV;\n\
         L_MK32F_{tag}_CI:\n\
         \x20   mov.s32 %si0, -1;\n\
         \x20   @!%p2 bra L_MK32F_{tag}_CV;\n\
         \x20   ld.param.u64 %rd14, [p_c_idx_base];\n\
         \x20   mov.u32 %r36, %ctaid.y;\n\
         \x20   mul.wide.u32 %rd10, %r36, %r33; cvt.u64.u32 %rd15, %r35; add.u64 %rd10, %rd10, %rd15;\n\
         \x20   shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd14, %rd10;\n\
         \x20   ld.global.nc.s32 %si0, [%rd10];\n\
         L_MK32F_{tag}_CV:\n\
         \x20   setp.ge.s32 %p2, %si0, 0;\n\
         \x20   vote.sync.ballot.b32 {vm_reg}, %p2, 0xffffffff;\n"
    );
    for j in 0..4u32 {
        let k_add = j * 8;
        let sm_off = j * 4096;
        let sc_off = j * 32;
        let _ = write!(
            out,
            "    add.u32 %r36, %r29, {k_add};\n\
             \x20   shfl.sync.idx.b32 %si1, %si0, %r36, 0x1f, 0xffffffff;\n\
             \x20   setp.ge.s32 %p2, %si1, 0; selp.u32 %r37, 16, 0, %p2; selp.u32 %r38, 4, 0, %p2; selp.s32 %si1, %si1, 0, %p2;\n\
             \x20   cvt.u64.s32 %rd10, %si1; shl.b64 %rd14, %rd10, 9; add.u64 %rd14, %rd14, %rd11; add.u64 %rd14, %rd12, %rd14;\n\
             \x20   cp.async.cg.shared.global [%r27 + {sm_off}], [%rd14], 16, %r37;\n\
             \x20   shl.b64 %rd15, %rd10, 2; add.u64 %rd15, %rd13, %rd15;\n\
             \x20   @%p_l0 cp.async.ca.shared.global [%r28 + {sc_off}], [%rd15], 4, %r38;\n"
        );
    }
    let _ = write!(
        out,
        "    cp.async.commit_group;\n\
         L_MK32F_{tag}_D:\n"
    );
}

/// Wave K-F1 (Lean 4 Spark Theorem 51.1): `dsv41_mqa_prefill_e4m3_32h_kv8_fast`!
/// - `256` threads (`2` wg x `4` warps, `.maxntid 256, 1, 1`, `<= 128` regs = `0` spills), `32` heads/CTA.
/// - `49,536 B` dynamic SMEM (`<= 49 KiB` -> GUARANTEED `2 CTAs/SM = 16 warps/SM` on GB10 `sm_121`!).
/// - Overlaps `cp.async(t+1)` into dead `s_k[0..16384)` + `s_ksc[49152..49280)` DURING PV on `s_vt[16384..32768)`!
/// - `ldmatrix.x4` QK + zero-shfl `s_vt` PV + 4-warp head-partitioned softmax + fused `wo_a` E4M3 (`o_groups = 4`).
/// Grid = (`num_heads / 32`, `batch_m`, 1), Block = (`256`, 1, 1), Dynamic SMEM = `49,536 B`.
fn emit_mqa_prefill_e4m3_32h_kv8_fast(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mqa_prefill_e4m3_32h_kv8_fast(
    .param .u64 p_q_f16,
    .param .u64 p_ring_kv8,
    .param .u64 p_ring_ksc,
    .param .u64 p_comp_kv8,
    .param .u64 p_comp_ksc,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off,
    .param .u64 p_woa_suh,
    .param .u64 p_woa_sc,
    .param .u32 p_woa_cm,
    .param .u32 p_woa_tok_off
)
.maxntid 256, 1, 1
{
    .reg .pred %p<12>, %p_l0, %p_neg;
    .reg .s32 %si<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .b16 %eb<2>;
    .reg .u32 %r<44>, %r_lane, %r_tmp;
    .reg .u32 %r_twin, %r_ttot, %r_tcur, %r_vm_c, %r_vm_n;
    .reg .u64 %rd<16>;
    .reg .b32 %qa<16>, %mb<4>, %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>, %e<4>, %g<4>, %h<4>, %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1;
    .reg .f32 %qsc0, %qsc1, %psc0, %psc1;

    ld.param.u64 %rd0,  [p_q_f16];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd12, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd12, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd12];

    mov.u32 %r23, %tid.x;
    shr.u32 %r40, %r23, 7;          // wg 0..1
    and.b32 %r41, %r23, 127;
    shr.u32 %r24, %r41, 5;          // w 0..3
    and.b32 %r6,  %r23, 31;         // lane 0..31
    shr.u32 %r25, %r6, 2;           // g 0..7
    and.b32 %r26, %r6, 3;           // t 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;
    shl.b32 %r30, %r40, 4; or.b32 %r5, %r5, %r30;
    mov.u32 %r15, %ctaid.y;

    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MK32F_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MK32F_NCOMP;
L_MK32F_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MK32F_NCOMP:
    setp.ne.u64 %p6, %rd12, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MK32F_NCOMP_IMM;
    shl.b32 %r19, %r15, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd10, %r19; add.u64 %rd10, %rd12, %rd10;
    ld.global.nc.u32 %r3, [%rd10];
    bra L_MK32F_NCOMP_DONE;
L_MK32F_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd10, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3; shl.b32 %r16, %r16, 4;
    shr.u64 %rd10, %rd10, %r16; cvt.u32.u64 %r3, %rd10; and.b32 %r3, %r3, 0xFFFF;
L_MK32F_NCOMP_DONE:

    add.u32 %r28, %r5, %r25;
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;
    shl.b32 %r19, %r24, 8;
    shl.b32 %r20, %r26, 3;
    add.u32 %r21, %r19, %r20;
    cvt.u64.u32 %rd7, %r21; add.u64 %rd7, %rd6, %rd7; add.u64 %rd7, %rd0, %rd7;
    add.u64 %rd9, %rd7, 8192;
    mov.f32 %qsc0, 0.0; mov.f32 %qsc1, 0.0;
"#,
    );
    for ki in 0..4u32 {
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc0,%qsc0,%f0;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f4,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f5,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f6,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f7,%hf3;\n\
             \x20   abs.f32 %f0,%f0; abs.f32 %f1,%f1; abs.f32 %f2,%f2; abs.f32 %f3,%f3; abs.f32 %f4,%f4; abs.f32 %f5,%f5; abs.f32 %f6,%f6; abs.f32 %f7,%f7;\n\
             \x20   max.f32 %f0,%f0,%f1; max.f32 %f2,%f2,%f3; max.f32 %f4,%f4,%f5; max.f32 %f6,%f6,%f7;\n\
             \x20   max.f32 %f0,%f0,%f2; max.f32 %f4,%f4,%f6; max.f32 %f0,%f0,%f4; max.f32 %qsc1,%qsc1,%f0;\n"
        );
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f0, %qsc0, 1, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc0, 2, 0x1f, 0xffffffff; max.f32 %qsc0, %qsc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 1, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %qsc1, 2, 0x1f, 0xffffffff; max.f32 %qsc1, %qsc1, %f0;\n\
         \x20   mul.f32 %qsc0, %qsc0, 0f3b800000; max.f32 %qsc0, %qsc0, 0f358637bd; rcp.approx.ftz.f32 %al0, %qsc0;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3b800000; max.f32 %qsc1, %qsc1, 0f358637bd; rcp.approx.ftz.f32 %al1, %qsc1;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let o0 = ki * 64;
        let o1 = o0 + 32;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al0; mul.f32 %f1,%f1,%al0; mul.f32 %f2,%f2,%al0; mul.f32 %f3,%f3,%al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a0}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o0}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al1; mul.f32 %f1,%f1,%al1; mul.f32 %f2,%f2,%al1; mul.f32 %f3,%f3,%al1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a1}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd7 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al0; mul.f32 %f1,%f1,%al0; mul.f32 %f2,%f2,%al0; mul.f32 %f3,%f3,%al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a2}, {{%eb0,%eb1}};\n\
             \x20   ld.global.nc.v2.u32 {{%r30,%r31}}, [%rd9 + {o1}];\n\
             \x20   mov.b32 {{%rs0,%rs1}}, %r30; mov.b32 {{%rs2,%rs3}}, %r31;\n\
             \x20   mov.b16 %hf0,%rs0; cvt.f32.f16 %f0,%hf0; mov.b16 %hf1,%rs1; cvt.f32.f16 %f1,%hf1;\n\
             \x20   mov.b16 %hf2,%rs2; cvt.f32.f16 %f2,%hf2; mov.b16 %hf3,%rs3; cvt.f32.f16 %f3,%hf3;\n\
             \x20   mul.f32 %f0,%f0,%al1; mul.f32 %f1,%f1,%al1; mul.f32 %f2,%f2,%al1; mul.f32 %f3,%f3,%al1;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0,%f1,%f0; cvt.rn.satfinite.e4m3x2.f32 %eb1,%f3,%f2; mov.b32 %qa{a3}, {{%eb0,%eb1}};\n"
        );
    }
    out.push_str(
        "    mul.f32 %qsc0, %qsc0, 0f3D3504F3;\n\
         \x20   mul.f32 %qsc1, %qsc1, 0f3D3504F3;\n\
         \x20   // Store per-head mc/lc in s_mc_lc[49280..49536) (mc +0, lc +128)\n\
         \x20   and.b32 %r30, %r6, 7; setp.eq.u32 %p0, %r30, 0;\n\
         \x20   @!%p0 bra L_MK32F_INIT_SKIP;\n\
         \x20   shr.u32 %r30, %r6, 3; and.b32 %r31, %r30, 1; shr.u32 %r32, %r30, 1; shl.b32 %r32, %r32, 3;\n\
         \x20   shl.b32 %r33, %r24, 1; add.u32 %r30, %r33, %r31; add.u32 %r30, %r30, %r32;\n\
         \x20   add.u32 %r31, %r5, %r30;\n\
         \x20   cvt.u64.u32 %rd10, %r31; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;\n\
         \x20   ld.global.nc.f32 %mc0, [%rd10];\n\
         \x20   shl.b32 %r32, %r40, 6; shl.b32 %r33, %r30, 2; add.u32 %r32, %r32, %r33;\n\
         \x20   mov.u32 %r31, smem; add.u32 %r31, %r31, 49280; add.u32 %r31, %r31, %r32;\n\
         \x20   st.shared.f32 [%r31 +   0], %mc0;\n\
         \x20   mov.f32 %lc0, 1.0;\n\
         \x20   st.shared.f32 [%r31 + 128], %lc0;\n\
         L_MK32F_INIT_SKIP:\n\
         \x20   bar.sync 0;\n",
    );
    for i in 0..64u32 {
        let _ = write!(out, "    mov.f32 %o{i}, 0.0;");
        if i % 4 == 3 {
            out.push('\n');
        }
    }
    out.push_str(
        "    setp.gt.u32 %p0, %r1, %r0;\n\
         \x20   sub.u32 %r30, %r1, %r0; selp.u32 %r30, %r30, 0, %p0;\n\
         \x20   add.u32 %r_twin, %r30, 31; shr.u32 %r_twin, %r_twin, 5;\n\
         \x20   add.u32 %r31, %r3, 31;     shr.u32 %r31, %r31, 5;\n\
         \x20   add.u32 %r_ttot, %r_twin, %r31;\n\
         \x20   setp.eq.u32 %p0, %r_ttot, 0;\n\
         \x20   @%p0 bra L_MK32F_STORE;\n\
         \x20   mov.u32 %r_tcur, 0;\n\
         \x20   mov.u32 %r_vm_n, 0;\n",
    );
    emit_mqa_kv8_32h_fast_issue_tile(out, "P0", "%r_tcur", "%r_vm_c");
    out.push_str(
        "L_MK32F_LOOP:\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   setp.eq.u32 %p0, %r_vm_c, 0;\n\
         \x20   @%p0 bra L_MK32F_SKIP_TILE;\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r40, %r23, 7; and.b32 %r41, %r23, 127; shr.u32 %r24, %r41, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   // 8x ldmatrix.x4 QK from 3-bit XOR-swizzled s_k[0..16384)\n\
         \x20   shr.u32 %r29, %r6, 3; and.b32 %r30, %r6, 7;\n\
         \x20   and.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 2; add.u32 %r31, %r31, %r30;\n\
         \x20   shl.b32 %r31, %r31, 9; shl.b32 %r32, %r24, 7; add.u32 %r31, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r31;\n\
         \x20   and.b32 %r29, %r29, 1; xor.b32 %r29, %r29, %r30; shl.b32 %r29, %r29, 4;\n\
         \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
         \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
         \x20   mov.f32 %g0,0.0; mov.f32 %g1,0.0; mov.f32 %g2,0.0; mov.f32 %g3,0.0;\n\
         \x20   mov.f32 %h0,0.0; mov.f32 %h1,0.0; mov.f32 %h2,0.0; mov.f32 %h3,0.0;\n",
    );
    for ki in 0..4u32 {
        let a0 = ki * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let xmask = ki << 5;
        let wsync = if ki == 2 { "    bar.warp.sync 0xffffffff;\n" } else { "" };
        let _ = write!(
            out,
            "{wsync}    xor.b32 %r30, %r29, {xmask}; add.u32 %r31, %r27, %r30;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r31 +    0];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%d0,%d1,%d2,%d3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%d0,%d1,%d2,%d3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%e0,%e1,%e2,%e3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb2,%mb3}}, {{%e0,%e1,%e2,%e3}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r31 + 8192];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%g0,%g1,%g2,%g3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb0,%mb1}}, {{%g0,%g1,%g2,%g3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%h0,%h1,%h2,%h3}}, {{%qa{a0},%qa{a1},%qa{a2},%qa{a3}}}, {{%mb2,%mb3}}, {{%h0,%h1,%h2,%h3}};\n"
        );
    }
    out.push_str(
        "    mul.f32 %d0,%d0,%qsc0; mul.f32 %d1,%d1,%qsc0; mul.f32 %d2,%d2,%qsc1; mul.f32 %d3,%d3,%qsc1;\n\
         \x20   mul.f32 %e0,%e0,%qsc0; mul.f32 %e1,%e1,%qsc0; mul.f32 %e2,%e2,%qsc1; mul.f32 %e3,%e3,%qsc1;\n\
         \x20   mul.f32 %g0,%g0,%qsc0; mul.f32 %g1,%g1,%qsc0; mul.f32 %g2,%g2,%qsc1; mul.f32 %g3,%g3,%qsc1;\n\
         \x20   mul.f32 %h0,%h0,%qsc0; mul.f32 %h1,%h1,%qsc0; mul.f32 %h2,%h2,%qsc1; mul.f32 %h3,%h3,%qsc1;\n\
         \x20   // Store into s_red[32768..49152) (16384 B for 2 wg)\n\
         \x20   shl.b32 %r29, %r40, 13; shl.b32 %r30, %r6, 6; add.u32 %r29, %r29, %r30;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 32768; add.u32 %r28, %r28, %r29;\n\
         \x20   shl.b32 %r30, %r24, 11; add.u32 %r29, %r28, %r30;\n\
         \x20   st.shared.v4.f32 [%r29 +  0], {%d0,%d1,%d2,%d3};\n\
         \x20   st.shared.v4.f32 [%r29 + 16], {%e0,%e1,%e2,%e3};\n\
         \x20   st.shared.v4.f32 [%r29 + 32], {%g0,%g1,%g2,%g3};\n\
         \x20   st.shared.v4.f32 [%r29 + 48], {%h0,%h1,%h2,%h3};\n\
         \x20   // Cooperative 256-thr zero-shfl 4x4 byte transpose s_k[0..16384) -> s_vt[16384..32768) (2 c-passes x 2 k-passes)\n\
         \x20   shr.u32 %r29, %r23, 5;          // tw = tid>>5 (0..7)\n\
         \x20   shr.u32 %r30, %r6,  3;          // r4 = lane>>3 (0..3)\n\
         \x20   and.b32 %r31, %r6,  7;          // c4 = lane&7  (0..7)\n\
         \x20   shl.b32 %r32, %r29, 1; shr.u32 %r33, %r31, 2; add.u32 %r32, %r32, %r33;\n\
         \x20   and.b32 %r33, %r31, 3; shl.b32 %r33, %r33, 2;\n\
         \x20   and.b32 %r34, %r30, 1; shl.b32 %r34, %r34, 2;\n\
         \x20   shl.b32 %r35, %r30, 11;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, %r35; add.u32 %r27, %r27, %r33;\n\
         \x20   xor.b32 %r33, %r32, %r34; shl.b32 %r33, %r33, 4; add.u32 %r33, %r27, %r33;\n\
         \x20   add.u32 %r35, %r34, 1; xor.b32 %r35, %r32, %r35; shl.b32 %r35, %r35, 4; add.u32 %r35, %r27, %r35; add.u32 %r35, %r35, 512;\n\
         \x20   add.u32 %r40, %r34, 2; xor.b32 %r40, %r32, %r40; shl.b32 %r40, %r40, 4; add.u32 %r40, %r27, %r40; add.u32 %r40, %r40, 1024;\n\
         \x20   add.u32 %r41, %r34, 3; xor.b32 %r41, %r32, %r41; shl.b32 %r41, %r41, 4; add.u32 %r41, %r27, %r41; add.u32 %r41, %r41, 1536;\n\
         \x20   shl.b32 %r32, %r29, 10; shl.b32 %r34, %r31, 7; add.u32 %r32, %r32, %r34;\n\
         \x20   and.b32 %r34, %r31, 1; shl.b32 %r34, %r34, 4; add.u32 %r32, %r32, %r34;\n\
         \x20   shl.b32 %r34, %r30, 2; add.u32 %r32, %r32, %r34;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, 16384; add.u32 %r27, %r27, %r32;\n",
    );
    for cpass in 0..2u32 {
        let src_add = cpass * 256;
        let dst_add = cpass * 8192;
        let src_p1 = 8192 + src_add;
        let _ = write!(
            out,
            "    ld.shared.u32 %r36, [%r33 + {src_add}]; ld.shared.u32 %r37, [%r35 + {src_add}];\n\
             \x20   ld.shared.u32 %r38, [%r40 + {src_add}]; ld.shared.u32 %r39, [%r41 + {src_add}];\n\
             \x20   prmt.b32 %r42, %r36, %r37, 0x5140; prmt.b32 %r43, %r38, %r39, 0x5140;\n\
             \x20   prmt.b32 %r30, %r36, %r37, 0x7362; prmt.b32 %r31, %r38, %r39, 0x7362;\n\
             \x20   prmt.b32 %r36, %r42, %r43, 0x5410; prmt.b32 %r37, %r42, %r43, 0x7632;\n\
             \x20   prmt.b32 %r38, %r30, %r31, 0x5410; prmt.b32 %r39, %r30, %r31, 0x7632;\n\
             \x20   st.shared.u32 [%r27 + {d0}], %r36; st.shared.u32 [%r27 + {d1}], %r37;\n\
             \x20   st.shared.u32 [%r27 + {d2}], %r38; st.shared.u32 [%r27 + {d3}], %r39;\n\
             \x20   ld.shared.u32 %r36, [%r33 + {src_p1}]; ld.shared.u32 %r37, [%r35 + {src_p1}];\n\
             \x20   ld.shared.u32 %r38, [%r40 + {src_p1}]; ld.shared.u32 %r39, [%r41 + {src_p1}];\n\
             \x20   xor.b32 %r27, %r27, 16;\n\
             \x20   prmt.b32 %r42, %r36, %r37, 0x5140; prmt.b32 %r43, %r38, %r39, 0x5140;\n\
             \x20   prmt.b32 %r30, %r36, %r37, 0x7362; prmt.b32 %r31, %r38, %r39, 0x7362;\n\
             \x20   prmt.b32 %r36, %r42, %r43, 0x5410; prmt.b32 %r37, %r42, %r43, 0x7632;\n\
             \x20   prmt.b32 %r38, %r30, %r31, 0x5410; prmt.b32 %r39, %r30, %r31, 0x7632;\n\
             \x20   st.shared.u32 [%r27 + {d0}], %r36; st.shared.u32 [%r27 + {d1}], %r37;\n\
             \x20   st.shared.u32 [%r27 + {d2}], %r38; st.shared.u32 [%r27 + {d3}], %r39;\n\
             \x20   xor.b32 %r27, %r27, 16;\n",
            d0 = dst_add,
            d1 = dst_add + 32,
            d2 = dst_add + 64,
            d3 = dst_add + 96,
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   // 4-warp head-partitioned softmax (s_red[32768..49152), s_ksc[49152..49280), s_mc_lc[49280..49536))\n\
         \x20   // Writes s_p[0..1024) and s_al_psc[1024..1280) inside now-dead s_k!\n\
         \x20   shr.u32 %r40, %r23, 7;\n\
         \x20   shr.u32 %r29, %r6,  3;\n\
         \x20   and.b32 %r30, %r29, 1;\n\
         \x20   shr.u32 %r31, %r29, 1;\n\
         \x20   shl.b32 %r32, %r24, 1; add.u32 %r32, %r32, %r30;\n\
         \x20   shl.b32 %r33, %r31, 3; add.u32 %r33, %r32, %r33;\n\
         \x20   shr.u32 %r34, %r6,  2; and.b32 %r34, %r34, 1;\n\
         \x20   shl.b32 %r35, %r32, 2; add.u32 %r35, %r35, %r26;\n\
         \x20   shl.b32 %r35, %r35, 6;\n\
         \x20   shl.b32 %r36, %r40, 13; add.u32 %r35, %r35, %r36;\n\
         \x20   shl.b32 %r36, %r34,  5; add.u32 %r35, %r35, %r36;\n\
         \x20   shl.b32 %r36, %r31,  3; add.u32 %r35, %r35, %r36;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 32768; add.u32 %r28, %r28, %r35;\n\
         \x20   ld.shared.v2.f32 {%d0, %d1}, [%r28 +    0];\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 2048]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 4096]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 6144]; add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%d2, %d3}, [%r28 +   16];\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 2064]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 4112]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 6160]; add.f32 %d2, %d2, %f0; add.f32 %d3, %d3, %f1;\n\
         \x20   shl.b32 %r27, %r34, 4; shl.b32 %r35, %r26, 1; add.u32 %r27, %r27, %r35;\n\
         \x20   shl.b32 %r36, %r27, 2;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 49152; add.u32 %r28, %r28, %r36;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 +  0]; mul.f32 %d0, %d0, %f0; mul.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 32]; mul.f32 %d2, %d2, %f0; mul.f32 %d3, %d3, %f1;\n\
         \x20   shr.u32 %r36, %r_vm_c, %r27;\n\
         \x20   and.b32 %r37, %r36,   1; setp.ne.u32 %p4, %r37, 0;\n\
         \x20   and.b32 %r37, %r36,   2; setp.ne.u32 %p5, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 256; setp.ne.u32 %p6, %r37, 0;\n\
         \x20   and.b32 %r37, %r36, 512; setp.ne.u32 %p7, %r37, 0;\n\
         \x20   @!%p4 mov.f32 %d0, 0fFF7FFFFF;\n\
         \x20   @!%p5 mov.f32 %d1, 0fFF7FFFFF;\n\
         \x20   @!%p6 mov.f32 %d2, 0fFF7FFFFF;\n\
         \x20   @!%p7 mov.f32 %d3, 0fFF7FFFFF;\n\
         \x20   max.f32 %f0, %d0, %d1; max.f32 %f1, %d2, %d3; max.f32 %mn0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %mn0, 4, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
         \x20   shl.b32 %r38, %r40, 6; shl.b32 %r39, %r33, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r39, smem; add.u32 %r39, %r39, 49280; add.u32 %r39, %r39, %r38;\n\
         \x20   ld.shared.f32 %mc0, [%r39];\n\
         \x20   max.f32 %mn0, %mc0, %mn0;\n\
         \x20   sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;\n\
         \x20   sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;\n\
         \x20   sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;\n\
         \x20   sub.f32 %d2, %d2, %mn0; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p6 mov.f32 %d2, 0.0;\n\
         \x20   sub.f32 %d3, %d3, %mn0; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p7 mov.f32 %d3, 0.0;\n\
         \x20   add.f32 %f0, %d0, %d1; add.f32 %f1, %d2, %d3; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f1, %f0, 4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;\n\
         \x20   and.b32 %r37, %r6, 7; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   @!%p0 bra L_MK32F_MCLC_SKIP;\n\
         \x20   ld.shared.f32 %lc0, [%r39 + 128];\n\
         \x20   fma.rn.f32 %lc0, %lc0, %al0, %f0;\n\
         \x20   st.shared.f32 [%r39 +   0], %mn0;\n\
         \x20   st.shared.f32 [%r39 + 128], %lc0;\n\
         L_MK32F_MCLC_SKIP:\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 +  0]; mul.f32 %d0, %d0, %f0; mul.f32 %d1, %d1, %f1;\n\
         \x20   ld.shared.v2.f32 {%f0, %f1}, [%r28 + 32]; mul.f32 %d2, %d2, %f0; mul.f32 %d3, %d3, %f1;\n\
         \x20   max.f32 %f0, %d0, %d1; max.f32 %f1, %d2, %d3; max.f32 %psc0, %f0, %f1;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 1, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 2, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   shfl.sync.bfly.b32 %f0, %psc0, 4, 0x1f, 0xffffffff; max.f32 %psc0, %psc0, %f0;\n\
         \x20   mul.f32 %psc0, %psc0, 0f3b800000; max.f32 %psc0, %psc0, 0f358637bd; rcp.approx.ftz.f32 %mn0, %psc0;\n\
         \x20   mul.f32 %d0, %d0, %mn0; mul.f32 %d1, %d1, %mn0;\n\
         \x20   mul.f32 %d2, %d2, %mn0; mul.f32 %d3, %d3, %mn0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0, %d1, %d0; cvt.rn.satfinite.e4m3x2.f32 %eb1, %d3, %d2;\n\
         \x20   mov.b32 %r35, {%eb0, %eb1};\n\
         \x20   shfl.sync.bfly.b32 %r36, %r35, 1, 0x1f, 0xffffffff;\n\
         \x20   and.b32 %r37, %r26, 1; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   selp.u32 %r38, %r35, %r36, %p0; selp.u32 %r39, %r36, %r35, %p0;\n\
         \x20   selp.u32 %r28, 0x5410, 0x7632, %p0;\n\
         \x20   prmt.b32 %r35, %r38, %r39, %r28;\n\
         \x20   shr.u32 %r36, %r33, 2; and.b32 %r36, %r36, 1; xor.b32 %r36, %r34, %r36; shl.b32 %r36, %r36, 4;\n\
         \x20   shl.b32 %r38, %r37, 3; and.b32 %r39, %r26, 2; shl.b32 %r39, %r39, 1; or.b32 %r38, %r38, %r39;\n\
         \x20   shl.b32 %r39, %r40, 9; shl.b32 %r28, %r33, 5; add.u32 %r39, %r39, %r28;\n\
         \x20   add.u32 %r39, %r39, %r36; add.u32 %r39, %r39, %r38;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, %r39;\n\
         \x20   st.shared.u32 [%r28], %r35;\n\
         \x20   and.b32 %r37, %r6, 7; setp.eq.u32 %p0, %r37, 0;\n\
         \x20   @!%p0 bra L_MK32F_SM_SKIP;\n\
         \x20   shl.b32 %r38, %r40, 7; shl.b32 %r39, %r33, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 1024; add.u32 %r28, %r28, %r38;\n\
         \x20   st.shared.f32 [%r28 +  0], %al0;\n\
         \x20   st.shared.f32 [%r28 + 64], %psc0;\n\
         L_MK32F_SM_SKIP:\n\
         \x20   bar.sync 0;\n\
         \x20   shr.u32 %r29, %r6, 3; and.b32 %r30, %r6, 7;\n\
         \x20   and.b32 %r31, %r29, 1; shl.b32 %r31, %r31, 3; add.u32 %r31, %r31, %r30;\n\
         \x20   shr.u32 %r32, %r29, 1;\n\
         \x20   shr.u32 %r33, %r31, 2; and.b32 %r33, %r33, 1; xor.b32 %r32, %r32, %r33; shl.b32 %r32, %r32, 4;\n\
         \x20   shl.b32 %r33, %r40, 9; shl.b32 %r34, %r31, 5; add.u32 %r33, %r33, %r34; add.u32 %r33, %r33, %r32;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, %r33;\n\
         \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%pa0, %pa1, %pa2, %pa3}, [%r28];\n\
         \x20   shr.u32 %r25, %r6, 2;\n\
         \x20   shl.b32 %r33, %r40, 7; shl.b32 %r34, %r25, 2; add.u32 %r33, %r33, %r34;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 1024; add.u32 %r28, %r28, %r33;\n\
         \x20   ld.shared.f32 %al0,  [%r28 +  0];\n\
         \x20   ld.shared.f32 %al1,  [%r28 + 32];\n\
         \x20   ld.shared.f32 %psc0, [%r28 + 64];\n\
         \x20   ld.shared.f32 %psc1, [%r28 + 96];\n\
         \x20   bar.sync 0;\n\
         \x20   // s_k[0..16384) and s_ksc[49152..49280) are now 100% DEAD -> prefetch tile t+1 DURING PV!\n\
         \x20   add.u32 %r42, %r_tcur, 1;\n\
         \x20   setp.lt.u32 %p0, %r42, %r_ttot;\n\
         \x20   @!%p0 bra L_MK32F_RESCALE;\n",
    );
    emit_mqa_kv8_32h_fast_issue_tile(out, "LP", "%r42", "%r_vm_n");
    out.push_str(
        "L_MK32F_RESCALE:\n\
         \x20   setp.eq.f32 %p8, %al0, 1.0; setp.eq.f32 %p9, %al1, 1.0; and.pred %p8, %p8, %p9;\n\
         \x20   vote.sync.all.pred %p10, %p8, 0xffffffff;\n\
         \x20   @%p10 bra L_MK32F_PV;\n",
    );
    for j in 0..16u32 {
        let o0 = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a}, %o{a}, %al0; mul.f32 %o{b}, %o{b}, %al0; mul.f32 %o{c}, %o{c}, %al1; mul.f32 %o{d}, %o{d}, %al1;",
            a = o0, b = o0 + 1, c = o0 + 2, d = o0 + 3,
        );
    }
    out.push_str(
        "L_MK32F_PV:\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   // 8x ldmatrix.x4 PV from 1-bit XOR-swizzled s_vt[16384..32768) (overlapped with cp.async(t+1)!)\n\
         \x20   mov.u32 %r29, %tid.x;\n\
         \x20   and.b32 %r30, %r29, 7;\n\
         \x20   shr.u32 %r33, %r29, 5; and.b32 %r33, %r33, 3; shl.b32 %r33, %r33, 12;\n\
         \x20   and.b32 %r29, %r29, 31; shr.u32 %r29, %r29, 3;\n\
         \x20   and.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 2; add.u32 %r31, %r31, %r30;\n\
         \x20   and.b32 %r32, %r29, 1; shr.u32 %r29, %r31, 2; and.b32 %r29, %r29, 1;\n\
         \x20   xor.b32 %r32, %r32, %r29; shl.b32 %r32, %r32, 4;\n\
         \x20   shl.b32 %r31, %r31, 5; add.u32 %r31, %r31, %r33; add.u32 %r31, %r31, %r32;\n\
         \x20   mov.u32 %r27, smem; add.u32 %r27, %r27, 16384; add.u32 %r27, %r27, %r31;\n",
    );
    for j in 0..8u32 {
        let a0 = j * 8;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let b0 = a0 + 4;
        let b1 = a0 + 5;
        let b2 = a0 + 6;
        let b3 = a0 + 7;
        let off = j * 512;
        let wsync = if j > 0 { "    bar.warp.sync 0xffffffff;\n" } else { "" };
        let _ = write!(
            out,
            "{wsync}    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0,%mb1,%mb2,%mb3}}, [%r27 + {off}];\n\
             \x20   mov.f32 %d0,0.0; mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;\n\
             \x20   mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%d0,%d1,%d2,%d3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb0,%mb1}}, {{%d0,%d1,%d2,%d3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%e0,%e1,%e2,%e3}}, {{%pa0,%pa1,%pa2,%pa3}}, {{%mb2,%mb3}}, {{%e0,%e1,%e2,%e3}};\n\
             \x20   fma.rn.f32 %o{a0},%d0,%psc0,%o{a0}; fma.rn.f32 %o{a1},%d1,%psc0,%o{a1}; fma.rn.f32 %o{a2},%d2,%psc1,%o{a2}; fma.rn.f32 %o{a3},%d3,%psc1,%o{a3};\n\
             \x20   fma.rn.f32 %o{b0},%e0,%psc0,%o{b0}; fma.rn.f32 %o{b1},%e1,%psc0,%o{b1}; fma.rn.f32 %o{b2},%e2,%psc1,%o{b2}; fma.rn.f32 %o{b3},%e3,%psc1,%o{b3};\n"
        );
    }
    out.push_str(
        "    add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   mov.u32 %r_vm_c, %r_vm_n;\n\
         \x20   setp.lt.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_MK32F_LOOP;\n\
         \x20   bra L_MK32F_STORE;\n\
         \n\
         L_MK32F_SKIP_TILE:\n\
         \x20   add.u32 %r_tcur, %r_tcur, 1;\n\
         \x20   setp.ge.u32 %p0, %r_tcur, %r_ttot;\n\
         \x20   @%p0 bra L_MK32F_STORE;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mqa_kv8_32h_fast_issue_tile(out, "SK", "%r_tcur", "%r_vm_c");
    out.push_str(
        "    bra L_MK32F_LOOP;\n\
         \n\
         L_MK32F_STORE:\n\
         \x20   mov.u32 %r23, %tid.x;\n\
         \x20   shr.u32 %r41, %r23, 7; and.b32 %r42, %r23, 127; shr.u32 %r24, %r42, 5;\n\
         \x20   and.b32 %r6, %r23, 31; shr.u32 %r25, %r6, 2; and.b32 %r26, %r6, 3;\n\
         \x20   mov.u32 %r15, %ctaid.y;\n\
         \x20   shl.b32 %r38, %r41, 6; shl.b32 %r39, %r25, 2; add.u32 %r38, %r38, %r39;\n\
         \x20   mov.u32 %r28, smem; add.u32 %r28, %r28, 49408; add.u32 %r28, %r28, %r38;\n\
         \x20   ld.shared.f32 %lc0, [%r28 +  0];\n\
         \x20   ld.shared.f32 %lc1, [%r28 + 32];\n\
         \x20   rcp.approx.f32 %al0, %lc0;\n\
         \x20   rcp.approx.f32 %al1, %lc1;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let _ = writeln!(
            out,
            "    mul.f32 %o{a0}, %o{a0}, %al0; mul.f32 %o{a1}, %o{a1}, %al0; mul.f32 %o{a2}, %o{a2}, %al1; mul.f32 %o{a3}, %o{a3}, %al1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ld.param.u64 %rd11, [p_inv_cos];\n\
         \x20   ld.param.u64 %rd12, [p_inv_sin];\n\
         \x20   setp.eq.u32 %p6, %r24, 3;\n\
         \x20   setp.ne.u64 %p7, %rd11, 0;\n\
         \x20   and.pred %p6, %p6, %p7;\n\
         \x20   @!%p6 bra L_MK32F_ROPE_DONE;\n\
         \x20   ld.param.u32 %r10, [p_base_pos];\n\
         \x20   ld.param.u64 %rd10, [p_ubo];\n\
         \x20   setp.ne.u64 %p7, %rd10, 0;\n\
         \x20   @%p7 ld.global.nc.u32 %r10, [%rd10];\n\
         \x20   add.u32 %r19, %r10, %r15; shl.b32 %r19, %r19, 5; add.u32 %r19, %r19, %r26;\n\
         \x20   cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2;\n\
         \x20   add.u64 %rd11, %rd11, %rd10; add.u64 %rd12, %rd12, %rd10;\n",
    );
    for j in 0..8u32 {
        let a = 32 + j * 4;
        let off = j * 16;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %f0, [%rd11 + {off}]; ld.global.nc.f32 %f1, [%rd12 + {off}]; neg.f32 %f2, %f1;\n\
             \x20   mul.f32 %f4, %o{a0}, %f0; fma.rn.f32 %f4, %o{a1}, %f1, %f4; mul.f32 %f5, %o{a1}, %f0; fma.rn.f32 %f5, %o{a0}, %f2, %f5; mov.f32 %o{a0}, %f4; mov.f32 %o{a1}, %f5;\n\
             \x20   mul.f32 %f4, %o{a2}, %f0; fma.rn.f32 %f4, %o{a3}, %f1, %f4; mul.f32 %f5, %o{a3}, %f0; fma.rn.f32 %f5, %o{a2}, %f2, %f5; mov.f32 %o{a2}, %f4; mov.f32 %o{a3}, %f5;\n",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "L_MK32F_ROPE_DONE:\n\
         \x20   ld.param.u64 %rd5, [p_out];\n\
         \x20   ld.param.u64 %rd14, [p_woa_suh];\n\
         \x20   setp.ne.u64 %p0, %rd14, 0;\n\
         \x20   @%p0 bra L_MK32F_FUSED_WOA;\n\
         \x20   ld.param.u32 %r13, [p_num_heads];\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5; shl.b32 %r30, %r41, 4; or.b32 %r5, %r5, %r30;\n\
         \x20   add.u32 %r28, %r5, %r25;\n\
         \x20   mad.lo.u32 %r16, %r15, %r13, %r28;\n\
         \x20   cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 10;\n\
         \x20   shl.b32 %r19, %r24, 8; shl.b32 %r20, %r26, 2; add.u32 %r19, %r19, %r20;\n\
         \x20   cvt.u64.u32 %rd7, %r19; add.u64 %rd6, %rd6, %rd7;\n\
         \x20   add.u64 %rd8, %rd5, %rd6;\n\
         \x20   add.u64 %rd9, %rd8, 8192;\n",
    );
    for j in 0..16u32 {
        let a = j * 4;
        let off = j * 16;
        let _ = writeln!(
            out,
            "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.global.b32 [%rd8 + {off}], %mb0;\n\
             \x20   cvt.rn.f16x2.f32 %mb1, %o{a3}, %o{a2}; st.global.b32 [%rd9 + {off}], %mb1;",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
        );
    }
    out.push_str(
        "    ret;\n\
         \n\
         L_MK32F_FUSED_WOA:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.param.u64 %rd15, [p_woa_sc];\n\
         \x20   ld.param.u32 %r10,  [p_woa_cm];\n\
         \x20   ld.param.u32 %r11,  [p_woa_tok_off];\n\
         \x20   add.u32 %r11, %r11, %r15;\n\
         \x20   mov.u32 %r_lane, %r6;\n\
         \x20   shl.b32 %r30, %r41, 13; shl.b32 %r31, %r24, 11; add.u32 %r30, %r30, %r31;\n\
         \x20   mov.u32 %r32, smem; add.u32 %r33, %r32, %r30;\n\
         \x20   shl.b32 %r34, %r25, 8; shl.b32 %r35, %r26, 2; add.u32 %r34, %r34, %r35;\n\
         \x20   add.u32 %r34, %r33, %r34;\n\
         \x20   shl.b32 %r35, %r6, 3; add.u32 %r35, %r33, %r35;\n",
    );
    for pass in 0..2u32 {
        let ptag = if pass == 0 { "P0" } else { "P1" };
        let red_off = pass * 16;
        for j in 0..16u32 {
            let a = j * 4 + pass * 2;
            let off = j * 16;
            let _ = writeln!(
                out,
                "    cvt.rn.f16x2.f32 %mb0, %o{a1}, %o{a0}; st.shared.b32 [%r34 + {off}], %mb0;",
                a0 = a,
                a1 = a + 1,
            );
        }
        let _ = write!(
            out,
            "    bar.warp.sync 0xffffffff;\n\
             \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; shl.b32 %r30, %r41, 1; add.u32 %r5, %r5, %r30;\n\
             \x20   add.u32 %r5, %r5, {pass};\n\
             \x20   mad.lo.u32 %r16, %r5, %r10, %r11;\n\
             \x20   shl.b32 %r19, %r24, 7; shl.b32 %r20, %r6, 2; add.u32 %r19, %r19, %r20;\n\
             \x20   shl.b32 %r21, %r5, 12; add.u32 %r21, %r21, %r19;\n\
             \x20   cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd14, %rd6;\n\
             \x20   mov.u32 %r22, %r35;\n\
             \x20   mov.f32 %mn0, 0.0;\n\
             \x20   mov.u32 %r27, 0;\n\
             L_MK32F_{ptag}_L1:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   ld.global.nc.v2.u32 {{%r28, %r29}}, [%rd6];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f4, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f5, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f6, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f7, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5; mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;\n\
             {had}\
             \x20   cvt.rn.f16x2.f32 %mb0, %f1, %f0; cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n\
             \x20   st.shared.v2.u32 [%r22], {{%mb0, %mb1}};\n\
             \x20   abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;\n\
             \x20   max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %mn0, %mn0, %f0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd6, %rd6, 1024;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_MK32F_{ptag}_L1;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0, 16, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  8, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  4, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   shfl.sync.bfly.b32 %f0, %mn0,  1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mov.u32 %r30, smem; add.u32 %r30, %r30, 32768; shl.b32 %r31, %r41, 12; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, {red_off};\n\
             \x20   shl.b32 %r31, %r24, 2; add.u32 %r31, %r30, %r31;\n\
             \x20   setp.eq.u32 %p1, %r6, 0; @%p1 st.shared.f32 [%r31], %mn0;\n",
            had = HAD128_INLINE_PTX,
        );
        emit_wg4_bar(out, &format!("L_MK32F_{ptag}_BW"));
        let _ = write!(
            out,
            "    ld.shared.f32 %mn0, [%r30 +  0]; ld.shared.f32 %f0, [%r30 +  4]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 +  8]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   ld.shared.f32 %f0,  [%r30 + 12]; max.f32 %mn0, %mn0, %f0;\n\
             \x20   mul.f32 %mn1, %mn0, 0f3b800000; max.f32 %mn1, %mn1, 0f358637bd;\n\
             \x20   rcp.approx.ftz.f32 %al0, %mn1;\n\
             \x20   mul.f32 %f0, %mn1, 0f3C800000;\n\
             \x20   setp.eq.u32 %p1, %r42, 0;\n\
             \x20   cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd15, %rd8;\n\
             \x20   @%p1 st.global.f32 [%rd8], %f0;\n\
             \x20   cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 12; cvt.u64.u32 %rd8, %r19;\n\
             \x20   add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd5, %rd7;\n\
             \x20   mov.u32 %r22, %r35;\n\
             \x20   mov.u32 %r27, 0;\n\
             L_MK32F_{ptag}_L2:\n\
             \x20   ld.shared.v2.u32 {{%r28, %r29}}, [%r22];\n\
             \x20   mov.b32 {{%rs0, %rs1}}, %r28; mov.b32 {{%rs2, %rs3}}, %r29;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   mul.f32 %f0, %f0, %al0; mul.f32 %f1, %f1, %al0; mul.f32 %f2, %f2, %al0; mul.f32 %f3, %f3, %al0;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %eb0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %eb1, %f3, %f2;\n\
             \x20   mov.b32 %mb0, {{%eb0, %eb1}};\n\
             \x20   st.global.u32 [%rd7], %mb0;\n\
             \x20   add.u32 %r22, %r22, 256; add.u64 %rd7, %rd7, 512;\n\
             \x20   add.u32 %r27, %r27, 1; setp.lt.u32 %p1, %r27, 8; @%p1 bra L_MK32F_{ptag}_L2;\n"
        );
    }
    out.push_str("    ret;\n}\n\n");
}
/// `f16_x = false`: F32 `p_x_out`, `f16_x = true`: FP16 `p_x_out` (Wave J-C3 Theorem 22.3!).
fn emit_mhc_sinkhorn_collapse_rmsnorm_bf16(out: &mut String, entry: &str, lbl: &str, f16_x: bool) {
    let x_row_shift = if f16_x { 1 } else { 2 };
    let store_x = if f16_x {
        "    shr.u64 %rd14, %rd13, 1; add.u64 %rd14, %rd12, %rd14;\n\
         \x20   cvt.rn.f16x2.f32 %bp0, %f21, %f20; cvt.rn.f16x2.f32 %bp1, %f23, %f22;\n\
         \x20   st.global.v2.b32 [%rd14], {%bp0, %bp1};"
    } else {
        "    add.u64 %rd14, %rd12, %rd13;\n\
         \x20   st.global.v4.f32 [%rd14], {%f20, %f21, %f22, %f23};"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_h_bf16,
    .param .u64 p_raw_mix,
    .param .u64 p_sb,
    .param .u64 p_pre_in,
    .param .u64 p_w_norm,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u64 p_x_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters
)
{{
    .shared .align 16 .f32 s_col[5120];
    .shared .align 16 .f32 s_wsum[16];
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<25>;
    .reg .f32 %f<36>;

    ld.param.u64 %rd0,  [p_h_bf16];
    ld.param.u64 %rd1,  [p_raw_mix];
    ld.param.u64 %rd2,  [p_sb];
    ld.param.u64 %rd3,  [p_pre_in];
    ld.param.u64 %rd4,  [p_w_norm];
    ld.param.u64 %rd5,  [p_pre_out];
    ld.param.u64 %rd6,  [p_post_out];
    ld.param.u64 %rd7,  [p_comb_out];
    ld.param.u64 %rd8,  [p_x_out];
    ld.param.u32 %r0,   [p_dim];
    ld.param.f32 %f30,  [p_eps];
    ld.param.f32 %f31,  [p_hc_eps];
    ld.param.u32 %r1,   [p_iters];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd9];

    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 1;        // dim * 2 (BF16)
    mul.wide.u32 %rd11, %r2, %r0; shl.b64 %rd11, %rd11, 3;  // m * 4 * dim * 2
    add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r2, %r0; shl.b64 %rd12, %rd12, {x_row_shift};
    add.u64 %rd12, %rd8, %rd12;

    mov.f32 %f28, 0.0;
    mov.f32 %f29, 0.0;
    shl.b32 %r6, %r3, 2;
{lbl}_P1:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra {lbl}_RED;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd24, %rd13, 1; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd11, %rd24;
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd14];
    shl.b32 %r12, %r10, 16; mov.b32 %f4, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %f5, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %f6, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %f7, %r12;
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd14];
    shl.b32 %r12, %r10, 16; mov.b32 %f8, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %f9, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %f10, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %f11, %r12;
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd14];
    shl.b32 %r12, %r10, 16; mov.b32 %f12, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %f13, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %f14, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %f15, %r12;
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd14];
    shl.b32 %r12, %r10, 16; mov.b32 %f16, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %f17, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %f18, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %f19, %r12;

    fma.rn.f32 %f28, %f4,  %f4,  %f28; fma.rn.f32 %f28, %f5,  %f5,  %f28;
    fma.rn.f32 %f28, %f6,  %f6,  %f28; fma.rn.f32 %f28, %f7,  %f7,  %f28;
    fma.rn.f32 %f28, %f8,  %f8,  %f28; fma.rn.f32 %f28, %f9,  %f9,  %f28;
    fma.rn.f32 %f28, %f10, %f10, %f28; fma.rn.f32 %f28, %f11, %f11, %f28;
    fma.rn.f32 %f28, %f12, %f12, %f28; fma.rn.f32 %f28, %f13, %f13, %f28;
    fma.rn.f32 %f28, %f14, %f14, %f28; fma.rn.f32 %f28, %f15, %f15, %f28;
    fma.rn.f32 %f28, %f16, %f16, %f28; fma.rn.f32 %f28, %f17, %f17, %f28;
    fma.rn.f32 %f28, %f18, %f18, %f28; fma.rn.f32 %f28, %f19, %f19, %f28;

    mul.f32    %f20, %f4,  %f0; fma.rn.f32 %f20, %f8,  %f1, %f20;
    fma.rn.f32 %f20, %f12, %f2, %f20; fma.rn.f32 %f20, %f16, %f3, %f20;
    mul.f32    %f21, %f5,  %f0; fma.rn.f32 %f21, %f9,  %f1, %f21;
    fma.rn.f32 %f21, %f13, %f2, %f21; fma.rn.f32 %f21, %f17, %f3, %f21;
    mul.f32    %f22, %f6,  %f0; fma.rn.f32 %f22, %f10, %f1, %f22;
    fma.rn.f32 %f22, %f14, %f2, %f22; fma.rn.f32 %f22, %f18, %f3, %f22;
    mul.f32    %f23, %f7,  %f0; fma.rn.f32 %f23, %f11, %f1, %f23;
    fma.rn.f32 %f23, %f15, %f2, %f23; fma.rn.f32 %f23, %f19, %f3, %f23;

    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd13;
    st.shared.v4.f32 [%rd15], {{%f20, %f21, %f22, %f23}};
    fma.rn.f32 %f29, %f20, %f20, %f29; fma.rn.f32 %f29, %f21, %f21, %f29;
    fma.rn.f32 %f29, %f22, %f22, %f29; fma.rn.f32 %f29, %f23, %f23, %f29;
    add.u32 %r6, %r6, 1024;
    bra {lbl}_P1;

{lbl}_RED:
    shfl.sync.bfly.b32 %f24, %f28, 16, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  8, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  4, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  2, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  1, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;

    shfl.sync.bfly.b32 %f25, %f29, 16, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  8, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  4, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  2, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  1, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra {lbl}_SYNC;
    mov.u64 %rd16, s_wsum; cvt.u64.u32 %rd17, %r4; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd16, %rd16, %rd17;
    st.shared.f32 [%rd16 +  0], %f28;
    st.shared.f32 [%rd16 + 32], %f29;
{lbl}_SYNC:
    bar.sync 0;

    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [s_wsum + 32];
    ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [s_wsum + 48];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    cvt.rn.f32.u32 %f5, %r0; rcp.approx.f32 %f5, %f5;
    fma.rn.f32 %f32, %f4, %f5, %f30; rsqrt.approx.f32 %f32, %f32;

    shl.b32 %r6, %r3, 2;
{lbl}_WR:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra {lbl}_SINKHORN;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd13;
    ld.shared.v4.f32 {{%f20, %f21, %f22, %f23}}, [%rd15];
    add.u64 %rd14, %rd4, %rd13;
    ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd14];
    mul.f32 %f20, %f20, %f32; mul.f32 %f20, %f20, %f12;
    mul.f32 %f21, %f21, %f32; mul.f32 %f21, %f21, %f13;
    mul.f32 %f22, %f22, %f32; mul.f32 %f22, %f22, %f14;
    mul.f32 %f23, %f23, %f32; mul.f32 %f23, %f23, %f15;
{store_x}
    add.u32 %r6, %r6, 1024;
    bra {lbl}_WR;

{lbl}_SINKHORN:
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra {lbl}_EX;

    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}}, [s_wsum + 0];
    ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [s_wsum + 16];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    shl.b32 %r7, %r0, 2; cvt.rn.f32.u32 %f5, %r7;
    div.rn.f32 %f4, %f4, %f5; add.f32 %f4, %f4, %f30;
    sqrt.rn.f32 %f4, %f4; rcp.rn.f32 %f33, %f4;

    ld.global.nc.f32 %f17, [%rd2 + 0];
    ld.global.nc.f32 %f18, [%rd2 + 4];
    ld.global.nc.f32 %f19, [%rd2 + 8];
    add.u64 %rd18, %rd2, 12;

    mul.wide.u32 %rd19, %r2, 96; add.u64 %rd19, %rd1, %rd19;
    mul.wide.u32 %rd20, %r2, 16;
    add.u64 %rd21, %rd5, %rd20;
    add.u64 %rd22, %rd6, %rd20;
    mul.wide.u32 %rd23, %r2, 64; add.u64 %rd23, %rd7, %rd23;

    setp.lt.u32 %p1, %r5, 4;
    @!%p1 bra {lbl}_COMB;
    cvt.u64.u32 %rd13, %r5; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f17, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f31;
    add.u64 %rd14, %rd21, %rd13; st.global.f32 [%rd14], %f6;

    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14 + 16];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15 + 16];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f18, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f6;
    add.u64 %rd14, %rd22, %rd13; st.global.f32 [%rd14], %f6;

{lbl}_COMB:
    bar.warp.sync 0xffffffff;
    and.b32 %r8, %r5, 15;
    cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f20, [%rd14 + 32];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f21, [%rd15 + 32];
    mul.f32 %f20, %f20, %f33; fma.rn.f32 %f20, %f20, %f19, %f21;

    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; max.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; max.f32 %f23, %f23, %f22;
    sub.f32 %f20, %f20, %f23; mul.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.f32 %f20, %f20;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    max.f32 %f23, %f23, 0f1E3CE508; rcp.rn.f32 %f23, %f23; fma.rn.f32 %f20, %f20, %f23, %f31;

    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    mov.u32 %r9, 1;
{lbl}_SIT:
    setp.ge.u32 %p2, %r9, %r1;
    @%p2 bra {lbl}_WC;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;
    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;
    add.u32 %r9, %r9, 1;
    bra {lbl}_SIT;

{lbl}_WC:
    setp.lt.u32 %p3, %r5, 16;
    @!%p3 bra {lbl}_EX;
    add.u64 %rd14, %rd23, %rd13;
    st.global.f32 [%rd14], %f20;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        x_row_shift = x_row_shift,
        store_x = store_x,
    );
}

/// Wave D2b, J-B3 & K-F3 (Lean 4 Theorems 13.2, 21.3 & 51.2): Vectorized `v2.u32` (4 BF16/thr) in-place mHC post
/// on BF16 `d_h_chunk` with:
/// - `mode = 0`: F32 `p_y`
/// - `mode = 1`: FP16 `p_y`
/// - `mode = 2`: TP=2 BF16 `p_y` (local) + `.cv` BF16 `p_y_rx` (peer, canonical `rank0 + rank1`)
/// - `mode = 3`: TP=2 FP16 `p_y` (local) + `.cv` FP16 `p_y_rx` (peer, canonical `rank0 + rank1`)
/// Grid = (`ceil(dim / 512)`, `batch_m`, 1), Block = (`128`, 1, 1). Requires `dim % 4 == 0`.
fn emit_mhc_post_bf16(out: &mut String, entry: &str, lbl: &str, mode: u8) {
    let extra_params = if mode >= 2 {
        "    .param .u64 p_y_rx,\n    .param .u32 p_rank,\n"
    } else {
        ""
    };
    let load_extra = if mode >= 2 {
        "    ld.param.u64 %rd18, [p_y_rx];\n    ld.param.u32 %r7, [p_rank];\n"
    } else {
        ""
    };
    let rd_cnt = if mode >= 2 { 19 } else { 18 };
    let pred_decl = if mode >= 2 { ".reg .pred %p<2>;" } else { ".reg .pred %p0;" };
    let f_decl = if mode >= 2 { ", %f<4>" } else { "" };
    let load_y = match mode {
        0 => {
            "    mul.wide.u32 %rd7, %r3, %r0; add.u64 %rd7, %rd7, %rd6; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;\n\
             \x20   ld.global.nc.v4.f32 {%y0, %y1, %y2, %y3}, [%rd7];"
        }
        1 => {
            "    mul.wide.u32 %rd7, %r3, %r0; add.u64 %rd7, %rd7, %rd6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd1, %rd7;\n\
             \x20   ld.global.nc.v2.u32 {%r4, %r5}, [%rd7];\n\
             \x20   cvt.u16.u32 %rs0, %r4; shr.u32 %r6, %r4, 16; cvt.u16.u32 %rs1, %r6;\n\
             \x20   cvt.u16.u32 %rs2, %r5; shr.u32 %r6, %r5, 16; cvt.u16.u32 %rs3, %r6;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %y0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %y1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %y2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %y3, %hf3;"
        }
        2 => {
            "    mul.wide.u32 %rd7, %r3, %r0; add.u64 %rd7, %rd7, %rd6; shl.b64 %rd7, %rd7, 1;\n\
             \x20   add.u64 %rd8, %rd1, %rd7; ld.global.v2.u32 {%r4, %r5}, [%rd8];\n\
             \x20   shl.b32 %r6, %r4, 16; mov.b32 %y0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %y1, %r6;\n\
             \x20   shl.b32 %r6, %r5, 16; mov.b32 %y2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %y3, %r6;\n\
             \x20   add.u64 %rd8, %rd18, %rd7; ld.global.cv.v2.u32 {%r4, %r5}, [%rd8];\n\
             \x20   shl.b32 %r6, %r4, 16; mov.b32 %f0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;\n\
             \x20   shl.b32 %r6, %r5, 16; mov.b32 %f2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;\n\
             \x20   setp.eq.u32 %p1, %r7, 0; @%p1 bra L_TP2Y_R0;\n\
             \x20   add.f32 %y0, %f0, %y0; add.f32 %y1, %f1, %y1; add.f32 %y2, %f2, %y2; add.f32 %y3, %f3, %y3; bra L_TP2Y_D;\n\
             L_TP2Y_R0:\n\
             \x20   add.f32 %y0, %y0, %f0; add.f32 %y1, %y1, %f1; add.f32 %y2, %y2, %f2; add.f32 %y3, %y3, %f3;\n\
             L_TP2Y_D:"
        }
        _ => {
            "    mul.wide.u32 %rd7, %r3, %r0; add.u64 %rd7, %rd7, %rd6; shl.b64 %rd7, %rd7, 1;\n\
             \x20   add.u64 %rd8, %rd1, %rd7; ld.global.nc.v2.u32 {%r4, %r5}, [%rd8];\n\
             \x20   cvt.u16.u32 %rs0, %r4; shr.u32 %r6, %r4, 16; cvt.u16.u32 %rs1, %r6;\n\
             \x20   cvt.u16.u32 %rs2, %r5; shr.u32 %r6, %r5, 16; cvt.u16.u32 %rs3, %r6;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %y0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %y1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %y2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %y3, %hf3;\n\
             \x20   add.u64 %rd8, %rd18, %rd7; ld.global.cv.v2.u32 {%r4, %r5}, [%rd8];\n\
             \x20   cvt.u16.u32 %rs0, %r4; shr.u32 %r6, %r4, 16; cvt.u16.u32 %rs1, %r6;\n\
             \x20   cvt.u16.u32 %rs2, %r5; shr.u32 %r6, %r5, 16; cvt.u16.u32 %rs3, %r6;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   setp.eq.u32 %p1, %r7, 0; @%p1 bra L_TP2Y_R0;\n\
             \x20   add.f32 %y0, %f0, %y0; add.f32 %y1, %f1, %y1; add.f32 %y2, %f2, %y2; add.f32 %y3, %f3, %y3; bra L_TP2Y_D;\n\
             L_TP2Y_R0:\n\
             \x20   add.f32 %y0, %y0, %f0; add.f32 %y1, %y1, %f1; add.f32 %y2, %y2, %f2; add.f32 %y3, %y3, %f3;\n\
             L_TP2Y_D:"
        }
    };
    let load_y = load_y
        .replace("L_TP2Y_R0", &format!("{lbl}_R0"))
        .replace("L_TP2Y_D", &format!("{lbl}_RD"));
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_h_in,
    .param .u64 p_y,
{extra_params}    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_dim
)
{{
    {pred_decl}
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .u32 %r<8>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<{rd_cnt}>;
    .reg .f32 %y<4>, %h0_<4>, %h1_<4>, %h2_<4>, %h3_<4>, %ps<4>, %cb<4>, %ou<4>{f_decl};

    ld.param.u64 %rd0, [p_h_in];
    ld.param.u64 %rd1, [p_y];
{load_extra}    ld.param.u64 %rd2, [p_post];
    ld.param.u64 %rd3, [p_comb];
    ld.param.u64 %rd4, [p_h_out];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra {lbl}_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd6, %r1;
{load_y}

    mul.wide.u32 %rd8, %r3, %r0; shl.b64 %rd8, %rd8, 3;
    shl.b64 %rd9, %rd6, 1; add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd10, %rd0, %rd8;
    add.u64 %rd11, %rd10, %rd5;
    add.u64 %rd12, %rd11, %rd5;
    add.u64 %rd13, %rd12, %rd5;
    ld.global.v2.u32 {{%r4, %r5}}, [%rd10]; shl.b32 %r6, %r4, 16; mov.b32 %h0_0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %h0_1, %r6; shl.b32 %r6, %r5, 16; mov.b32 %h0_2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %h0_3, %r6;
    ld.global.v2.u32 {{%r4, %r5}}, [%rd11]; shl.b32 %r6, %r4, 16; mov.b32 %h1_0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %h1_1, %r6; shl.b32 %r6, %r5, 16; mov.b32 %h1_2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %h1_3, %r6;
    ld.global.v2.u32 {{%r4, %r5}}, [%rd12]; shl.b32 %r6, %r4, 16; mov.b32 %h2_0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %h2_1, %r6; shl.b32 %r6, %r5, 16; mov.b32 %h2_2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %h2_3, %r6;
    ld.global.v2.u32 {{%r4, %r5}}, [%rd13]; shl.b32 %r6, %r4, 16; mov.b32 %h3_0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %h3_1, %r6; shl.b32 %r6, %r5, 16; mov.b32 %h3_2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %h3_3, %r6;

    add.u64 %rd14, %rd4, %rd8;
    add.u64 %rd15, %rd14, %rd5;
    add.u64 %rd16, %rd15, %rd5;
    add.u64 %rd17, %rd16, %rd5;

    cvt.u64.u32 %rd8, %r3; shl.b64 %rd9, %rd8, 4; add.u64 %rd2, %rd2, %rd9;
    shl.b64 %rd9, %rd8, 6; add.u64 %rd3, %rd3, %rd9;
    ld.global.nc.v4.f32 {{%ps0, %ps1, %ps2, %ps3}}, [%rd2];

    ld.global.nc.f32 %cb0, [%rd3 +  0]; ld.global.nc.f32 %cb1, [%rd3 + 16];
    ld.global.nc.f32 %cb2, [%rd3 + 32]; ld.global.nc.f32 %cb3, [%rd3 + 48];
    mul.f32 %ou0, %ps0, %y0; mul.f32 %ou1, %ps0, %y1; mul.f32 %ou2, %ps0, %y2; mul.f32 %ou3, %ps0, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd14], {{%bp0, %bp1}};

    ld.global.nc.f32 %cb0, [%rd3 +  4]; ld.global.nc.f32 %cb1, [%rd3 + 20];
    ld.global.nc.f32 %cb2, [%rd3 + 36]; ld.global.nc.f32 %cb3, [%rd3 + 52];
    mul.f32 %ou0, %ps1, %y0; mul.f32 %ou1, %ps1, %y1; mul.f32 %ou2, %ps1, %y2; mul.f32 %ou3, %ps1, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd15], {{%bp0, %bp1}};

    ld.global.nc.f32 %cb0, [%rd3 +  8]; ld.global.nc.f32 %cb1, [%rd3 + 24];
    ld.global.nc.f32 %cb2, [%rd3 + 40]; ld.global.nc.f32 %cb3, [%rd3 + 56];
    mul.f32 %ou0, %ps2, %y0; mul.f32 %ou1, %ps2, %y1; mul.f32 %ou2, %ps2, %y2; mul.f32 %ou3, %ps2, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd16], {{%bp0, %bp1}};

    ld.global.nc.f32 %cb0, [%rd3 + 12]; ld.global.nc.f32 %cb1, [%rd3 + 28];
    ld.global.nc.f32 %cb2, [%rd3 + 44]; ld.global.nc.f32 %cb3, [%rd3 + 60];
    mul.f32 %ou0, %ps3, %y0; mul.f32 %ou1, %ps3, %y1; mul.f32 %ou2, %ps3, %y2; mul.f32 %ou3, %ps3, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd17], {{%bp0, %bp1}};

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        load_y = load_y,
    );
}

/// Wave D2b (Lean 4 Theorem 13.2): Vectorized `v2.u32` (4 BF16/thr) Engram gate on BF16 `d_h_chunk`!
/// Grid = (`batch_m * 4`, 1, 1), Block = (`128`, 1, 1). Requires `dim % 4 == 0`.
fn emit_engram_gate_bf16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_engram_gate_bf16(
    .param .u64 p_h_bf16,
    .param .u64 p_kv,
    .param .u64 p_qk,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_h2[4];
    .shared .align 4 .f32 s_k2[4];
    .shared .align 4 .f32 s_dot[4];
    .reg .pred %p<4>;
    .reg .u32 %r<14>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<15>;
    .reg .f32 %f<18>, %hv<4>, %kv<4>, %qv<4>;

    ld.param.u64 %rd0, [p_h_bf16];
    ld.param.u64 %rd1, [p_kv];
    ld.param.u64 %rd2, [p_qk];
    ld.param.u32 %r0,  [p_dim];
    ld.param.f32 %f15, [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    shr.u32 %r5, %r1, 2;
    and.b32 %r6, %r1, 3;

    mul.wide.u32 %rd3, %r1, %r0; shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd0, %rd3; // h BF16
    mul.lo.u32 %r7, %r5, 5;
    add.u32 %r8, %r7, %r6;
    mul.wide.u32 %rd4, %r8, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // key F32
    add.u32 %r8, %r7, 4;
    mul.wide.u32 %rd5, %r8, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; // val F32
    mul.wide.u32 %rd6, %r6, %r0; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6; // qk F32

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0;
    shl.b32 %r9, %r2, 2;
L_EGB_SUM:
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_EGB_RED;
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd14, %rd7, 1; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8,  %rd3, %rd14; ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    shl.b32 %r12, %r10, 16; mov.b32 %hv0, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %hv1, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %hv2, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %hv3, %r12;
    add.u64 %rd9,  %rd4, %rd7; ld.global.nc.v4.f32 {%kv0, %kv1, %kv2, %kv3}, [%rd9];
    add.u64 %rd10, %rd6, %rd7; ld.global.nc.v4.f32 {%qv0, %qv1, %qv2, %qv3}, [%rd10];
    fma.rn.f32 %f0, %hv0, %hv0, %f0; fma.rn.f32 %f0, %hv1, %hv1, %f0;
    fma.rn.f32 %f0, %hv2, %hv2, %f0; fma.rn.f32 %f0, %hv3, %hv3, %f0;
    fma.rn.f32 %f1, %kv0, %kv0, %f1; fma.rn.f32 %f1, %kv1, %kv1, %f1;
    fma.rn.f32 %f1, %kv2, %kv2, %f1; fma.rn.f32 %f1, %kv3, %kv3, %f1;
    mul.f32 %f6, %hv0, %qv0; fma.rn.f32 %f2, %f6, %kv0, %f2;
    mul.f32 %f6, %hv1, %qv1; fma.rn.f32 %f2, %f6, %kv1, %f2;
    mul.f32 %f6, %hv2, %qv2; fma.rn.f32 %f2, %f6, %kv2, %f2;
    mul.f32 %f6, %hv3, %qv3; fma.rn.f32 %f2, %f6, %kv3, %f2;
    add.u32 %r9, %r9, 512;
    bra L_EGB_SUM;

L_EGB_RED:
    shfl.sync.bfly.b32 %f7, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;

    shfl.sync.bfly.b32 %f7, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;

    shfl.sync.bfly.b32 %f7, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;

    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_EGB_SYNC;
    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd12, s_h2;  add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f0;
    mov.u64 %rd12, s_k2;  add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f1;
    mov.u64 %rd12, s_dot; add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f2;

L_EGB_SYNC:
    bar.sync 0;
    ld.shared.f32 %f0, [s_h2]; ld.shared.f32 %f3, [s_h2 + 4]; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f3, [s_h2 + 8]; ld.shared.f32 %f4, [s_h2 + 12]; add.f32 %f3, %f3, %f4; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f1, [s_k2]; ld.shared.f32 %f3, [s_k2 + 4]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [s_k2 + 8]; ld.shared.f32 %f4, [s_k2 + 12]; add.f32 %f3, %f3, %f4; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f2, [s_dot]; ld.shared.f32 %f3, [s_dot + 4]; add.f32 %f2, %f2, %f3;
    ld.shared.f32 %f3, [s_dot + 8]; ld.shared.f32 %f4, [s_dot + 12]; add.f32 %f3, %f3, %f4; add.f32 %f2, %f2, %f3;

    cvt.rn.f32.u32 %f8, %r0;
    rcp.approx.f32 %f9, %f8;
    fma.rn.f32 %f0, %f0, %f9, %f15; rsqrt.approx.f32 %f0, %f0;
    fma.rn.f32 %f1, %f1, %f9, %f15; rsqrt.approx.f32 %f1, %f1;
    rsqrt.approx.f32 %f10, %f8;
    mul.f32 %f11, %f2, %f0; mul.f32 %f11, %f11, %f1; mul.f32 %f11, %f11, %f10;

    abs.f32 %f12, %f11; max.f32 %f12, %f12, 0f358637BD; sqrt.approx.f32 %f12, %f12;
    setp.lt.f32 %p2, %f11, 0.0; @%p2 neg.f32 %f12, %f12;
    mul.f32 %f13, %f12, 0fBFB8AA3B; ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f13, 1.0; rcp.approx.f32 %f14, %f13;

    shl.b32 %r9, %r2, 2;
L_EGB_WR:
    setp.ge.u32 %p3, %r9, %r0;
    @%p3 bra L_EGB_EX;
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd14, %rd7, 1; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd3, %rd14; add.u64 %rd9, %rd5, %rd7;
    ld.global.v2.u32 {%r10, %r11}, [%rd8];
    shl.b32 %r12, %r10, 16; mov.b32 %hv0, %r12; and.b32 %r12, %r10, 0xFFFF0000; mov.b32 %hv1, %r12;
    shl.b32 %r12, %r11, 16; mov.b32 %hv2, %r12; and.b32 %r12, %r11, 0xFFFF0000; mov.b32 %hv3, %r12;
    ld.global.nc.v4.f32 {%kv0, %kv1, %kv2, %kv3}, [%rd9];
    fma.rn.f32 %hv0, %f14, %kv0, %hv0; fma.rn.f32 %hv1, %f14, %kv1, %hv1;
    fma.rn.f32 %hv2, %f14, %kv2, %hv2; fma.rn.f32 %hv3, %f14, %kv3, %hv3;
    cvt.rn.bf16x2.f32 %bp0, %hv1, %hv0; cvt.rn.bf16x2.f32 %bp1, %hv3, %hv2;
    st.global.v2.b32 [%rd8], {%bp0, %bp1};
    add.u32 %r9, %r9, 512;
    bra L_EGB_WR;

L_EGB_EX:
    ret;
}

"#,
    );
}

/// Wave D2b utility: Vectorized 4-elem/thr BF16 -> F32 unpack (`n % 4 == 0`).
/// Grid = (`ceil(n / 512)`, 1, 1), Block = (`128`, 1, 1).
fn emit_bf16_to_f32(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_bf16_to_f32(
    .param .u64 p_src_bf16,
    .param .u64 p_dst_f32,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r<7>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_src_bf16];
    ld.param.u64 %rd1, [p_dst_f32];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_B2F_EX;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd3, %rd2, 1; add.u64 %rd4, %rd0, %rd3;
    shl.b64 %rd3, %rd2, 2; add.u64 %rd5, %rd1, %rd3;
    ld.global.nc.v2.u32 {%r3, %r4}, [%rd4];
    shl.b32 %r5, %r3, 16; mov.b32 %f0, %r5; and.b32 %r5, %r3, 0xFFFF0000; mov.b32 %f1, %r5;
    shl.b32 %r5, %r4, 16; mov.b32 %f2, %r5; and.b32 %r5, %r4, 0xFFFF0000; mov.b32 %f3, %r5;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

L_B2F_EX:
    ret;
}

"#,
    );
}

/// Wave D2c utility: Vectorized 4-elem/thr F32 -> BF16 pack (`n % 4 == 0`).
/// Grid = (`ceil(n / 512)`, 1, 1), Block = (`128`, 1, 1).
fn emit_f32_to_bf16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_f32_to_bf16(
    .param .u64 p_src_f32,
    .param .u64 p_dst_bf16,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_src_f32];
    ld.param.u64 %rd1, [p_dst_bf16];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_F2B_EX;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd3, %rd2, 2; add.u64 %rd4, %rd0, %rd3;
    shl.b64 %rd3, %rd2, 1; add.u64 %rd5, %rd1, %rd3;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    cvt.rn.bf16x2.f32 %bp0, %f1, %f0;
    cvt.rn.bf16x2.f32 %bp1, %f3, %f2;
    st.global.v2.b32 [%rd5], {%bp0, %bp1};

L_F2B_EX:
    ret;
}

"#,
    );
}

/// Wave K-F3 (Lean 4 Spark Theorem 51.2): Fused `moe_reduce_k_to_bf16_f16y`!
/// Reads BF16 `p_moe_slots[m, 0..k_slots, dim]` + FP16 `p_sub_y_f16[m, dim]` (shared expert output),
/// accumulates exact `shared + slot0 + ... + slot_{k-1}` in FP32, and stores BF16 directly into
/// `p_out_bf16` (`d_tp2_tx[slot]`) — eliminating `167 MB` FP32 write + read per layer on 8K!
/// Grid = (`ceil(dim / 512)`, `chunk_m`, 1), Block = (`128`, 1, 1). Requires `dim % 4 == 0`.
fn emit_moe_reduce_k_to_bf16_f16y(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_moe_reduce_k_to_bf16_f16y(
    .param .u64 p_moe_slots,
    .param .u64 p_sub_y_f16,
    .param .u64 p_out_bf16,
    .param .u32 p_dim,
    .param .u32 p_k_slots
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %hf<4>;
    .reg .u32 %r<10>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<12>;
    .reg .f32 %fa<4>, %fb<4>;

    ld.param.u64 %rd0, [p_moe_slots];
    ld.param.u64 %rd1, [p_sub_y_f16];
    ld.param.u64 %rd2, [p_out_bf16];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r6,  [p_k_slots];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_MR2B_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 1;
    shl.b32 %r4, %r3, 3;
    mul.wide.u32 %rd6, %r4, %r0; cvt.u64.u32 %rd7, %r1;
    add.u64 %rd6, %rd6, %rd7; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd8, %rd0, %rd6;

    ld.global.v2.u32 {%r7, %r8}, [%rd8];
    shl.b32 %r9, %r7, 16; mov.b32 %fa0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fa1, %r9;
    shl.b32 %r9, %r8, 16; mov.b32 %fa2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fa3, %r9;

    mov.u32 %r5, 1;
    setp.lt.u32 %p1, %r5, %r6;
    @!%p1 bra L_MR2B_ADD;
L_MR2B_K:
    add.u64 %rd8, %rd8, %rd5;
    ld.global.v2.u32 {%r7, %r8}, [%rd8];
    shl.b32 %r9, %r7, 16; mov.b32 %fb0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fb1, %r9;
    shl.b32 %r9, %r8, 16; mov.b32 %fb2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fb3, %r9;
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, %r6;
    @%p1 bra L_MR2B_K;

L_MR2B_ADD:
    mul.wide.u32 %rd9, %r3, %r0; add.u64 %rd9, %rd9, %rd7; shl.b64 %rd9, %rd9, 1;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.nc.v2.u32 {%r7, %r8}, [%rd10];
    cvt.u16.u32 %rs0, %r7; shr.u32 %r9, %r7, 16; cvt.u16.u32 %rs1, %r9;
    cvt.u16.u32 %rs2, %r8; shr.u32 %r9, %r8, 16; cvt.u16.u32 %rs3, %r9;
    mov.b16 %hf0, %rs0; cvt.f32.f16 %fb0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %fb1, %hf1;
    mov.b16 %hf2, %rs2; cvt.f32.f16 %fb2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %fb3, %hf3;
    add.f32 %fa0, %fb0, %fa0; add.f32 %fa1, %fb1, %fa1;
    add.f32 %fa2, %fb2, %fa2; add.f32 %fa3, %fb3, %fa3;

    cvt.rn.bf16x2.f32 %bp0, %fa1, %fa0;
    cvt.rn.bf16x2.f32 %bp1, %fa3, %fa2;
    add.u64 %rd11, %rd2, %rd9;
    st.global.v2.b32 [%rd11], {%bp0, %bp1};

L_MR2B_EX:
    ret;
}

"#,
    );
}

/// Wave K-D2 & K-F3 (Lean 4 Spark Theorems 49.2 & 51.2): Fused `BM=16` `mhc_post` (or `moe_reduce_k + mhc_post`)
/// + `hc_q8` (`24 x 4*dim` Q8->BF16 TC `mma.m16n8k16`) + `Sinkhorn` + `x_col` collapse -> BF16 `x_raw` + F32 `inv_rms`!
/// `BM=16` gives 128B full-cache-line coalescing (`16` lanes/token), `17,920 B` SMEM (`5 CTAs/SM`), `<= 80` regs
/// (`3-4 CTAs/SM` = `24-32` warps/SM), 1-pass epilogue, and eliminates `BM=32`'s tail-wave imbalance on 2K & 4K!
/// `mode = 0`: FP16 `p_y`; `mode = 1`: F32 `p_y`; `mode = 2`: BF16 `p_moe_slots` (`k_slots`) + FP16 `p_y`;
/// `mode = 3`: TP=2 BF16 `p_y` + `.cv` BF16 `p_y_rx` (`p_rank`); `mode = 4`: TP=2 FP16 `p_y` + `.cv` FP16 `p_y_rx` (`p_rank`).
/// Grid = (`ceil(M / 16)`, 1, 1), Block = (`256`, 1, 1), requires `dim % 128 == 0`, `dim >= 128`.
fn emit_mhc_post_hc_collapse_bf16(out: &mut String, entry: &str, lbl: &str, mode: u8) {
    let extra_params = match mode {
        2 => "    .param .u64 p_moe_slots,\n    .param .u32 p_k_slots,\n",
        3 | 4 => "    .param .u64 p_y_rx,\n    .param .u32 p_rank,\n",
        _ => "",
    };
    let load_extra = match mode {
        2 => "    ld.param.u64 %rd_sl, [p_moe_slots];\n    ld.param.u32 %r_ks, [p_k_slots];\n",
        3 | 4 => "    ld.param.u64 %rd_sl, [p_y_rx];\n    ld.param.u32 %r_ks, [p_rank];\n",
        _ => "",
    };
    let load_y_code = match mode {
        0 => {
            "    shl.b64 %rd3, %rd1, 1; add.u64 %rd3, %rd_y, %rd3;\n\
             \x20   ld.global.nc.v2.u32 {%r6, %r7}, [%rd3];\n\
             \x20   cvt.u16.u32 %rs0, %r6; shr.u32 %r8, %r6, 16; cvt.u16.u32 %rs1, %r8;\n\
             \x20   cvt.u16.u32 %rs2, %r7; shr.u32 %r8, %r7, 16; cvt.u16.u32 %rs3, %r8;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %y0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %y1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %y2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %y3, %hf3;\n"
        }
        1 => {
            "    shl.b64 %rd3, %rd1, 2; add.u64 %rd3, %rd_y, %rd3;\n\
             \x20   ld.global.nc.v4.f32 {%y0, %y1, %y2, %y3}, [%rd3];\n"
        }
        2 => {
            "    shl.b32 %r9, %r_mtok, 3; mul.wide.u32 %rd4, %r9, %r_dim;\n\
             \x20   add.u64 %rd4, %rd4, %rd2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd_sl, %rd4;\n\
             \x20   ld.global.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   shl.b32 %r8, %r6, 16; mov.b32 %y0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %y1, %r8;\n\
             \x20   shl.b32 %r8, %r7, 16; mov.b32 %y2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %y3, %r8;\n\
             \x20   mov.u32 %r9, 1; setp.lt.u32 %p2, %r9, %r_ks; @!%p2 bra L_KSL_DONE;\n\
             L_KSL_LOOP:\n\
             \x20   add.u64 %rd4, %rd4, %rd_hstr;\n\
             \x20   ld.global.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   shl.b32 %r8, %r6, 16; mov.b32 %f0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %f1, %r8;\n\
             \x20   shl.b32 %r8, %r7, 16; mov.b32 %f2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %f3, %r8;\n\
             \x20   add.f32 %y0, %y0, %f0; add.f32 %y1, %y1, %f1; add.f32 %y2, %y2, %f2; add.f32 %y3, %y3, %f3;\n\
             \x20   add.u32 %r9, %r9, 1; setp.lt.u32 %p2, %r9, %r_ks; @%p2 bra L_KSL_LOOP;\n\
             L_KSL_DONE:\n\
             \x20   shl.b64 %rd3, %rd1, 1; add.u64 %rd3, %rd_y, %rd3;\n\
             \x20   ld.global.nc.v2.u32 {%r6, %r7}, [%rd3];\n\
             \x20   cvt.u16.u32 %rs0, %r6; shr.u32 %r8, %r6, 16; cvt.u16.u32 %rs1, %r8;\n\
             \x20   cvt.u16.u32 %rs2, %r7; shr.u32 %r8, %r7, 16; cvt.u16.u32 %rs3, %r8;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   add.f32 %y0, %f0, %y0; add.f32 %y1, %f1, %y1; add.f32 %y2, %f2, %y2; add.f32 %y3, %f3, %y3;\n"
        }
        3 => {
            "    shl.b64 %rd3, %rd1, 1;\n\
             \x20   add.u64 %rd4, %rd_y, %rd3; ld.global.nc.L2::256B.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   shl.b32 %r8, %r6, 16; mov.b32 %y0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %y1, %r8;\n\
             \x20   shl.b32 %r8, %r7, 16; mov.b32 %y2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %y3, %r8;\n\
             \x20   add.u64 %rd4, %rd_sl, %rd3; ld.global.cv.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   shl.b32 %r8, %r6, 16; mov.b32 %f0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %f1, %r8;\n\
             \x20   shl.b32 %r8, %r7, 16; mov.b32 %f2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %f3, %r8;\n\
             \x20   setp.eq.u32 %p2, %r_ks, 0; @%p2 bra L_KSL_LOOP;\n\
             \x20   add.f32 %y0, %f0, %y0; add.f32 %y1, %f1, %y1; add.f32 %y2, %f2, %y2; add.f32 %y3, %f3, %y3; bra L_KSL_DONE;\n\
             L_KSL_LOOP:\n\
             \x20   add.f32 %y0, %y0, %f0; add.f32 %y1, %y1, %f1; add.f32 %y2, %y2, %f2; add.f32 %y3, %y3, %f3;\n\
             L_KSL_DONE:\n"
        }
        _ => {
            "    shl.b64 %rd3, %rd1, 1;\n\
             \x20   add.u64 %rd4, %rd_y, %rd3; ld.global.nc.L2::256B.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   cvt.u16.u32 %rs0, %r6; shr.u32 %r8, %r6, 16; cvt.u16.u32 %rs1, %r8;\n\
             \x20   cvt.u16.u32 %rs2, %r7; shr.u32 %r8, %r7, 16; cvt.u16.u32 %rs3, %r8;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %y0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %y1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %y2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %y3, %hf3;\n\
             \x20   add.u64 %rd4, %rd_sl, %rd3; ld.global.cv.v2.u32 {%r6, %r7}, [%rd4];\n\
             \x20   cvt.u16.u32 %rs0, %r6; shr.u32 %r8, %r6, 16; cvt.u16.u32 %rs1, %r8;\n\
             \x20   cvt.u16.u32 %rs2, %r7; shr.u32 %r8, %r7, 16; cvt.u16.u32 %rs3, %r8;\n\
             \x20   mov.b16 %hf0, %rs0; cvt.f32.f16 %f0, %hf0; mov.b16 %hf1, %rs1; cvt.f32.f16 %f1, %hf1;\n\
             \x20   mov.b16 %hf2, %rs2; cvt.f32.f16 %f2, %hf2; mov.b16 %hf3, %rs3; cvt.f32.f16 %f3, %hf3;\n\
             \x20   setp.eq.u32 %p2, %r_ks, 0; @%p2 bra L_KSL_LOOP;\n\
             \x20   add.f32 %y0, %f0, %y0; add.f32 %y1, %f1, %y1; add.f32 %y2, %f2, %y2; add.f32 %y3, %f3, %y3; bra L_KSL_DONE;\n\
             L_KSL_LOOP:\n\
             \x20   add.f32 %y0, %y0, %f0; add.f32 %y1, %y1, %f1; add.f32 %y2, %y2, %f2; add.f32 %y3, %y3, %f3;\n\
             L_KSL_DONE:\n"
        }
    };
    let load_y_code = load_y_code
        .replace("L_KSL_DONE", &format!("{lbl}_KSLD"))
        .replace("L_KSL_LOOP", &format!("{lbl}_KSLL"));
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_h_io,
    .param .u64 p_y,
{extra_params}    .param .u64 p_post_cur,
    .param .u64 p_comb_cur,
    .param .u64 p_pre_in,
    .param .u64 p_w_hc_i8,
    .param .u64 p_w_hc_s,
    .param .u64 p_sb,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u64 p_x_raw_bf16,
    .param .u64 p_inv_rms,
    .param .u32 p_dim,
    .param .u32 p_m,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters
)
.maxntid 256, 1, 1
{{
    .shared .align 32 .b8 s_mem[16384];
    .shared .align 16 .f32 s_meta[384];
    .reg .pred %p<6>, %p_val;
    .reg .u16 %rs<4>, %q<2>;
    .reg .f16 %hf<4>;
    .reg .s32 %s<4>;
    .reg .b32 %ma<4>, %mb<2>, %bp<2>;
    .reg .u32 %r<16>, %r_dim, %r_m, %r_mbase, %r_tid, %r_w, %r_ln, %r_tok, %r_l16, %r_mtok;
    .reg .u32 %r_cbase, %r_st0, %r_rd_lo, %r_rd_hi, %r_d0, %r_sub, %r_ks;
    .reg .u64 %rd<12>, %rd_h, %rd_y, %rd_xr, %rd_w0, %rd_w1, %rd_w2, %rd_dim, %rd_hstr, %rd_sl;
    .reg .f32 %ac<12>, %sqh, %sqx, %ps<4>, %pr<4>;
    .reg .f32 %y<4>, %h0_<4>, %h1_<4>, %h2_<4>, %h3_<4>, %cb<4>, %ou<4>, %xc<4>, %f<8>;

    ld.param.u64 %rd_h,  [p_h_io];
    ld.param.u64 %rd_y,  [p_y];
{load_extra}    ld.param.u64 %rd_xr, [p_x_raw_bf16];
    ld.param.u32 %r_dim, [p_dim];
    ld.param.u32 %r_m,   [p_m];

    mov.u32 %r_mbase, %ctaid.x; shl.b32 %r_mbase, %r_mbase, 4;
    setp.ge.u32 %p0, %r_mbase, %r_m; @%p0 bra {lbl}_EXIT;

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_w,   %r_tid, 5;          // warp 0..7
    and.b32 %r_ln,  %r_tid, 31;         // lane 0..31
    shr.u32 %r_tok, %r_tid, 4;          // tok_loc 0..15 (16 lanes/token = 2 tokens/warp!)
    and.b32 %r_l16, %r_tid, 15;         // lane16 0..15
    add.u32 %r_mtok, %r_mbase, %r_tok;
    setp.lt.u32 %p_val, %r_mtok, %r_m;

    // Cooperative prologue: load post_cur[4], comb_cur[16], pre_in[4] into s_meta[16][24]
    setp.lt.u32 %p0, %r_l16, 6;
    and.pred %p0, %p0, %p_val;
    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @!%p0 bra {lbl}_META_ST;
    ld.param.u64 %rd0, [p_post_cur];
    ld.param.u64 %rd1, [p_comb_cur];
    ld.param.u64 %rd2, [p_pre_in];
    cvt.u64.u32 %rd3, %r_mtok;
    setp.eq.u32 %p1, %r_l16, 0;
    @%p1 bra {lbl}_M_POST;
    setp.eq.u32 %p1, %r_l16, 5;
    @%p1 bra {lbl}_M_PRE;
    sub.u32 %r0, %r_l16, 1;
    shl.b64 %rd4, %rd3, 6; add.u64 %rd4, %rd1, %rd4;
    shl.b32 %r0, %r0, 4; cvt.u64.u32 %rd5, %r0; add.u64 %rd4, %rd4, %rd5;
    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    bra {lbl}_META_ST;
{lbl}_M_POST:
    shl.b64 %rd4, %rd3, 4; add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    bra {lbl}_META_ST;
{lbl}_M_PRE:
    shl.b64 %rd4, %rd3, 4; add.u64 %rd4, %rd2, %rd4;
    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
{lbl}_META_ST:
    setp.lt.u32 %p0, %r_l16, 6;
    @!%p0 bra {lbl}_META_SYNC;
    mul.lo.u32 %r0, %r_tok, 96;
    shl.b32 %r1, %r_l16, 4; add.u32 %r0, %r0, %r1;
    mov.u32 %r2, s_meta; add.u32 %r0, %r2, %r0;
    st.shared.v4.f32 [%r0], {{%f0, %f1, %f2, %f3}};
{lbl}_META_SYNC:
    bar.sync 0;

    mul.lo.u32 %r0, %r_tok, 96;
    mov.u32 %r1, s_meta; add.u32 %r0, %r1, %r0;
    ld.shared.v4.f32 {{%ps0, %ps1, %ps2, %ps3}}, [%r0 +  0];
    ld.shared.v4.f32 {{%pr0, %pr1, %pr2, %pr3}}, [%r0 + 80];
    add.u32 %r_cbase, %r0, 16;

    // Swizzled s_mem store ptr for sub=0 (c16 = lane16>>1, byte_in_16 = (lane16&1)*8); sub=1 is +128 B!
    shr.u32 %r0, %r_l16, 1;             // 0..7
    and.b32 %r1, %r_tok, 7;
    xor.b32 %r0, %r0, %r1; shl.b32 %r0, %r0, 4;
    and.b32 %r1, %r_l16, 1; shl.b32 %r1, %r1, 3; add.u32 %r0, %r0, %r1;
    shl.b32 %r1, %r_tok, 8; add.u32 %r0, %r0, %r1;
    mov.u32 %r2, s_mem; add.u32 %r_st0, %r2, %r0;

    // Swizzled s_mem MMA read ptrs for warp w (0..7), g = lane>>2, t = lane&3 (0 bank conflicts!)
    shr.u32 %r0, %r_ln, 2;              // g 0..7
    and.b32 %r1, %r_ln, 3;              // t 0..3
    shl.b32 %r2, %r_w, 1;               // 2*w
    xor.b32 %r3, %r2, %r0;              // (2*w) ^ g
    shl.b32 %r3, %r3, 4;
    shl.b32 %r4, %r0, 8; add.u32 %r3, %r3, %r4;
    shl.b32 %r5, %r1, 2; add.u32 %r3, %r3, %r5;
    mov.u32 %r6, s_mem; add.u32 %r_rd_lo, %r6, %r3;
    add.u32 %r2, %r2, 1;                // 2*w + 1
    xor.b32 %r3, %r2, %r0;              // (2*w+1) ^ g
    shl.b32 %r3, %r3, 4; add.u32 %r3, %r3, %r4; add.u32 %r3, %r3, %r5;
    add.u32 %r_rd_hi, %r6, %r3;

    // Q8 weight pointers for N = 0..7, 8..15, 16..23 (wide = 4 * dim)
    ld.param.u64 %rd0, [p_w_hc_i8];
    cvt.u64.u32 %rd_dim, %r_dim;
    shl.b64 %rd_hstr, %rd_dim, 1;       // dim * 2 (BF16 stream stride)
    shl.b32 %r2, %r_dim, 2;             // wide = 4 * dim
    mul.wide.u32 %rd1, %r0, %r2;        // g * wide
    shl.b32 %r3, %r_w, 4;               // w * 16
    shl.b32 %r4, %r1, 1; add.u32 %r3, %r3, %r4; // w * 16 + 2 * t
    cvt.u64.u32 %rd2, %r3;
    add.u64 %rd_w0, %rd0, %rd1; add.u64 %rd_w0, %rd_w0, %rd2;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 3; // 8 * wide
    add.u64 %rd_w1, %rd_w0, %rd3;
    add.u64 %rd_w2, %rd_w1, %rd3;

    mov.f32 %ac0,  0.0; mov.f32 %ac1,  0.0; mov.f32 %ac2,  0.0; mov.f32 %ac3,  0.0;
    mov.f32 %ac4,  0.0; mov.f32 %ac5,  0.0; mov.f32 %ac6,  0.0; mov.f32 %ac7,  0.0;
    mov.f32 %ac8,  0.0; mov.f32 %ac9,  0.0; mov.f32 %ac10, 0.0; mov.f32 %ac11, 0.0;
    mov.f32 %sqh,  0.0; mov.f32 %sqx,  0.0;

    mov.u32 %r_d0, 0;
{lbl}_DLOOP:
    setp.ge.u32 %p0, %r_d0, %r_dim;
    @%p0 bra {lbl}_EPI;

    // Part 1: 2 sub-steps x 4 channels = 8 channels/thread, 100% 128B full-cache-line coalesced!
    mov.u32 %r_sub, 0;
{lbl}_SLOOP:
    shl.b32 %r0, %r_sub, 6; shl.b32 %r1, %r_l16, 2; add.u32 %r4, %r0, %r1;
    add.u32 %r4, %r_d0, %r4;            // global channel d (128B contiguous across lane16=0..15!)
    shl.b32 %r0, %r_sub, 7; add.u32 %r5, %r_st0, %r0;

    @%p_val bra {lbl}_VALID_SUB;
    mov.b32 %bp0, 0; mov.b32 %bp1, 0;
    st.shared.v2.b32 [%r5 +     0], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 +  4096], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 +  8192], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 + 12288], {{%bp0, %bp1}};
    bra {lbl}_NEXT_SUB;

{lbl}_VALID_SUB:
    mul.wide.u32 %rd0, %r_mtok, %r_dim;
    cvt.u64.u32 %rd2, %r4;
    add.u64 %rd1, %rd0, %rd2;
{load_y_code}
    shl.b64 %rd5, %rd0, 3;
    shl.b64 %rd6, %rd2, 1;
    add.u64 %rd5, %rd_h, %rd5; add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd6, %rd5, %rd_hstr;
    add.u64 %rd7, %rd6, %rd_hstr;
    add.u64 %rd8, %rd7, %rd_hstr;

    ld.global.L2::256B.v2.u32 {{%r6, %r7}}, [%rd5]; shl.b32 %r8, %r6, 16; mov.b32 %h0_0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %h0_1, %r8; shl.b32 %r8, %r7, 16; mov.b32 %h0_2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %h0_3, %r8;
    ld.global.L2::256B.v2.u32 {{%r6, %r7}}, [%rd6]; shl.b32 %r8, %r6, 16; mov.b32 %h1_0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %h1_1, %r8; shl.b32 %r8, %r7, 16; mov.b32 %h1_2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %h1_3, %r8;
    ld.global.L2::256B.v2.u32 {{%r6, %r7}}, [%rd7]; shl.b32 %r8, %r6, 16; mov.b32 %h2_0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %h2_1, %r8; shl.b32 %r8, %r7, 16; mov.b32 %h2_2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %h2_3, %r8;
    ld.global.L2::256B.v2.u32 {{%r6, %r7}}, [%rd8]; shl.b32 %r8, %r6, 16; mov.b32 %h3_0, %r8; and.b32 %r8, %r6, 0xFFFF0000; mov.b32 %h3_1, %r8; shl.b32 %r8, %r7, 16; mov.b32 %h3_2, %r8; and.b32 %r8, %r7, 0xFFFF0000; mov.b32 %h3_3, %r8;

    // Stream 0
    ld.shared.f32 %cb0, [%r_cbase +  0]; ld.shared.f32 %cb1, [%r_cbase + 16];
    ld.shared.f32 %cb2, [%r_cbase + 32]; ld.shared.f32 %cb3, [%r_cbase + 48];
    mul.f32 %ou0, %ps0, %y0; mul.f32 %ou1, %ps0, %y1; mul.f32 %ou2, %ps0, %y2; mul.f32 %ou3, %ps0, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd5], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 + 0], {{%bp0, %bp1}};
    shl.b32 %r8, %bp0, 16; mov.b32 %ou0, %r8; and.b32 %r8, %bp0, 0xFFFF0000; mov.b32 %ou1, %r8;
    shl.b32 %r8, %bp1, 16; mov.b32 %ou2, %r8; and.b32 %r8, %bp1, 0xFFFF0000; mov.b32 %ou3, %r8;
    fma.rn.f32 %sqh, %ou0, %ou0, %sqh; fma.rn.f32 %sqh, %ou1, %ou1, %sqh;
    fma.rn.f32 %sqh, %ou2, %ou2, %sqh; fma.rn.f32 %sqh, %ou3, %ou3, %sqh;
    mul.f32 %xc0, %ou0, %pr0; mul.f32 %xc1, %ou1, %pr0; mul.f32 %xc2, %ou2, %pr0; mul.f32 %xc3, %ou3, %pr0;

    // Stream 1
    ld.shared.f32 %cb0, [%r_cbase +  4]; ld.shared.f32 %cb1, [%r_cbase + 20];
    ld.shared.f32 %cb2, [%r_cbase + 36]; ld.shared.f32 %cb3, [%r_cbase + 52];
    mul.f32 %ou0, %ps1, %y0; mul.f32 %ou1, %ps1, %y1; mul.f32 %ou2, %ps1, %y2; mul.f32 %ou3, %ps1, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd6], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 + 4096], {{%bp0, %bp1}};
    shl.b32 %r8, %bp0, 16; mov.b32 %ou0, %r8; and.b32 %r8, %bp0, 0xFFFF0000; mov.b32 %ou1, %r8;
    shl.b32 %r8, %bp1, 16; mov.b32 %ou2, %r8; and.b32 %r8, %bp1, 0xFFFF0000; mov.b32 %ou3, %r8;
    fma.rn.f32 %sqh, %ou0, %ou0, %sqh; fma.rn.f32 %sqh, %ou1, %ou1, %sqh;
    fma.rn.f32 %sqh, %ou2, %ou2, %sqh; fma.rn.f32 %sqh, %ou3, %ou3, %sqh;
    fma.rn.f32 %xc0, %ou0, %pr1, %xc0; fma.rn.f32 %xc1, %ou1, %pr1, %xc1;
    fma.rn.f32 %xc2, %ou2, %pr1, %xc2; fma.rn.f32 %xc3, %ou3, %pr1, %xc3;

    // Stream 2
    ld.shared.f32 %cb0, [%r_cbase +  8]; ld.shared.f32 %cb1, [%r_cbase + 24];
    ld.shared.f32 %cb2, [%r_cbase + 40]; ld.shared.f32 %cb3, [%r_cbase + 56];
    mul.f32 %ou0, %ps2, %y0; mul.f32 %ou1, %ps2, %y1; mul.f32 %ou2, %ps2, %y2; mul.f32 %ou3, %ps2, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd7], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 + 8192], {{%bp0, %bp1}};
    shl.b32 %r8, %bp0, 16; mov.b32 %ou0, %r8; and.b32 %r8, %bp0, 0xFFFF0000; mov.b32 %ou1, %r8;
    shl.b32 %r8, %bp1, 16; mov.b32 %ou2, %r8; and.b32 %r8, %bp1, 0xFFFF0000; mov.b32 %ou3, %r8;
    fma.rn.f32 %sqh, %ou0, %ou0, %sqh; fma.rn.f32 %sqh, %ou1, %ou1, %sqh;
    fma.rn.f32 %sqh, %ou2, %ou2, %sqh; fma.rn.f32 %sqh, %ou3, %ou3, %sqh;
    fma.rn.f32 %xc0, %ou0, %pr2, %xc0; fma.rn.f32 %xc1, %ou1, %pr2, %xc1;
    fma.rn.f32 %xc2, %ou2, %pr2, %xc2; fma.rn.f32 %xc3, %ou3, %pr2, %xc3;

    // Stream 3
    ld.shared.f32 %cb0, [%r_cbase + 12]; ld.shared.f32 %cb1, [%r_cbase + 28];
    ld.shared.f32 %cb2, [%r_cbase + 44]; ld.shared.f32 %cb3, [%r_cbase + 60];
    mul.f32 %ou0, %ps3, %y0; mul.f32 %ou1, %ps3, %y1; mul.f32 %ou2, %ps3, %y2; mul.f32 %ou3, %ps3, %y3;
    fma.rn.f32 %ou0, %cb0, %h0_0, %ou0; fma.rn.f32 %ou1, %cb0, %h0_1, %ou1; fma.rn.f32 %ou2, %cb0, %h0_2, %ou2; fma.rn.f32 %ou3, %cb0, %h0_3, %ou3;
    fma.rn.f32 %ou0, %cb1, %h1_0, %ou0; fma.rn.f32 %ou1, %cb1, %h1_1, %ou1; fma.rn.f32 %ou2, %cb1, %h1_2, %ou2; fma.rn.f32 %ou3, %cb1, %h1_3, %ou3;
    fma.rn.f32 %ou0, %cb2, %h2_0, %ou0; fma.rn.f32 %ou1, %cb2, %h2_1, %ou1; fma.rn.f32 %ou2, %cb2, %h2_2, %ou2; fma.rn.f32 %ou3, %cb2, %h2_3, %ou3;
    fma.rn.f32 %ou0, %cb3, %h3_0, %ou0; fma.rn.f32 %ou1, %cb3, %h3_1, %ou1; fma.rn.f32 %ou2, %cb3, %h3_2, %ou2; fma.rn.f32 %ou3, %cb3, %h3_3, %ou3;
    cvt.rn.bf16x2.f32 %bp0, %ou1, %ou0; cvt.rn.bf16x2.f32 %bp1, %ou3, %ou2;
    st.global.v2.b32 [%rd8], {{%bp0, %bp1}};
    st.shared.v2.b32 [%r5 + 12288], {{%bp0, %bp1}};
    shl.b32 %r8, %bp0, 16; mov.b32 %ou0, %r8; and.b32 %r8, %bp0, 0xFFFF0000; mov.b32 %ou1, %r8;
    shl.b32 %r8, %bp1, 16; mov.b32 %ou2, %r8; and.b32 %r8, %bp1, 0xFFFF0000; mov.b32 %ou3, %r8;
    fma.rn.f32 %sqh, %ou0, %ou0, %sqh; fma.rn.f32 %sqh, %ou1, %ou1, %sqh;
    fma.rn.f32 %sqh, %ou2, %ou2, %sqh; fma.rn.f32 %sqh, %ou3, %ou3, %sqh;
    fma.rn.f32 %xc0, %ou0, %pr3, %xc0; fma.rn.f32 %xc1, %ou1, %pr3, %xc1;
    fma.rn.f32 %xc2, %ou2, %pr3, %xc2; fma.rn.f32 %xc3, %ou3, %pr3, %xc3;

    // Exact F32 sqx + BF16 x_raw store
    fma.rn.f32 %sqx, %xc0, %xc0, %sqx; fma.rn.f32 %sqx, %xc1, %xc1, %sqx;
    fma.rn.f32 %sqx, %xc2, %xc2, %sqx; fma.rn.f32 %sqx, %xc3, %xc3, %sqx;
    cvt.rn.bf16x2.f32 %bp0, %xc1, %xc0; cvt.rn.bf16x2.f32 %bp1, %xc3, %xc2;
    shl.b64 %rd3, %rd1, 1; add.u64 %rd3, %rd_xr, %rd3;
    st.global.v2.b32 [%rd3], {{%bp0, %bp1}};

{lbl}_NEXT_SUB:
    add.u32 %r_sub, %r_sub, 1;
    setp.lt.u32 %p0, %r_sub, 2;
    @%p0 bra {lbl}_SLOOP;

    bar.sync 0;

    // Part 2: 4-stream BF16 TC MMA for hc_q8 (BM=16 -> only 12 accumulators, 3-4 CTAs/SM!)
    mov.u64 %rd0, %rd_w0; mov.u64 %rd1, %rd_w1; mov.u64 %rd2, %rd_w2;
    mov.u32 %r0, %r_rd_lo; mov.u32 %r1, %r_rd_hi;
    mov.u32 %r_sub, 0;
{lbl}_MLOOP:
    ld.shared.u32 %ma0, [%r0 +    0]; ld.shared.u32 %ma1, [%r0 + 2048];
    ld.shared.u32 %ma2, [%r1 +    0]; ld.shared.u32 %ma3, [%r1 + 2048];

    ld.global.nc.u16 %q0, [%rd0 + 0]; ld.global.nc.u16 %q1, [%rd0 + 8];
    cvt.u32.u16 %r2, %q0; bfe.s32 %s0, %r2, 0, 8; bfe.s32 %s1, %r2, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r3, %q1; bfe.s32 %s2, %r3, 0, 8; bfe.s32 %s3, %r3, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%ac0, %ac1, %ac2, %ac3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ac0, %ac1, %ac2, %ac3}};

    ld.global.nc.u16 %q0, [%rd1 + 0]; ld.global.nc.u16 %q1, [%rd1 + 8];
    cvt.u32.u16 %r2, %q0; bfe.s32 %s0, %r2, 0, 8; bfe.s32 %s1, %r2, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r3, %q1; bfe.s32 %s2, %r3, 0, 8; bfe.s32 %s3, %r3, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%ac4, %ac5, %ac6, %ac7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ac4, %ac5, %ac6, %ac7}};

    ld.global.nc.u16 %q0, [%rd2 + 0]; ld.global.nc.u16 %q1, [%rd2 + 8];
    cvt.u32.u16 %r2, %q0; bfe.s32 %s0, %r2, 0, 8; bfe.s32 %s1, %r2, 8, 8;
    cvt.rn.f32.s32 %f0, %s0; cvt.rn.f32.s32 %f1, %s1; cvt.rn.bf16x2.f32 %mb0, %f1, %f0;
    cvt.u32.u16 %r3, %q1; bfe.s32 %s2, %r3, 0, 8; bfe.s32 %s3, %r3, 8, 8;
    cvt.rn.f32.s32 %f2, %s2; cvt.rn.f32.s32 %f3, %s3; cvt.rn.bf16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%ac8, %ac9, %ac10, %ac11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%ac8, %ac9, %ac10, %ac11}};

    add.u64 %rd0, %rd0, %rd_dim; add.u64 %rd1, %rd1, %rd_dim; add.u64 %rd2, %rd2, %rd_dim;
    add.u32 %r0, %r0, 4096; add.u32 %r1, %r1, 4096;
    add.u32 %r_sub, %r_sub, 1;
    setp.lt.u32 %p0, %r_sub, 4;
    @%p0 bra {lbl}_MLOOP;

    bar.sync 0;
    add.u64 %rd_w0, %rd_w0, 128; add.u64 %rd_w1, %rd_w1, 128; add.u64 %rd_w2, %rd_w2, 128;
    add.u32 %r_d0, %r_d0, 128;
    bra {lbl}_DLOOP;

{lbl}_EPI:
    // E1: 16-lane warp-local norm-sq reductions (zero SMEM sync needed!)
    shfl.sync.bfly.b32 %f0, %sqh, 8, 0x1f, 0xffffffff; add.f32 %sqh, %sqh, %f0;
    shfl.sync.bfly.b32 %f0, %sqh, 4, 0x1f, 0xffffffff; add.f32 %sqh, %sqh, %f0;
    shfl.sync.bfly.b32 %f0, %sqh, 2, 0x1f, 0xffffffff; add.f32 %sqh, %sqh, %f0;
    shfl.sync.bfly.b32 %f0, %sqh, 1, 0x1f, 0xffffffff; add.f32 %sqh, %sqh, %f0;

    shfl.sync.bfly.b32 %f0, %sqx, 8, 0x1f, 0xffffffff; add.f32 %sqx, %sqx, %f0;
    shfl.sync.bfly.b32 %f0, %sqx, 4, 0x1f, 0xffffffff; add.f32 %sqx, %sqx, %f0;
    shfl.sync.bfly.b32 %f0, %sqx, 2, 0x1f, 0xffffffff; add.f32 %sqx, %sqx, %f0;
    shfl.sync.bfly.b32 %f0, %sqx, 1, 0x1f, 0xffffffff; add.f32 %sqx, %sqx, %f0;

    ld.param.f32 %f4, [p_eps];
    setp.eq.u32 %p0, %r_l16, 0;
    @!%p0 bra {lbl}_E2;
    shl.b32 %r0, %r_dim, 2; cvt.rn.f32.u32 %f1, %r0;
    div.rn.f32 %f0, %sqh, %f1; add.f32 %f0, %f0, %f4;
    sqrt.rn.f32 %f0, %f0; rcp.rn.f32 %f0, %f0;
    shl.b32 %r1, %r_tok, 2; mov.u32 %r2, s_mem; add.u32 %r2, %r2, 12288; add.u32 %r2, %r2, %r1;
    st.shared.f32 [%r2], %f0;

    @!%p_val bra {lbl}_E2;
    cvt.rn.f32.u32 %f2, %r_dim; rcp.approx.f32 %f2, %f2;
    fma.rn.f32 %f3, %sqx, %f2, %f4; rsqrt.approx.f32 %f3, %f3;
    ld.param.u64 %rd0, [p_inv_rms];
    cvt.u64.u32 %rd1, %r_mtok; shl.b64 %rd1, %rd1, 2; add.u64 %rd0, %rd0, %rd1;
    st.global.f32 [%rd0], %f3;

{lbl}_E2:
    // Store 8 warps x 16 x 24 MMA accumulators into s_mem[0..12288)
    shr.u32 %r0, %r_ln, 2;              // g 0..7
    and.b32 %r1, %r_ln, 3; shl.b32 %r1, %r1, 1; // 2*t
    mul.lo.u32 %r2, %r_w, 1536;
    mul.lo.u32 %r3, %r0, 96; add.u32 %r2, %r2, %r3;
    shl.b32 %r3, %r1, 2; add.u32 %r2, %r2, %r3;
    mov.u32 %r4, s_mem; add.u32 %r4, %r4, %r2;
    st.shared.v2.f32 [%r4 +   0], {{%ac0,  %ac1}};
    st.shared.v2.f32 [%r4 +  32], {{%ac4,  %ac5}};
    st.shared.v2.f32 [%r4 +  64], {{%ac8,  %ac9}};
    st.shared.v2.f32 [%r4 + 768], {{%ac2,  %ac3}};
    st.shared.v2.f32 [%r4 + 800], {{%ac6,  %ac7}};
    st.shared.v2.f32 [%r4 + 832], {{%ac10, %ac11}};
    bar.sync 0;

    // 1-pass reduction of 192 v2.f32 pairs (16x24) across 8 warps -> s_meta[16][24]
    setp.lt.u32 %p0, %r_tid, 192;
    @!%p0 bra {lbl}_E3_SYNC;
    ld.param.u64 %rd0, [p_w_hc_s];
    div.u32 %r1, %r_tid, 12;            // row 0..15
    rem.u32 %r2, %r_tid, 12; shl.b32 %r2, %r2, 1; // col 0,2..22
    mul.lo.u32 %r3, %r1, 96; shl.b32 %r4, %r2, 2; add.u32 %r3, %r3, %r4;
    mov.u32 %r5, s_mem; add.u32 %r5, %r5, %r3;
    ld.shared.v2.f32 {{%f0, %f1}}, [%r5 +     0];
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  1536]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  3072]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  4608]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  6144]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  7680]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 +  9216]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    ld.shared.v2.f32 {{%f2, %f3}}, [%r5 + 10752]; add.f32 %f0, %f0, %f2; add.f32 %f1, %f1, %f3;
    cvt.u64.u32 %rd1, %r4; add.u64 %rd1, %rd0, %rd1;
    ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd1];
    mul.f32 %f0, %f0, %f2; mul.f32 %f1, %f1, %f3;
    mov.u32 %r6, s_meta; add.u32 %r6, %r6, %r3;
    st.shared.v2.f32 [%r6], {{%f0, %f1}};
{lbl}_E3_SYNC:
    bar.sync 0;

    // E3: 1-pass parallel Sinkhorn across all 8 warps (2 tokens/warp = all 16 tokens simultaneously!)
    ld.param.u64 %rd0, [p_sb];
    ld.param.u64 %rd1, [p_pre_out];
    ld.param.u64 %rd2, [p_post_out];
    ld.param.u64 %rd3, [p_comb_out];
    ld.param.f32 %f7,  [p_hc_eps];
    ld.param.u32 %r_ks, [p_iters];
    ld.global.nc.f32 %ps0, [%rd0 + 0];
    ld.global.nc.f32 %ps1, [%rd0 + 4];
    ld.global.nc.f32 %ps2, [%rd0 + 8];
    add.u64 %rd4, %rd0, 12;

    shl.b32 %r2, %r_l16, 2;
    cvt.u64.u32 %rd5, %r2;
    shl.b32 %r5, %r_tok, 2; mov.u32 %r6, s_mem; add.u32 %r6, %r6, 12288; add.u32 %r6, %r6, %r5;
    ld.shared.f32 %sqh, [%r6];
    mul.lo.u32 %r5, %r_tok, 96; mov.u32 %r6, s_meta; add.u32 %r6, %r6, %r5;

    setp.lt.u32 %p0, %r_l16, 4;
    and.pred %p0, %p0, %p_val;
    @!%p0 bra {lbl}_SK_COMB;
    add.u32 %r7, %r6, %r2;
    ld.shared.f32 %f0, [%r7 + 0];
    add.u64 %rd6, %rd4, %rd5; ld.global.nc.f32 %f1, [%rd6 + 0];
    mul.f32 %f0, %f0, %sqh; fma.rn.f32 %f0, %f0, %ps0, %f1;
    mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0;
    add.f32 %f0, %f0, 1.0; rcp.rn.f32 %f0, %f0; add.f32 %f0, %f0, %f7;
    mul.wide.u32 %rd7, %r_mtok, 16; add.u64 %rd7, %rd1, %rd7; add.u64 %rd7, %rd7, %rd5;
    st.global.f32 [%rd7], %f0;

    ld.shared.f32 %f0, [%r7 + 16];
    ld.global.nc.f32 %f1, [%rd6 + 16];
    mul.f32 %f0, %f0, %sqh; fma.rn.f32 %f0, %f0, %ps1, %f1;
    mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0;
    add.f32 %f0, %f0, 1.0; rcp.rn.f32 %f0, %f0; add.f32 %f0, %f0, %f0;
    mul.wide.u32 %rd7, %r_mtok, 16; add.u64 %rd7, %rd2, %rd7; add.u64 %rd7, %rd7, %rd5;
    st.global.f32 [%rd7], %f0;

{lbl}_SK_COMB:
    bar.warp.sync 0xffffffff;
    add.u32 %r7, %r6, %r2;
    ld.shared.f32 %f0, [%r7 + 32];
    add.u64 %rd6, %rd4, %rd5; ld.global.nc.f32 %f1, [%rd6 + 32];
    mul.f32 %f0, %f0, %sqh; fma.rn.f32 %f0, %f0, %ps2, %f1;

    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; max.f32 %f3, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 2, 0x1f, 0xffffffff; max.f32 %f3, %f3, %f2;
    sub.f32 %f0, %f0, %f3; mul.f32 %f0, %f0, 0f3FB8AA3B; ex2.approx.f32 %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f3, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    max.f32 %f3, %f3, 0f1E3CE508; rcp.rn.f32 %f3, %f3; fma.rn.f32 %f0, %f0, %f3, %f7;

    shfl.sync.bfly.b32 %f2, %f0, 4, 0x1f, 0xffffffff; add.f32 %f3, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    add.f32 %f3, %f3, %f7; rcp.rn.f32 %f3, %f3; mul.f32 %f0, %f0, %f3;

    mov.u32 %r8, 1;
{lbl}_SIT:
    setp.ge.u32 %p1, %r8, %r_ks;
    @%p1 bra {lbl}_SWC;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f3, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    add.f32 %f3, %f3, %f7; rcp.rn.f32 %f3, %f3; mul.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f2, %f0, 4, 0x1f, 0xffffffff; add.f32 %f3, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f3, 8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    add.f32 %f3, %f3, %f7; rcp.rn.f32 %f3, %f3; mul.f32 %f0, %f0, %f3;
    add.u32 %r8, %r8, 1;
    bra {lbl}_SIT;

{lbl}_SWC:
    @!%p_val bra {lbl}_EXIT;
    mul.wide.u32 %rd7, %r_mtok, 64; add.u64 %rd7, %rd3, %rd7; add.u64 %rd7, %rd7, %rd5;
    st.global.f32 [%rd7], %f0;

{lbl}_EXIT:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        extra_params = extra_params,
        load_extra = load_extra,
        load_y_code = load_y_code,
    );
}

/// Wave K-D2 companion: Vectorized 4-elem/thr RMSNorm apply on BF16 `x_raw` + F32 `inv_rms` -> FP16 or F32 `x_out`!
/// Grid = (`ceil(dim / 512)`, `batch_m`, 1), Block = (`128`, 1, 1). Requires `dim % 4 == 0`.
fn emit_rmsnorm_apply_bf16(out: &mut String, entry: &str, lbl: &str, f16_out: bool) {
    let out_shift = if f16_out { 1 } else { 2 };
    let store_out = if f16_out {
        "    cvt.rn.f16x2.f32 %bp0, %f1, %f0; cvt.rn.f16x2.f32 %bp1, %f3, %f2;\n\
         \x20   st.global.v2.b32 [%rd7], {%bp0, %bp1};"
    } else {
        "    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_x_raw_bf16,
    .param .u64 p_inv_rms,
    .param .u64 p_w_norm,
    .param .u64 p_x_out,
    .param .u32 p_dim
)
{{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .b32 %bp<2>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<9>;

    ld.param.u64 %rd0, [p_x_raw_bf16];
    ld.param.u64 %rd1, [p_inv_rms];
    ld.param.u64 %rd2, [p_w_norm];
    ld.param.u64 %rd3, [p_x_out];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9;
    mov.u32 %r2, %tid.x;   shl.b32 %r2, %r2, 2;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0; @%p0 bra {lbl}_EX;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f8, [%rd4];

    mul.wide.u32 %rd4, %r3, %r0; cvt.u64.u32 %rd5, %r1; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 1; add.u64 %rd6, %rd0, %rd6;
    ld.global.nc.v2.u32 {{%r4, %r5}}, [%rd6];
    shl.b32 %r6, %r4, 16; mov.b32 %f0, %r6; and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16; mov.b32 %f2, %r6; and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;

    shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd5];
    mul.f32 %f0, %f0, %f8; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f8; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f8; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f8; mul.f32 %f3, %f3, %f7;

    shl.b64 %rd7, %rd4, {out_shift}; add.u64 %rd7, %rd3, %rd7;
{store_out}

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        out_shift = out_shift,
        store_out = store_out,
    );
}

/// Wave K-F6c (Lean 4 Spark Theorem 54.2): Fused `RMSNorm(x_raw_bf16, inv_rms, w_norm)` ->
/// optional `d_x_f16` store (`p_x_f16 == 0` skips DRAM store on non-CSA/non-indexer Attn layers!)
/// + DUAL `Had128(x_f16 * suh_{1,2})` + row-wise dynamic E4M3 quantization (`K <= 5120`, `20,544 B` SMEM -> `4` CTAs/SM!).
/// `0-ULP` bit-identical to `dsv41_rmsnorm_apply_bf16_to_f16` + 2x `dsv41_had128_to_e4m3_f16`!
/// Grid = (`batch_m`, 1, 1), Block = (`256`, 1, 1).
fn emit_rmsnorm_had128_pair_to_e4m3_bf16(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_rmsnorm_had128_pair_to_e4m3_bf16(
    .param .u64 p_x_raw_bf16,
    .param .u64 p_inv_rms,
    .param .u64 p_w_norm,
    .param .u64 p_x_f16,
    .param .u64 p_suh1,
    .param .u64 p_suh2,
    .param .u64 p_out1_e4m3,
    .param .u64 p_sc1,
    .param .u64 p_out2_e4m3,
    .param .u64 p_sc2,
    .param .u32 p_chunks,
    .param .u32 p_batch_m,
    .param .f32 p_w_inv_scale
)
{{
    .shared .align 16 .u16 s_r1[5120];
    .shared .align 16 .u16 s_r2[5120];
    .shared .align 16 .f32 s_wm1[8];
    .shared .align 16 .f32 s_wm2[8];
    .reg .pred %p<4>, %p_neg, %p_xf;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b16 %e<2>;
    .reg .b32 %hx<2>, %pk;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_row, %r_chunks, %r_m, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3, %r_sm;
    .reg .u64 %rd_xr, %rd_ir, %rd_wn, %rd_xf, %rd_su1, %rd_su2, %rd_o1, %rd_sc1, %rd_o2, %rd_sc2;
    .reg .u64 %rd4, %rd5, %rd6;
    .reg .f32 %f<18>, %x<4>, %f_inv, %fm1, %fm2, %f_wi, %f_sc, %f_isc, %f_wm;

    ld.param.u32 %r_m, [p_batch_m];
    mov.u32 %r_row, %ctaid.x;
    setp.ge.u32 %p0, %r_row, %r_m;
    @%p0 bra L_RHP_EX;

    ld.param.u64 %rd_xr,  [p_x_raw_bf16];
    ld.param.u64 %rd_ir,  [p_inv_rms];
    ld.param.u64 %rd_wn,  [p_w_norm];
    ld.param.u64 %rd_xf,  [p_x_f16];
    ld.param.u64 %rd_su1, [p_suh1];
    ld.param.u64 %rd_su2, [p_suh2];
    ld.param.u64 %rd_o1,  [p_out1_e4m3];
    ld.param.u64 %rd_sc1, [p_sc1];
    ld.param.u64 %rd_o2,  [p_out2_e4m3];
    ld.param.u64 %rd_sc2, [p_sc2];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.f32 %f_wi, [p_w_inv_scale];

    setp.ne.u64 %p_xf, %rd_xf, 0;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shl.b32 %r_k, %r_chunks, 7;

    cvt.u64.u32 %rd4, %r_row; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_ir, %rd4;
    ld.global.nc.f32 %f_inv, [%rd4];

    mul.wide.u32 %rd4, %r_row, %r_k;
    shl.b64 %rd5, %rd4, 1;
    add.u64 %rd_xr, %rd_xr, %rd5;
    @%p_xf add.u64 %rd_xf, %rd_xf, %rd5;
    add.u64 %rd_o1, %rd_o1, %rd4;
    add.u64 %rd_o2, %rd_o2, %rd4;

    mov.f32 %fm1, 0.0; mov.f32 %fm2, 0.0;
    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_RHP_RED;
L_RHP_P1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd6, %rd4, 1;

    // 1. Load BF16 x_raw + F32 w_norm -> exact RMSNorm apply -> round to FP16 (0-ULP match!)
    add.u64 %rd5, %rd_xr, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    shl.b32 %r_s2, %r_s0, 16; mov.b32 %x0, %r_s2; and.b32 %r_s2, %r_s0, 0xFFFF0000; mov.b32 %x1, %r_s2;
    shl.b32 %r_s2, %r_s1, 16; mov.b32 %x2, %r_s2; and.b32 %r_s2, %r_s1, 0xFFFF0000; mov.b32 %x3, %r_s2;
    shl.b64 %rd5, %rd4, 2; add.u64 %rd5, %rd_wn, %rd5;
    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd5];
    mul.f32 %x0, %x0, %f_inv; mul.f32 %x0, %x0, %f4;
    mul.f32 %x1, %x1, %f_inv; mul.f32 %x1, %x1, %f5;
    mul.f32 %x2, %x2, %f_inv; mul.f32 %x2, %x2, %f6;
    mul.f32 %x3, %x3, %f_inv; mul.f32 %x3, %x3, %f7;
    cvt.rn.f16x2.f32 %hx0, %x1, %x0;
    cvt.rn.f16x2.f32 %hx1, %x3, %x2;
    add.u64 %rd5, %rd_xf, %rd6;
    @%p_xf st.global.v2.b32 [%rd5], {{%hx0, %hx1}};
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %x0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %x1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %x2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %x3, %h3;

    // 2. suh1 -> Had128 -> s_r1 + fm1
    add.u64 %rd5, %rd_su1, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_r1; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %fm1, %fm1, %f0;

    // 3. suh2 -> Had128 -> s_r2 + fm2
    add.u64 %rd5, %rd_su2, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    mov.u32 %r_sm, s_r2; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    st.shared.v2.u32 [%r_sm], {{%hx0, %hx1}};
    abs.f32 %f0, %f0; abs.f32 %f1, %f1; abs.f32 %f2, %f2; abs.f32 %f3, %f3;
    max.f32 %f0, %f0, %f1; max.f32 %f2, %f2, %f3; max.f32 %f0, %f0, %f2; max.f32 %fm2, %fm2, %f0;

    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra L_RHP_P1;

L_RHP_RED:
    shfl.sync.bfly.b32 %f16, %fm1, 16, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  8, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  4, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  2, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm1,  1, 0x1f, 0xffffffff; max.f32 %fm1, %fm1, %f16;
    shfl.sync.bfly.b32 %f16, %fm2, 16, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  8, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  4, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  2, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    shfl.sync.bfly.b32 %f16, %fm2,  1, 0x1f, 0xffffffff; max.f32 %fm2, %fm2, %f16;
    setp.eq.u32 %p2, %r_lane, 0;
    shl.b32 %r_tmp, %r_warp, 2;
    mov.u32 %r_sm, s_wm1; add.u32 %r_sm, %r_sm, %r_tmp; @%p2 st.shared.f32 [%r_sm], %fm1;
    mov.u32 %r_sm, s_wm2; add.u32 %r_sm, %r_sm, %r_tmp; @%p2 st.shared.f32 [%r_sm], %fm2;
    bar.sync 0;

    // Reduce s_wm1 & quantize out1_e4m3
    mov.u32 %r_sm, s_wm1;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    setp.eq.u32 %p2, %r_tid, 0;
    cvt.u64.u32 %rd6, %r_row; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd_sc1, %rd6;
    @%p2 st.global.f32 [%rd5], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_RHP_R2;
L_RHP_W1:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_r1; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_o1, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra L_RHP_W1;

L_RHP_R2:
    mov.u32 %r_sm, s_wm2;
    ld.shared.f32 %f_wm, [%r_sm +  0]; ld.shared.f32 %f16, [%r_sm +  4]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm +  8]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 12]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 16]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 20]; max.f32 %f_wm, %f_wm, %f16;
    ld.shared.f32 %f16,  [%r_sm + 24]; max.f32 %f_wm, %f_wm, %f16; ld.shared.f32 %f16, [%r_sm + 28]; max.f32 %f_wm, %f_wm, %f16;
    mul.f32 %f_sc, %f_wm, 0f3b800000; max.f32 %f_sc, %f_sc, 0f358637bd; rcp.approx.ftz.f32 %f_isc, %f_sc;
    mul.f32 %f17, %f_sc, %f_wi;
    add.u64 %rd5, %rd_sc2, %rd6;
    @%p2 st.global.f32 [%rd5], %f17;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_RHP_EX;
L_RHP_W2:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    mov.u32 %r_sm, s_r2; shl.b32 %r_tmp, %r_col, 1; add.u32 %r_sm, %r_sm, %r_tmp;
    ld.shared.v2.u32 {{%hx0, %hx1}}, [%r_sm];
    mov.b32 {{%rs0, %rs1}}, %hx0; mov.b32 {{%rs2, %rs3}}, %hx1;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;
    mul.f32 %f0, %f0, %f_isc; mul.f32 %f1, %f1, %f_isc; mul.f32 %f2, %f2, %f_isc; mul.f32 %f3, %f3, %f_isc;
    cvt.rn.satfinite.e4m3x2.f32 %e0, %f1, %f0; cvt.rn.satfinite.e4m3x2.f32 %e1, %f3, %f2;
    mov.b32 %pk, {{%e0, %e1}};
    cvt.u64.u32 %rd4, %r_col; add.u64 %rd4, %rd_o2, %rd4; st.global.u32 [%rd4], %pk;
    add.u32 %r_ch, %r_ch, 8; setp.lt.u32 %p1, %r_ch, %r_chunks; @%p1 bra L_RHP_W2;

L_RHP_EX:
    ret;
}}

"#,
        had = HAD128_INLINE_PTX,
    );
}

/// Build the complete PTX 8.4 (`sm_89+` / `sm_121`) FP8 E4M3 prefill module.
pub fn build_ptx() -> String {
    let mut out = String::with_capacity(640 * 1024);
    out.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n.extern .shared .align 64 .b8 smem[];\n\n");
    emit_f32_to_e4m3_rowwise(&mut out);
    emit_dequant_e4m3(&mut out, "dsv41_exl3_dequant_e4m3", "L_DEQ8", 0);
    emit_dequant_e4m3(&mut out, "dsv41_exl3_dequant_grouped_e4m3", "L_DEQ8G", 1);
    emit_dequant_e4m3(&mut out, "dsv41_exl3_dequant_pair_e4m3", "L_DEQ8P", 2);
    emit_e4m3_gemm_128x128_3s(&mut out, "dsv41_e4m3_gemm_tc_128x128_3s_f32", "L_E8G", false, false);
    emit_e4m3_gemm_128x128_3s(&mut out, "dsv41_e4m3_gemm_tc_128x128_3s_f16", "L_E8GH", false, true);
    emit_e4m3_gemm_128x128_3s(&mut out, "dsv41_e4m3_gemm_tc_128x128_3s_grouped_f32", "L_E8GG", true, false);
    emit_e4m3_gemm_128x128_3s(&mut out, "dsv41_e4m3_gemm_tc_128x128_3s_grouped_f16", "L_E8GGH", true, true);
    emit_e4m3_gemm_64x128_3s(&mut out, "dsv41_e4m3_gemm_tc_64x128_3s_f32", "L_E8G64", false, false);
    emit_e4m3_gemm_64x128_3s(&mut out, "dsv41_e4m3_gemm_tc_64x128_3s_f16", "L_E8G64H", false, true);
    emit_e4m3_gemm_64x128_3s(&mut out, "dsv41_e4m3_gemm_tc_64x128_3s_dual_f32", "L_E8G64D", true, false);
    emit_pf_64x64_e4m3_grouped(&mut out, "dsv41_exl3_pf_64x64_e4m3_dual_grouped_f32", "L_PF8D", true);
    emit_pf_64x64_e4m3_grouped(&mut out, "dsv41_exl3_pf_64x64_e4m3_w2_grouped_f32", "L_PF8W", false);
    emit_had128_to_e4m3(&mut out, "dsv41_had128_to_e4m3", "L_H8", false, false);
    emit_had128_to_e4m3(&mut out, "dsv41_had128_to_e4m3_f16", "L_H8F", false, true);
    emit_had128_to_e4m3(&mut out, "dsv41_had128_grouped_to_e4m3", "L_H8G", true, false);
    emit_had128_to_e4m3(&mut out, "dsv41_had128_grouped_to_e4m3_f16", "L_H8GF", true, true);
    emit_prefill_gather_pre2_e4m3(&mut out, "dsv41_prefill_gather_pre2_e4m3", "L_GPE8", 0);
    emit_prefill_gather_pre2_e4m3(&mut out, "dsv41_prefill_gather_pre2_e4m3_bf16", "L_GPE8B", 1);
    emit_prefill_gather_pre2_e4m3(&mut out, "dsv41_prefill_gather_pre2_e4m3_f16", "L_GPE8H", 2);
    emit_prefill_tok_pre2_e4m3_f16(&mut out);
    emit_swiglu_had128_to_e4m3_f16(&mut out);
    emit_post_swiglu_pre_e4m3_grouped(&mut out, "dsv41_post_swiglu_pre_e4m3_grouped", "L_SWE8", false);
    emit_post_swiglu_pre_e4m3_grouped(&mut out, "dsv41_post_swiglu_pre_e4m3_bf16_grouped", "L_SWE8B", true);
    emit_hc_q8_f16tc(&mut out, "dsv41_hc_q8_f16tc_f32", "L_HC16", false);
    emit_hc_q8_f16tc(&mut out, "dsv41_hc_q8_f16tc_bf16", "L_HC16B", true);
    emit_hc_q8_bf16tc_bf16(&mut out);
    emit_moe_reduce_k_mhc_post(&mut out, "dsv41_moe_reduce_k_mhc_post_f32", "L_MRKM", false, false, false, false);
    emit_moe_reduce_k_mhc_post(&mut out, "dsv41_moe_reduce_k_mhc_post_oop_f32", "L_MRKMO", false, false, false, true);
    emit_moe_reduce_k_mhc_post(&mut out, "dsv41_moe_reduce_k_mhc_post_bf16", "L_MRKMB", true, false, false, false);
    emit_moe_reduce_k_mhc_post(&mut out, "dsv41_moe_reduce_k_mhc_post_bf16_hbf16", "L_MRKMBH", true, true, false, false);
    emit_moe_reduce_k_mhc_post(&mut out, "dsv41_moe_reduce_k_mhc_post_bf16_hbf16_f16y", "L_MRKMBHF", true, true, true, false);
    emit_mqa_prefill_e4m3_bn32(&mut out, "dsv41_mqa_prefill_e4m3_32h_bn32_f32", "L_MQA8_32", 32, false);
    emit_mqa_prefill_e4m3_bn32(&mut out, "dsv41_mqa_prefill_e4m3_32h_bn32_f16io", "L_MQA8_32H", 32, true);
    emit_pf_128x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_128x128_e4m3_dual_grouped_f32", "L_PF128D", true, false);
    emit_pf_128x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_128x128_e4m3_w2_scatter_grouped_f32", "L_PF128W", false, false);
    emit_pf_128x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_128x128_e4m3_dual_bf16_grouped", "L_PF128DB", true, true);
    emit_pf_128x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_128x128_e4m3_w2_scatter_bf16_grouped", "L_PF128WB", false, true);
    emit_pf_256x64_e4m3_dual_bf16_grouped(&mut out);
    emit_pf_256x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_256x128_e4m3_dual_bf16_grouped", "L_PF256128DB", true);
    emit_pf_256x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_256x128_e4m3_w2_scatter_bf16_grouped", "L_PF256128WB", false);
    emit_pf_64x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_64x128_e4m3_dual_bf16_grouped", "L_PF64DB", true, true);
    emit_pf_64x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_64x128_e4m3_w2_scatter_bf16_grouped", "L_PF64WB", false, true);
    emit_pf_32x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_32x128_e4m3_dual_bf16_grouped", "L_PF32DB", true, true);
    emit_pf_32x128_e4m3_grouped(&mut out, "dsv41_exl3_pf_32x128_e4m3_w2_scatter_bf16_grouped", "L_PF32WB", false, true);
    emit_csa2_indexer_tc_f16(&mut out);
    emit_csa2_indexer_tc_f16_k16(&mut out);
    emit_rope_tail_f16(&mut out);
    emit_mqa_prefill_f16_32h_2stage(&mut out);
    emit_mqa_prefill_f16_64h_2stage(&mut out);
    emit_mqa_prefill_e4m3_32h_kv8_2stage(&mut out);
    emit_mqa_prefill_e4m3_64h_kv8_2stage(&mut out);
    emit_mqa_prefill_e4m3_32h_kv8_fast(&mut out);
    emit_mhc_sinkhorn_collapse_rmsnorm_bf16(&mut out, "dsv41_mhc_sinkhorn_collapse_rmsnorm_bf16", "L_FMB", false);
    emit_mhc_sinkhorn_collapse_rmsnorm_bf16(&mut out, "dsv41_mhc_sinkhorn_collapse_rmsnorm_bf16_f16x", "L_FMBH", true);
    emit_mhc_post_bf16(&mut out, "dsv41_mhc_post_bf16", "L_MPB", 0);
    emit_mhc_post_bf16(&mut out, "dsv41_mhc_post_bf16_f16y", "L_MPBH", 1);
    emit_mhc_post_bf16(&mut out, "dsv41_mhc_post_bf16_tp2_bf16y", "L_MPBTB", 2);
    emit_mhc_post_bf16(&mut out, "dsv41_mhc_post_bf16_tp2_f16y", "L_MPBTH", 3);
    emit_moe_reduce_k_to_bf16_f16y(&mut out);
    emit_mhc_post_hc_collapse_bf16(&mut out, "dsv41_mhc_post_hc_collapse_bf16_f16y", "L_MPHCF", 0);
    emit_mhc_post_hc_collapse_bf16(&mut out, "dsv41_mhc_post_hc_collapse_bf16_f32y", "L_MPHCS", 1);
    emit_mhc_post_hc_collapse_bf16(&mut out, "dsv41_moe_reduce_k_mhc_post_hc_collapse_bf16_hbf16_f16y", "L_MRMPHC", 2);
    emit_mhc_post_hc_collapse_bf16(&mut out, "dsv41_mhc_post_hc_collapse_bf16_tp2_bf16y", "L_MPHCTB", 3);
    emit_mhc_post_hc_collapse_bf16(&mut out, "dsv41_mhc_post_hc_collapse_bf16_tp2_f16y", "L_MPHCTH", 4);
    emit_rmsnorm_apply_bf16(&mut out, "dsv41_rmsnorm_apply_bf16_to_f16", "L_RNAH", true);
    emit_rmsnorm_apply_bf16(&mut out, "dsv41_rmsnorm_apply_bf16_to_f32", "L_RNAF", false);
    emit_rmsnorm_had128_pair_to_e4m3_bf16(&mut out);
    emit_engram_gate_bf16(&mut out);
    emit_bf16_to_f32(&mut out);
    emit_f32_to_bf16(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_dsv41_spark_fp8_is_ascii_and_complete() {
        let ptx = build_ptx();
        assert!(ptx.is_ascii(), "ptx_dsv41_spark_fp8 must be strictly ASCII");
        for sym in [
            "dsv41_f32_to_e4m3_rowwise",
            "dsv41_exl3_dequant_e4m3",
            "dsv41_exl3_dequant_grouped_e4m3",
            "dsv41_exl3_dequant_pair_e4m3",
            "dsv41_e4m3_gemm_tc_128x128_3s_f32",
            "dsv41_e4m3_gemm_tc_128x128_3s_f16",
            "dsv41_e4m3_gemm_tc_128x128_3s_grouped_f32",
            "dsv41_e4m3_gemm_tc_128x128_3s_grouped_f16",
            "dsv41_e4m3_gemm_tc_64x128_3s_f32",
            "dsv41_e4m3_gemm_tc_64x128_3s_f16",
            "dsv41_e4m3_gemm_tc_64x128_3s_dual_f32",
            "dsv41_exl3_pf_64x64_e4m3_dual_grouped_f32",
            "dsv41_exl3_pf_64x64_e4m3_w2_grouped_f32",
            "dsv41_had128_to_e4m3",
            "dsv41_had128_to_e4m3_f16",
            "dsv41_had128_grouped_to_e4m3",
            "dsv41_had128_grouped_to_e4m3_f16",
            "dsv41_prefill_gather_pre2_e4m3",
            "dsv41_prefill_gather_pre2_e4m3_bf16",
            "dsv41_prefill_gather_pre2_e4m3_f16",
            "dsv41_prefill_tok_pre2_e4m3_f16",
            "dsv41_swiglu_had128_to_e4m3_f16",
            "dsv41_post_swiglu_pre_e4m3_grouped",
            "dsv41_post_swiglu_pre_e4m3_bf16_grouped",
            "dsv41_hc_q8_f16tc_f32",
            "dsv41_hc_q8_f16tc_bf16",
            "dsv41_hc_q8_bf16tc_bf16",
            "dsv41_moe_reduce_k_mhc_post_f32",
            "dsv41_moe_reduce_k_mhc_post_oop_f32",
            "dsv41_moe_reduce_k_mhc_post_bf16",
            "dsv41_moe_reduce_k_mhc_post_bf16_hbf16",
            "dsv41_moe_reduce_k_mhc_post_bf16_hbf16_f16y",
            "dsv41_mqa_prefill_e4m3_32h_bn32_f32",
            "dsv41_mqa_prefill_e4m3_32h_bn32_f16io",
            "dsv41_exl3_pf_128x128_e4m3_dual_grouped_f32",
            "dsv41_exl3_pf_128x128_e4m3_w2_scatter_grouped_f32",
            "dsv41_exl3_pf_128x128_e4m3_dual_bf16_grouped",
            "dsv41_exl3_pf_128x128_e4m3_w2_scatter_bf16_grouped",
            "dsv41_exl3_pf_256x64_e4m3_dual_bf16_grouped",
            "dsv41_exl3_pf_256x128_e4m3_dual_bf16_grouped",
            "dsv41_exl3_pf_256x128_e4m3_w2_scatter_bf16_grouped",
            "dsv41_exl3_pf_64x128_e4m3_dual_bf16_grouped",
            "dsv41_exl3_pf_64x128_e4m3_w2_scatter_bf16_grouped",
            "dsv41_exl3_pf_32x128_e4m3_dual_bf16_grouped",
            "dsv41_exl3_pf_32x128_e4m3_w2_scatter_bf16_grouped",
            "dsv41_csa2_indexer_tc_f16_f32",
            "dsv41_csa2_indexer_tc_f16_k16",
            "dsv41_rope_tail_f16",
            "dsv41_mqa_prefill_f16_32h_2stage",
            "dsv41_mqa_prefill_f16_64h_2stage",
            "dsv41_mqa_prefill_e4m3_32h_kv8_2stage",
            "dsv41_mqa_prefill_e4m3_64h_kv8_2stage",
            "dsv41_mqa_prefill_e4m3_32h_kv8_fast",
            "dsv41_mhc_sinkhorn_collapse_rmsnorm_bf16",
            "dsv41_mhc_sinkhorn_collapse_rmsnorm_bf16_f16x",
            "dsv41_mhc_post_bf16",
            "dsv41_mhc_post_bf16_f16y",
            "dsv41_mhc_post_bf16_tp2_bf16y",
            "dsv41_mhc_post_bf16_tp2_f16y",
            "dsv41_moe_reduce_k_to_bf16_f16y",
            "dsv41_mhc_post_hc_collapse_bf16_f16y",
            "dsv41_mhc_post_hc_collapse_bf16_f32y",
            "dsv41_moe_reduce_k_mhc_post_hc_collapse_bf16_hbf16_f16y",
            "dsv41_mhc_post_hc_collapse_bf16_tp2_bf16y",
            "dsv41_mhc_post_hc_collapse_bf16_tp2_f16y",
            "dsv41_rmsnorm_apply_bf16_to_f16",
            "dsv41_rmsnorm_apply_bf16_to_f32",
            "dsv41_rmsnorm_had128_pair_to_e4m3_bf16",
            "dsv41_engram_gate_bf16",
            "dsv41_bf16_to_f32",
            "dsv41_f32_to_bf16",
        ] {
            assert!(ptx.contains(sym), "missing symbol {sym}");
        }
        // Theorem 50.1 guard: static-SMEM 32h_kv8_2stage MUST NEVER reference extern dynamic `smem`.
        let k32_start = ptx.find(".visible .entry dsv41_mqa_prefill_e4m3_32h_kv8_2stage(").unwrap();
        let k32_end = ptx[k32_start + 1..].find(".visible .entry ").map(|o| k32_start + 1 + o).unwrap_or(ptx.len());
        let k32_body = &ptx[k32_start..k32_end];
        assert!(
            !k32_body.contains("smem;") && !k32_body.contains("L_MK64_INIT_SKIP"),
            "32h_kv8_2stage static-SMEM kernel must not reference extern dynamic smem[]"
        );
    }

    #[test]
    fn ptx_dsv41_spark_fp8_ptxas_zero_spills() {
        let ptx = build_ptx();
        let tmp = std::env::temp_dir().join("cocoon_ptx_dsv41_spark_fp8_check.ptx");
        std::fs::write(&tmp, &ptx).unwrap();
        let mut checked = 0usize;
        for arch in ["sm_120", "sm_89"] {
            let Ok(out) = std::process::Command::new("ptxas")
                .args([&format!("-arch={arch}"), "-v", "-o"])
                .arg(std::env::temp_dir().join(format!("cocoon_spark_fp8_{arch}.cubin")))
                .arg(&tmp)
                .output()
            else {
                continue;
            };
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success(),
                "ptxas -arch={arch} failed:\n{stderr}"
            );
            let mut cur_entry = String::new();
            for line in stderr.lines() {
                if line.contains("Compiling entry function")
                    || line.contains("spill")
                    || line.contains("Used ")
                {
                    eprintln!("[ptxas {arch}] {line}");
                }
                if let Some(rest) = line.split("Compiling entry function '").nth(1) {
                    if let Some(name) = rest.split('\'').next() {
                        cur_entry = name.to_string();
                    }
                }
                if line.contains("Used ") && line.contains(" registers") {
                    if let Some(tok) = line.split("Used ").nth(1).and_then(|s| s.split_whitespace().next()) {
                        if let Ok(regs) = tok.parse::<u32>() {
                            let threads: u32 = if cur_entry.contains("_64h_") || cur_entry.contains("_256x128_") {
                                512
                            } else {
                                256
                            };
                            assert!(
                                regs * threads <= 65_536,
                                "CTA REGISTER OVERFLOW in {cur_entry} ({arch}): {regs} regs * {threads} thr = {} > 65536",
                                regs * threads
                            );
                        }
                    }
                }
                if line.contains("spill stores") {
                    assert!(
                        line.contains("0 bytes spill stores, 0 bytes spill loads"),
                        "REGISTER SPILL in ptx_dsv41_spark_fp8 ({arch}): {line}"
                    );
                }
            }
            checked += 1;
        }
        let _ = std::fs::remove_file(&tmp);
        if checked == 0 {
            eprintln!("[ptx_dsv41_spark_fp8] ptxas not on PATH; skipped offline spill check");
        }
    }
}
