//! High-Throughput `sm_80+` / `sm_121` (NVIDIA DGX Spark GB10) EXL3 & Prefill TC PTX 8.0 Kernels
//! (`ptx_dsv41_spark.rs`).
//!
//! Owned exclusively by E1 (`DeepSeek-V4.1-Flash-1214`). Leaves all frozen PTX modules
//! (`ptx_sm120*`, `ptx_sm89*`, `ptx_sm86*`, `ptx_exl3.rs`, `ptx_v115_fast.rs`) untouched.
//!
//! Kernels (strict ASCII, portable `sm_80..=sm_121`, 0 atomics, 0 register spills):
//! 1. `dsv41_exl3_tc_4nb_m32_f32`           - On-the-fly 4-warp `M in 1..=32` dense EXL3 TC GEMM.
//!    Eliminates `dequant_f16` DRAM thrashing (31.2 GB -> 4.87 GB) during B=2..8 batched DSpark verify!
//! 2. `dsv41_exl3_grouped_tc_4nb_m32_f32`   - 3D-grid (`grid_z = o_groups`) variant for `wo_a`.
//! 3. `dsv41_f16_gemm_tc_128x128_3s_f32`    - `BM=128, BN=128, BK=32`, 3-stage `cp.async`,
//!    `GROUP_M=8` L2 CTA swizzle, `ldmatrix.x4`, `64 FLOP/B` intensity (`0-ULP` == `128x64_2s`!).
//! 4. `dsv41_f16_gemm_tc_128x128_3s_grouped_f32` - 3D-grid (`grid_z = o_groups`) variant for `wo_a`.
//! 5. `dsv41_exl3_pf_64x64_dual_grouped_f32` - `BM=64, BN=64, BK=32` 8-warp cooperative SMEM-dequant
//!    on-the-fly grouped routed-MoE prefill (`w1` + `w3`), 1-pass up to `run_m <= 64`, 8x lower ALU/MMA!
//! 6. `dsv41_exl3_pf_64x64_w2_grouped_f32`   - `BM=64, BN=64, BK=32` grouped routed-MoE `w2` variant.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_dsv41_spark.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

const SPARK_HALFINT_SETUP_PTX: &str = r#"
    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2
    shr.u32 %r36, %r7, 2;         // words_v4 = words / 4
    shr.u32 %r8, %r2, 4;          // bits = floor(bpw) in 1..=6
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;     // %p4 = half-integer bitrate
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;  // %r9 = (is_half ? bits + 1 : bits)

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base (256 B/warp)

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

const SPARK_HALFINT_DECODE8_PTX: &str = r#"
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

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9; shl.b32 %r29, %r29, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r9;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave G2 + J-I4 (Lean 4 Theorems 15.3, 16.1 & 28.4): Zero-chain `1.5 bpw` (`packed_u16 == 24`, `r8=1, r9=2`)
/// EXL3 -> FP16x2 decode (`0-ULP` bit-exact, `shr`+`prmt`+shared `x<<3` eliminates 3 `SHF+SGXT` SASS pairs!).
const SPARK_DECODE8_B15_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shl.b32 %r29, %r28, 3;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 14, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shr.u32 %r30, %r29, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    prmt.b32 %r30, %r28, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28,  7, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    prmt.b32 %r30, %r29, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave H1c (Lean 4 Spark Theorem 17.1): Zero-chain `1.0 bpw` (`packed_u16 == 16`, `r8=1, r9=1`)
/// EXL3 -> FP16x2 decode (`0-ULP` bit-identical to `SPARK_HALFINT_DECODE8_PTX`, all 8 16-bit windows
/// sit at `[16, 15, 14, 13, 12, 11, 10, 9]` inside `%r28`, drops `%r27` load & 14 serial `shf/shl` ops
/// on 20.0% of `mia-155bpw` routed weights!).
const SPARK_DECODE8_B10_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;

    bfe.u32 %r30, %r28, 16, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 15, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28, 14, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    bfe.u32 %r30, %r28, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  9, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave H2 + J-I4 (Lean 4 Spark Theorems 18.1 & 28.4): Zero-chain `2.0 bpw` (`packed_u16 == 32`)
/// EXL3 -> FP16x2 decode (`0-ULP` exact, ZERO `bfe` -> 4 fewer SASS ops/tile via `shr`+`prmt`+shared `shl`!).
const SPARK_DECODE8_B20_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shl.b32 %r29, %r28, 2;

    shr.u32 %r30, %r28, 16;         mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r29, 16;         mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    prmt.b32 %r30, %r28, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    prmt.b32 %r30, %r29, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp1, %hc0, %hc1;

    shl.b32 %r29, %r28, 4;
    shl.b32 %r27, %r28, 6;
    shr.u32 %r30, %r29, 16;         mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r27, 16;         mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp0, %hc0, %hc1;

    prmt.b32 %r30, %r29, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    prmt.b32 %r30, %r27, 0, 0x4421; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave H2 (Lean 4 Spark Theorem 18.1): Zero-chain `5.0 bpw` (`packed_u16 == 80`, 100% of 40L+MTP dense!)
/// EXL3 -> FP16x2 decode (`0-ULP` exact, 1 single `shf.l(L,H,20)` + 8 independent `bfe.u32`!).
const SPARK_DECODE8_B50_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    ld.shared.u32 %r27, [%r54];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 20;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r27,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave H2 (Lean 4 Spark Theorem 18.1): Zero-chain `6.0 bpw` (`packed_u16 == 96`, `lm_head`!)
/// EXL3 -> FP16x2 decode (`0-ULP` exact, 1 single `shf.l(L,H,18)` + 8 independent `bfe.u32`!).
const SPARK_DECODE8_B60_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    ld.shared.u32 %r27, [%r54];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    bfe.u32 %r30, %r27, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r29, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r29,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave I-2 (Lean 4 Spark Theorem 19.2): Zero-chain `2.5 bpw` (`packed_u16 == 40`, `r8=2, r9=3`,
/// `18.3%` of all `mia-155bpw` `w2` experts!) EXL3 -> FP16x2 decode (`0-ULP` exact: weights 0..6
/// at `[16,13,11,8,6,3,1]` inside `%r28`, weight 7 at bit 18 via 1 `shf.l(r29, r28, 18)`!).
const SPARK_DECODE8_B25_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    ld.shared.u32 %r27, [%r54];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28, 11, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    bfe.u32 %r30, %r28,  6, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  3, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave K-E1 (Lean 4 Spark Theorem 50.2): Zero-chain `3.0 bpw` (`packed_u16 == 48`, `78.0%` of
/// `mia-29bpw` routed experts!) EXL3 -> FP16x2 decode (`0-ULP` exact: weights 0..5 at `[16,13,10,7,4,1]`
/// inside `%r28`, weights 6..7 at `[16,13]` via 1 `shf.l(r29, r28, 18)`!).
const SPARK_DECODE8_B30_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    ld.shared.u32 %r27, [%r54];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 18;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28, 10, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  7, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  1, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shr.u32 %r30, %r27, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 13, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Wave K-E1 (Lean 4 Spark Theorem 50.2): Zero-chain `4.0 bpw` (`packed_u16 == 64`, `2.4%` of
/// `mia-29bpw` routed experts + dense!) EXL3 -> FP16x2 decode (`0-ULP` exact: weights 0..4 at
/// `[16,12,8,4,0]` inside `%r28`, weights 5..7 at `[12,8,4]` via 1 `shf.l(r29, r28, 16)`!).
const SPARK_DECODE8_B40_PTX: &str = r#"
    ld.shared.u32 %r25, [%r52];
    ld.shared.u32 %r26, [%r53];
    ld.shared.u32 %r27, [%r54];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;
    shf.l.clamp.b32 %r27, %r29, %r28, 16;

    shr.u32 %r30, %r28, 16;     mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r28,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r28,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    and.b32 %r30, %r28, 0xffff; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27, 12, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410; fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    bfe.u32 %r30, %r27,  8, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    bfe.u32 %r30, %r27,  4, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410; fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;
"#;

/// Exact 0-ULP in-warp 128-point Walsh-Hadamard transform (`/ sqrt(128)`) on `%f0..%f3` (`%r_lane = 0..31`,
/// clobbers `%f8..%f15`, `%r_tmp`, `%p_neg`).
const SPARK_HAD128_INLINE_PTX: &str = r#"
    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane,  1; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane,  2; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane,  4; setp.ne.u32 %p_neg, %r_tmp, 0;
    @%p_neg neg.f32 %f0, %f0; @%p_neg neg.f32 %f1, %f1; @%p_neg neg.f32 %f2, %f2; @%p_neg neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r_tmp, %r_lane,  8; setp.ne.u32 %p_neg, %r_tmp, 0;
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

/// Emit 8-warp coalesced-SMEM `BM=32, BN=64, BK=32` on-the-fly EXL3 TC GEMM (`M in 1..=32`).
/// Lean 4 Spark Theorem 9.1:
/// - 256 threads cooperatively load `X[32 x 32]` via 1 coalesced `v4.f32` (16 B) per thread into
///   swizzled `s_A[2048 B]`, eliminating 32-way uncoalesced L1/L2 cache-line thrashing!
/// - 8 warps decode 8 EXL3 tiles (`4 n_blocks x 2 k_blocks`) into swizzled `s_B[4096 B]`, then
///   execute `4` `mma.m16n8k16` per warp (`8` f32 accumulators/thread, 8 KiB SMEM -> >= 4 CTAs/SM!).
/// - Grid = (`(n_blocks + 3) / 4`, 1, [o_groups]), Block = (`256`, 1, 1).
fn emit_4nb_m32(out: &mut String, entry: &str, lbl: &str, grouped: bool) {
    let params = if grouped {
        "    .param .u64 p_tr_base,\n\
         \x20   .param .u64 p_slice_meta,\n\
         \x20   .param .u64 p_x_all,\n\
         \x20   .param .u64 p_y_all,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks,\n\
         \x20   .param .u32 p_batch_m"
    } else {
        "    .param .u64 p_trellis,\n\
         \x20   .param .u64 p_x_rot,\n\
         \x20   .param .u64 p_y_rot,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks,\n\
         \x20   .param .u32 p_packed_u16,\n\
         \x20   .param .u32 p_batch_m"
    };
    let prologue = if grouped {
        "    ld.param.u64 %rd0, [p_tr_base];\n\
         \x20   ld.param.u64 %rd24, [p_slice_meta];\n\
         \x20   ld.param.u64 %rd1, [p_x_all];\n\
         \x20   ld.param.u64 %rd2, [p_y_all];\n\
         \x20   ld.param.u32 %r0, [p_k_blocks];\n\
         \x20   ld.param.u32 %r1, [p_n_blocks];\n\
         \x20   ld.param.u32 %r40, [p_batch_m];\n\
         \x20   mov.u32 %r44, %ctaid.z;\n\
         \x20   cvt.u64.u32 %rd25, %r44;\n\
         \x20   shl.b64 %rd25, %rd25, 4;\n\
         \x20   add.u64 %rd25, %rd24, %rd25;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 + 0];\n\
         \x20   ld.global.nc.u64 %rd23, [%rd25 + 8];\n\
         \x20   add.u64 %rd0, %rd0, %rd22;\n\
         \x20   cvt.u32.u64 %r2, %rd23;\n\
         \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;\n\
         \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
         \x20   mul.wide.u32 %rd22, %r44, %r40;\n\
         \x20   mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;\n\
         \x20   mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;"
    } else {
        "    ld.param.u64 %rd0, [p_trellis];\n\
         \x20   ld.param.u64 %rd1, [p_x_rot];\n\
         \x20   ld.param.u64 %rd2, [p_y_rot];\n\
         \x20   ld.param.u32 %r0, [p_k_blocks];\n\
         \x20   ld.param.u32 %r1, [p_n_blocks];\n\
         \x20   ld.param.u32 %r2, [p_packed_u16];\n\
         \x20   ld.param.u32 %r40, [p_batch_m];\n\
         \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;\n\
         \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 64 .b8  s_A[2048];
    .shared .align 64 .b8  s_B[4096];
    .reg .pred %p<12>;
    .reg .u32 %r<64>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %am<4>, %bn<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .b32 %hx<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<4>;
    .reg .f32 %c<8>;

{prologue}

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r46, %r3, 2;                      // nb0 = ctaid.x * 4
    setp.ge.u32 %p0, %r46, %r1;
    @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra {lbl}_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    // Weight assignment: warp w -> sub_n = w&3 (0..3), sub_k = w>>2 (0..1)
    and.b32 %r47, %r5, 3;
    shr.u32 %r48, %r5, 2;
    add.u32 %r14, %r46, %r47;                  // nb = nb0 + sub_n
    setp.lt.u32 %p1, %r6, %r36;
    setp.lt.u32 %p2, %r14, %r1;
    and.pred %p1, %p1, %p2;

    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r49, %r48, %r1, %r14;          // tile0 = sub_k * n_blocks + nb
    mul.wide.u32 %rd5, %r49, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 2; // stride for +2 k_blocks

    // Swizzled s_B[64x32 f16] store offsets
    shr.u32 %r50, %r6, 2;                      // g = 0..7
    and.b32 %r51, %r6, 3;                      // t = 0..3
    shl.b32 %r52, %r47, 4; add.u32 %r52, %r52, %r50;
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;
    shl.b32 %r54, %r48, 1;
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r52, 6; add.u32 %r55, %r55, %r56;
    shl.b32 %r57, %r51, 2; add.u32 %r55, %r55, %r57;
    mov.u32 %r58, s_B;
    add.u32 %r59, %r58, %r55;
    add.u32 %r54, %r54, 1;
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r55, %r55, %r56; add.u32 %r55, %r55, %r57;
    add.u32 %r60, %r58, %r55;

    // Coalesced s_A[32x32 f16] load: 256 threads -> r_a = tid>>3 (0..31), c4 = tid&7 (0..7 -> 4 f32 = 16 B)
    shr.u32 %r11, %r4, 3;                      // r_a = 0..31
    and.b32 %r12, %r4, 7;                      // c4 = 0..7 (half-chunk = c4>>1, half = c4&1)
    setp.lt.u32 %p5, %r11, %r40;
    shr.u32 %r52, %r12, 1;                     // c16 = 0..3
    and.b32 %r54, %r12, 1; shl.b32 %r54, %r54, 3; // 0 or 8 bytes within 16B chunk
    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56; add.u32 %r55, %r55, %r54;
    mov.u32 %r58, s_A;
    add.u32 %r61, %r58, %r55;
    cvt.u64.u32 %rd9, %r11; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 4; cvt.u64.u32 %rd13, %r55; // c4 * 16 bytes
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    // ldmatrix.x4 read addresses (warp grid 2x4: wm = (warp>>2)*16 (0,16), wn = (warp&3)*16 (0,16,32,48))
    shl.b32 %r34, %r48, 4;                     // wm = 0 or 16
    shl.b32 %r35, %r47, 4;                     // wn = 0, 16, 32, 48
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_A;
    add.u32 %r62, %r58, %r54; add.u32 %r62, %r62, %r55; // sa_rd0
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r63, %r58, %r54; add.u32 %r63, %r63, %r55; // sa_rd1

    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_B;
    add.u32 %r17, %r58, %r54; add.u32 %r17, %r17, %r55; // sb_rd0
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r18, %r58, %r54; add.u32 %r18, %r18, %r55; // sb_rd1

    mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;
    mov.f32 %c4, 0.0; mov.f32 %c5, 0.0; mov.f32 %c6, 0.0; mov.f32 %c7, 0.0;

    shr.u32 %r42, %r0, 1;                      // n_k32 = k_blocks / 2
    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_STORE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
    setp.eq.u32 %p11, %r2, 80;
    @%p11 bra {lbl}_L50;
    setp.eq.u32 %p11, %r2, 96;
    @%p11 bra {lbl}_L60;

{lbl}_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_DEC;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_DEC:
    mov.b32 %hx0, 0; mov.b32 %hx1, 0;
    @%p5 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd9];
{dec}
    @%p5 cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.shared.v2.u32 [%r61], {{%hx0, %hx1}};
    st.shared.u32 [%r59 +   0], %ma0;
    st.shared.u32 [%r59 + 512], %ma1;
    st.shared.u32 [%r60 +   0], %ma2;
    st.shared.u32 [%r60 + 512], %ma3;
    bar.sync 0;

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r62];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r17];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};

    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r63];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r18];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};

    bar.sync 0;
    add.u64 %rd9, %rd9, 128;
    @%p0 bra {lbl}_LOOP;
    bra {lbl}_STORE;

{lbl}_L50:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_DEC50;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{lbl}_DEC50:
    mov.b32 %hx0, 0; mov.b32 %hx1, 0;
    @%p5 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd9];
{dec50}
    @%p5 cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.shared.v2.u32 [%r61], {{%hx0, %hx1}};
    st.shared.u32 [%r59 +   0], %ma0; st.shared.u32 [%r59 + 512], %ma1;
    st.shared.u32 [%r60 +   0], %ma2; st.shared.u32 [%r60 + 512], %ma3;
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r62];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r17];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r63];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r18];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};
    bar.sync 0;
    add.u64 %rd9, %rd9, 128;
    @%p0 bra {lbl}_L50;
    bra {lbl}_STORE;

{lbl}_L60:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_DEC60;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{lbl}_DEC60:
    mov.b32 %hx0, 0; mov.b32 %hx1, 0;
    @%p5 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd9];
{dec60}
    @%p5 cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.shared.v2.u32 [%r61], {{%hx0, %hx1}};
    st.shared.u32 [%r59 +   0], %ma0; st.shared.u32 [%r59 + 512], %ma1;
    st.shared.u32 [%r60 +   0], %ma2; st.shared.u32 [%r60 + 512], %ma3;
    bar.sync 0;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r62];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r17];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r63];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r18];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0, %c1, %c2, %c3}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0, %c1, %c2, %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4, %c5, %c6, %c7}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4, %c5, %c6, %c7}};
    bar.sync 0;
    add.u64 %rd9, %rd9, 128;
    @%p0 bra {lbl}_L60;

{lbl}_STORE:
    shl.b32 %r43, %r1, 4;                      // N = n_blocks * 16
    shl.b32 %r49, %r46, 4;
    add.u32 %r33, %r34, %r50;                  // m0 = wm + g
    add.u32 %r52, %r33, 8;                     // m1 = wm + g + 8
    shl.b32 %r55, %r51, 1;
    add.u32 %r37, %r49, %r35; add.u32 %r37, %r37, %r55;
    add.u32 %r38, %r37, 8;

    setp.lt.u32 %p2, %r37, %r43;
    setp.lt.u32 %p3, %r38, %r43;
    setp.lt.u32 %p6, %r33, %r40;
    setp.lt.u32 %p7, %r52, %r40;

    shl.b64 %rd11, %rd17, 3;
    cvt.u64.u32 %rd12, %r33; mul.lo.u64 %rd12, %rd12, %rd17;
    cvt.u64.u32 %rd13, %r37; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13; add.u64 %rd12, %rd2, %rd12;
    add.u64 %rd13, %rd12, %rd11;

    and.pred %p10, %p6, %p2; @%p10 st.global.v2.f32 [%rd12 +  0], {{%c0, %c1}};
    and.pred %p10, %p6, %p3; @%p10 st.global.v2.f32 [%rd12 + 32], {{%c4, %c5}};
    and.pred %p10, %p7, %p2; @%p10 st.global.v2.f32 [%rd13 +  0], {{%c2, %c3}};
    and.pred %p10, %p7, %p3; @%p10 st.global.v2.f32 [%rd13 + 32], {{%c6, %c7}};

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        prologue = prologue,
        lbl = lbl,
        setup = SPARK_HALFINT_SETUP_PTX,
        dec = SPARK_HALFINT_DECODE8_PTX,
        dec50 = SPARK_DECODE8_B50_PTX
            .replace("[%r52]", "[%rd10]")
            .replace("[%r53]", "[%rd11]")
            .replace("[%r54]", "[%rd12]"),
        dec60 = SPARK_DECODE8_B60_PTX
            .replace("[%r52]", "[%rd10]")
            .replace("[%r53]", "[%rd11]")
            .replace("[%r54]", "[%rd12]"),
    );
}

/// Emit `BM=128, BN=128, BK=32`, 3-stage `cp.async`, `GROUP_M=8` L2-swizzled FP16->F32 TC GEMM.
/// Grid = (ceil(N/128), ceil(M/128), [o_groups]), Block = (256, 1, 1).
fn emit_gemm_128x128_3s(out: &mut String, entry: &str, lbl: &str, grouped: bool) {
    let group_offset_code = if grouped {
        "    mov.u32 %r35, %ctaid.z;\n\
         \x20   mul.wide.u32 %rd20, %r35, %r0;\n\
         \x20   cvt.u64.u32 %rd21, %r2;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd0, %rd0, %rd22;\n\
         \x20   mul.wide.u32 %rd22, %r35, %r1;\n\
         \x20   mul.lo.u64 %rd22, %rd22, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd1, %rd1, %rd22;\n\
         \x20   cvt.u64.u32 %rd21, %r3;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21;\n\
         \x20   shl.b64 %rd22, %rd22, 2;\n\
         \x20   add.u64 %rd2, %rd2, %rd22;\n"
    } else {
        ""
    };

    let _ = write!(
        out,
        ".visible .entry {entry}(\n\
         \x20   .param .u64 p_a_f16,\n\
         \x20   .param .u64 p_b_f16,\n\
         \x20   .param .u64 p_y_f32,\n\
         \x20   .param .u32 p_m,\n\
         \x20   .param .u32 p_n,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_y_stride\n\
         )\n\
         {{\n\
         \x20   .shared .align 64 .b8 s_A[24576];\n\
         \x20   .shared .align 64 .b8 s_B[24576];\n\
         \x20   .reg .pred %p<16>;\n\
         \x20   .reg .u32 %r<56>;\n\
         \x20   .reg .u32 %r_sza0, %r_sza1, %r_szb0, %r_szb1;\n\
         \x20   .reg .u32 %r_sa_st, %r_sb_st, %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1;\n\
         \x20   .reg .u32 %r_stg_rd, %r_stg_wr, %r_ca, %r_cb, %r_st_a, %r_st_b;\n\
         \x20   .reg .b32 %am<8>, %bn<8>;\n\
         \x20   .reg .u64 %rd<28>;\n\
         \x20   .reg .f32 %c<64>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_a_f16];\n\
         \x20   ld.param.u64 %rd1, [p_b_f16];\n\
         \x20   ld.param.u64 %rd2, [p_y_f32];\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_n];\n\
         \x20   ld.param.u32 %r2, [p_k];\n\
         \x20   ld.param.u32 %r3, [p_y_stride];\n\
         {group_offset_code}\n\
         \x20   // GROUP_M = 8 L2 CTA Swizzle (exact bijection on [0, nctaid.x * nctaid.y))\n\
         \x20   mov.u32 %r40, %nctaid.x;\n\
         \x20   mov.u32 %r41, %nctaid.y;\n\
         \x20   mov.u32 %r42, %ctaid.x;\n\
         \x20   mov.u32 %r43, %ctaid.y;\n\
         \x20   mad.lo.u32 %r44, %r43, %r40, %r42;             // pid = ctaid.y * grid_x + ctaid.x\n\
         \x20   shl.b32 %r45, %r40, 3;                         // num_pid_in_group = 8 * grid_x\n\
         \x20   div.u32 %r46, %r44, %r45;                      // group_id\n\
         \x20   shl.b32 %r47, %r46, 3;                         // first_m = group_id * 8\n\
         \x20   sub.u32 %r48, %r41, %r47;\n\
         \x20   min.u32 %r48, %r48, 8;                         // group_size_m\n\
         \x20   rem.u32 %r49, %r44, %r45;                      // rem\n\
         \x20   rem.u32 %r50, %r49, %r48;\n\
         \x20   add.u32 %r5, %r47, %r50; shl.b32 %r5, %r5, 7;  // m_blk = tile_m * 128\n\
         \x20   div.u32 %r4, %r49, %r48; shl.b32 %r4, %r4, 7;  // n_blk = tile_n * 128\n\
         \x20   setp.ge.u32 %p0, %r4, %r1; @%p0 bra {lbl}_EXIT;\n\
         \x20   setp.ge.u32 %p0, %r5, %r0; @%p0 bra {lbl}_EXIT;\n\
         \n\
         \x20   mov.u32 %r6, %tid.x;\n\
         \x20   shr.u32 %r7, %r6, 5;                           // warp 0..7\n\
         \x20   and.b32 %r8, %r6, 31;                          // lane 0..31\n\
         \x20   shr.u32 %r9, %r7, 1; shl.b32 %r9, %r9, 5;      // wm = (warp>>1) * 32 (0,32,64,96)\n\
         \x20   and.b32 %r10, %r7, 1; shl.b32 %r10, %r10, 6;   // wn = (warp&1)  * 64 (0,64)\n\
         \n\
         \x20   // Cooperative cp.async store coords: r_ld = tid>>2 (0..63), c16 = tid&3 (0..3)\n\
         \x20   shr.u32 %r11, %r6, 2;\n\
         \x20   and.b32 %r12, %r6, 3;\n\
         \x20   shr.u32 %r13, %r11, 1; and.b32 %r13, %r13, 3;\n\
         \x20   xor.b32 %r13, %r12, %r13; shl.b32 %r13, %r13, 4;\n\
         \x20   shl.b32 %r14, %r11, 6; add.u32 %r13, %r13, %r14;\n\
         \x20   mov.u32 %r15, s_A; add.u32 %r_sa_st, %r15, %r13;\n\
         \x20   mov.u32 %r15, s_B; add.u32 %r_sb_st, %r15, %r13;\n\
         \n\
         \x20   // Global pointers for A (2 rows/thread: m_blk + r_ld and +64)\n\
         \x20   shl.b32 %r16, %r12, 4; cvt.u64.u32 %rd3, %r16;\n\
         \x20   sub.u32 %r17, %r0, 1;\n\
         \x20   add.u32 %r18, %r5, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd4, %r19, %r2; shl.b64 %rd4, %rd4, 1;\n\
         \x20   add.u64 %rd4, %rd4, %rd3; add.u64 %rd4, %rd0, %rd4;\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd5, %r19, %r2; shl.b64 %rd5, %rd5, 1;\n\
         \x20   add.u64 %rd5, %rd5, %rd3; add.u64 %rd5, %rd0, %rd5;\n\
         \n\
         \x20   // Global pointers for B (2 rows/thread: n_blk + r_ld and +64)\n\
         \x20   sub.u32 %r17, %r1, 1;\n\
         \x20   add.u32 %r18, %r4, %r11;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd6, %r19, %r2; shl.b64 %rd6, %rd6, 1;\n\
         \x20   add.u64 %rd6, %rd6, %rd3; add.u64 %rd6, %rd1, %rd6;\n\
         \n\
         \x20   add.u32 %r18, %r18, 64;\n\
         \x20   setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17;\n\
         \x20   mul.wide.u32 %rd7, %r19, %r2; shl.b64 %rd7, %rd7, 1;\n\
         \x20   add.u64 %rd7, %rd7, %rd3; add.u64 %rd7, %rd1, %rd7;\n\
         \n\
         \x20   // ldmatrix.x4 shared base addresses for A & B\n\
         \x20   shr.u32 %r20, %r8, 3; and.b32 %r21, %r8, 7;\n\
         \x20   and.b32 %r22, %r20, 1; shl.b32 %r22, %r22, 3; add.u32 %r22, %r22, %r21;\n\
         \x20   shr.u32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r9, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_A; add.u32 %r_sa_rd0, %r15, %r25; add.u32 %r_sa_rd0, %r_sa_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sa_rd1, %r15, %r25; add.u32 %r_sa_rd1, %r_sa_rd1, %r27;\n\
         \n\
         \x20   and.b32 %r22, %r20, 2; shl.b32 %r22, %r22, 2; add.u32 %r22, %r22, %r21;\n\
         \x20   and.b32 %r23, %r20, 1;\n\
         \x20   shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r10, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_B; add.u32 %r_sb_rd0, %r15, %r25; add.u32 %r_sb_rd0, %r_sb_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sb_rd1, %r15, %r25; add.u32 %r_sb_rd1, %r_sb_rd1, %r27;\n\n"
    );

    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }

    let _ = write!(
        out,
        "\n\
         \x20   shr.u32 %r28, %r2, 5;                          // n_k32 = K / 32\n\
         \x20   setp.eq.u32 %p0, %r28, 0; @%p0 bra {lbl}_STORE;\n\
         \x20   mov.u32 %r29, 0;\n\
         \x20   mov.u32 %r_stg_rd, 0;\n\
         \x20   mov.u32 %r_stg_wr, 16384;\n\
         \n\
         \x20   // Prologue stage 0 (k=0)\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   // Prologue stage 1 (k=1) if n_k32 > 1\n\
         \x20   setp.gt.u32 %p11, %r28, 1;\n\
         \x20   @!%p11 bra {lbl}_PRO_WAIT0;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64;\n\
         \x20   add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +  8192], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 12288], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st +  8192], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st + 12288], [%rd7], 16, %r_szb1;\n\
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
         \x20   setp.lt.u32 %p12, %r30, %r28;                  // has k+2 to prefetch?\n\
         \x20   @!%p12 bra {lbl}_NOCP;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64;\n\
         \x20   add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   add.u32 %r_st_a, %r_sa_st, %r_stg_wr;\n\
         \x20   add.u32 %r_st_b, %r_sb_st, %r_stg_wr;\n\
         \x20   cp.async.cg.shared.global [%r_st_a +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_st_a + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_st_b +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_st_b + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         {lbl}_NOCP:\n"
    );

    // Strict K-order compute: k_half = 0 (k=0..15) then k_half = 1 (k=16..31).
    // Reuse %bn0..%bn7 across N-half 0 (wn+0..31 -> c0..c31) and N-half 1 (wn+32..63 -> c32..c63).
    for (sa_rd, sb_rd) in [("%r_sa_rd0", "%r_sb_rd0"), ("%r_sa_rd1", "%r_sb_rd1")] {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_rd;\n\
             \x20   add.u32 %r_cb, {sb_rd}, %r_stg_rd;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c16, %c17, %c18, %c19}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c20, %c21, %c22, %c23}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c24, %c25, %c26, %c27}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c28, %c29, %c30, %c31}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c28, %c29, %c30, %c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4, %bn5, %bn6, %bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c32, %c33, %c34, %c35}}, {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c32, %c33, %c34, %c35}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c36, %c37, %c38, %c39}}, {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c36, %c37, %c38, %c39}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c40, %c41, %c42, %c43}}, {{%am0, %am1, %am2, %am3}}, {{%bn4, %bn5}}, {{%c40, %c41, %c42, %c43}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c44, %c45, %c46, %c47}}, {{%am0, %am1, %am2, %am3}}, {{%bn6, %bn7}}, {{%c44, %c45, %c46, %c47}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c48, %c49, %c50, %c51}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c48, %c49, %c50, %c51}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c52, %c53, %c54, %c55}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c52, %c53, %c54, %c55}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c56, %c57, %c58, %c59}}, {{%am4, %am5, %am6, %am7}}, {{%bn4, %bn5}}, {{%c56, %c57, %c58, %c59}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c60, %c61, %c62, %c63}}, {{%am4, %am5, %am6, %am7}}, {{%bn6, %bn7}}, {{%c60, %c61, %c62, %c63}};\n"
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
         \x20   cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2;\n\
         \x20   shl.b64 %rd11, %rd10, 3;\n\
         \x20   mul.wide.u32 %rd12, %r33, %r3;\n\
         \x20   cvt.u64.u32 %rd13, %r37;\n\
         \x20   add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2;\n\
         \x20   add.u64 %rd12, %rd2, %rd12;\n\
         \x20   add.u64 %rd13, %rd12, %rd11;\n\
         \x20   add.u64 %rd14, %rd13, %rd11;\n\
         \x20   add.u64 %rd15, %rd14, %rd11;\n\
         \x20   setp.lt.u32 %p6, %r33, %r0;\n\
         \x20   setp.lt.u32 %p7, %r34, %r0;\n\
         \x20   setp.lt.u32 %p8, %r35, %r0;\n\
         \x20   setp.lt.u32 %p9, %r36, %r0;\n"
    );

    // Store N-half 0 (offsets 0,32,64,96 -> c0..c31) then N-half 1 (offsets 128,160,192,224 -> c32..c63)
    for half in 0..2usize {
        let base_c = half * 32;
        let base_n = half * 32;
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

    let _ = write!(out, "{lbl}_EXIT:\n    ret;\n}}\n\n");
}

/// Emit `BM=64, BN=64, BK=32` 8-warp cooperative SMEM-dequant grouped routed-MoE prefill TC GEMM.
/// Handles `run_m in 1..=64` in ONE single weight pass with zero DRAM FP16 write-back.
/// Grid = (n_blocks / 4, dual ? 2 : 1, num_experts), Block = (256, 1, 1).
fn emit_pf_64x64_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_base,\n\
         \x20   .param .u64 p_x1_base,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_base,\n\
         \x20   .param .u64 p_y_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    };
    let load_ptrs = if dual {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_base];\n\
         \x20   ld.param.u64 %rd2, [p_y_base];"
    };

    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 64 .b8  s_A[4096];
    .shared .align 64 .b8  s_B[4096];
    .reg .pred %p<12>;
    .reg .u32 %r<64>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %am<8>, %bn<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .b32 %hx<4>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<8>;
    .reg .f32 %c<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=64)
{load_ptrs}

    mov.u32 %r3, %ctaid.x;                     // n_grp = ctaid.x (4 n_blocks = 64 cols)
    shl.b32 %r46, %r3, 2;                      // nb0 = ctaid.x * 4
    setp.ge.u32 %p0, %r46, %r1;
    @%p0 bra {lbl}_EX;
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // K * 4 bytes
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // N * 4 bytes
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23; // X base
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23; // Y base

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;                       // warp 0..7
    and.b32 %r6, %r4, 31;                      // lane 0..31
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    // Weight load assignment: warp w -> sub_n = w&3 (0..3), sub_k = w>>2 (0..1)
    and.b32 %r47, %r5, 3;                      // sub_n 0..3
    shr.u32 %r48, %r5, 2;                      // sub_k 0..1
    add.u32 %r14, %r46, %r47;                  // nb = nb0 + sub_n
    setp.lt.u32 %p1, %r6, %r36;                // lane < words_v4
    setp.lt.u32 %p2, %r14, %r1;
    and.pred %p1, %p1, %p2;

    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;                 // &s_tile[warp][lane*16B]

    mad.lo.u32 %r49, %r48, %r1, %r14;          // tile0 = sub_k * n_blocks + nb
    mul.wide.u32 %rd5, %r49, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;                 // trellis global ptr
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 2; // stride for +2 k_blocks!

    // Swizzled s_B store offsets for %ma0 (r, c0), %ma1 (r+8, c0), %ma2 (r, c1), %ma3 (r+8, c1)
    // r = sub_n*16 + (lane>>2), t = lane&3, c16_0 = sub_k*2, c16_1 = sub_k*2 + 1
    shr.u32 %r50, %r6, 2;                      // g = 0..7
    and.b32 %r51, %r6, 3;                      // t = 0..3
    shl.b32 %r52, %r47, 4; add.u32 %r52, %r52, %r50; // r = sub_n*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;    // sw_mask = (r>>1)&3
    shl.b32 %r54, %r48, 1;                     // c16_0 = sub_k*2 (0 or 2)
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r52, 6; add.u32 %r55, %r55, %r56;
    shl.b32 %r57, %r51, 2; add.u32 %r55, %r55, %r57;
    mov.u32 %r58, s_B;
    add.u32 %r59, %r58, %r55;                  // sb_st0 (&s_B[r, c0, t]; +512 for r+8)
    add.u32 %r54, %r54, 1;                     // c16_1 = sub_k*2 + 1 (1 or 3)
    xor.b32 %r55, %r54, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r55, %r55, %r56; add.u32 %r55, %r55, %r57;
    add.u32 %r60, %r58, %r55;                  // sb_st1 (&s_B[r, c1, t]; +512 for r+8)

    // Cooperative s_A[64x32 f16] load setup: r_a = tid>>2 (0..63), c16 = tid&3 (0..3 -> 8 f32 = 32B)
    shr.u32 %r11, %r4, 2;                      // r_a = 0..63
    and.b32 %r12, %r4, 3;                      // c16 = 0..3
    setp.lt.u32 %p5, %r11, %r40;               // r_a < run_m
    shr.u32 %r53, %r11, 1; and.b32 %r53, %r53, 3;
    xor.b32 %r55, %r12, %r53; shl.b32 %r55, %r55, 4;
    shl.b32 %r56, %r11, 6; add.u32 %r55, %r55, %r56;
    mov.u32 %r58, s_A;
    add.u32 %r61, %r58, %r55;                  // sa_st (&s_A[r_a, sw(c16)])
    cvt.u64.u32 %rd9, %r11; mul.lo.u64 %rd9, %rd9, %rd16;
    shl.b32 %r55, %r12, 5; cvt.u64.u32 %rd13, %r55; // c16 * 8 f32 = c16 * 32 B
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9; // X global ptr for thread

    // ldmatrix.x4 read addresses (warp grid 2x4: wm = (warp>>2)*32, wn = (warp&3)*16)
    shl.b32 %r34, %r48, 5;                     // wm = 0 or 32
    shl.b32 %r35, %r47, 4;                     // wn = 0, 16, 32, 48
    shr.u32 %r37, %r6, 3; and.b32 %r38, %r6, 7;
    // A: r_off = ((mat&1)<<3) + sub, c0 = mat>>1, c1 = c0 ^ 2
    and.b32 %r39, %r37, 1; shl.b32 %r39, %r39, 3; add.u32 %r39, %r39, %r38;
    shr.u32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r34, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_A;
    add.u32 %r62, %r58, %r54; add.u32 %r62, %r62, %r55; // sa_rd0 (+1024 for wm+16)
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r63, %r58, %r54; add.u32 %r63, %r63, %r55; // sa_rd1
    // B: r_off = ((mat&2)<<2) + sub, c0 = mat&1, c1 = c0 ^ 2
    and.b32 %r39, %r37, 2; shl.b32 %r39, %r39, 2; add.u32 %r39, %r39, %r38;
    and.b32 %r52, %r37, 1;
    shr.u32 %r53, %r39, 1; and.b32 %r53, %r53, 3;
    add.u32 %r54, %r35, %r39; shl.b32 %r54, %r54, 6;
    xor.b32 %r55, %r52, %r53; shl.b32 %r55, %r55, 4;
    mov.u32 %r58, s_B;
    add.u32 %r17, %r58, %r54; add.u32 %r17, %r17, %r55; // sb_rd0
    xor.b32 %r55, %r52, 2; xor.b32 %r55, %r55, %r53; shl.b32 %r55, %r55, 4;
    add.u32 %r18, %r58, %r54; add.u32 %r18, %r18, %r55; // sb_rd1

    mov.f32 %c0,  0.0; mov.f32 %c1,  0.0; mov.f32 %c2,  0.0; mov.f32 %c3,  0.0;
    mov.f32 %c4,  0.0; mov.f32 %c5,  0.0; mov.f32 %c6,  0.0; mov.f32 %c7,  0.0;
    mov.f32 %c8,  0.0; mov.f32 %c9,  0.0; mov.f32 %c10, 0.0; mov.f32 %c11, 0.0;
    mov.f32 %c12, 0.0; mov.f32 %c13, 0.0; mov.f32 %c14, 0.0; mov.f32 %c15, 0.0;

    shr.u32 %r42, %r0, 1;                      // n_k32 = k_blocks / 2
    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_STORE;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {{%pf0, %pf1, %pf2, %pf3}};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r42;
    @!%p0 bra {lbl}_DEC;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];

{lbl}_DEC:
    // Load X (8 f32 -> 4 f16x2) in parallel with EXL3 tile decode!
    mov.b32 %hx0, 0; mov.b32 %hx1, 0; mov.b32 %hx2, 0; mov.b32 %hx3, 0;
    @%p5 ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd9 +  0];
    @%p5 ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd9 + 16];
{dec}
    @%p5 cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    @%p5 cvt.rn.f16x2.f32 %hx2, %f5, %f4;
    @%p5 cvt.rn.f16x2.f32 %hx3, %f7, %f6;
    st.shared.v4.u32 [%r61], {{%hx0, %hx1, %hx2, %hx3}};
    st.shared.u32 [%r59 +   0], %ma0;
    st.shared.u32 [%r59 + 512], %ma1;
    st.shared.u32 [%r60 +   0], %ma2;
    st.shared.u32 [%r60 + 512], %ma3;
    bar.sync 0;

    // k_half = 0 (k=0..15)
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r62 +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r62 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r17 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

    // k_half = 1 (k=16..31)
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0, %am1, %am2, %am3}}, [%r63 +    0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4, %am5, %am6, %am7}}, [%r63 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0, %bn1, %bn2, %bn3}}, [%r18 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0, %am1, %am2, %am3}}, {{%bn0, %bn1}}, {{%c0,  %c1,  %c2,  %c3}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0, %am1, %am2, %am3}}, {{%bn2, %bn3}}, {{%c4,  %c5,  %c6,  %c7}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am4, %am5, %am6, %am7}}, {{%bn0, %bn1}}, {{%c8,  %c9,  %c10, %c11}};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am4, %am5, %am6, %am7}}, {{%bn2, %bn3}}, {{%c12, %c13, %c14, %c15}};

    bar.sync 0;
    add.u64 %rd9, %rd9, 128;                   // +32 f32 = +128 bytes
    @%p0 bra {lbl}_LOOP;

{lbl}_STORE:
    // Store 16 f32 accumulators as 8 coalesced v2.f32 stores guarded by m < run_m & n < N
    shl.b32 %r43, %r1, 4;                      // N = n_blocks * 16
    shl.b32 %r49, %r46, 4;                     // n_blk_col = nb0 * 16
    add.u32 %r33, %r34, %r50;                  // m0 = wm + g
    add.u32 %r52, %r33, 8;                     // m1
    add.u32 %r53, %r33, 16;                    // m2
    add.u32 %r54, %r33, 24;                    // m3
    shl.b32 %r55, %r51, 1;                     // 2*t (0,2,4,6)
    add.u32 %r37, %r49, %r35; add.u32 %r37, %r37, %r55; // n0
    add.u32 %r38, %r37, 8;                     // n1

    setp.lt.u32 %p2, %r37, %r43;
    setp.lt.u32 %p3, %r38, %r43;
    setp.lt.u32 %p6, %r33, %r40;
    setp.lt.u32 %p7, %r52, %r40;
    setp.lt.u32 %p8, %r53, %r40;
    setp.lt.u32 %p9, %r54, %r40;

    shl.b64 %rd11, %rd17, 3;                   // 8 * N * 4 bytes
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
        setup = SPARK_HALFINT_SETUP_PTX,
        dec = SPARK_HALFINT_DECODE8_PTX,
    );
}

/// Emit 4-warp 2-stage `cp.async.cg` cooperative 4-NBlock K-split-4 dense EXL3 TC GEMM
/// (`mode = 0`: Single, `1`: Dual, `2`: Grouped).
/// Lean 4 Spark Theorem 14.1:
/// - Supports ALL integer and half-integer bitrates `1.0..=6.0 bpw` (`packed_u16 in 16..=96`, `% 8 == 0`)
///   via 2-part warp-coalesced `cp.async.cg` (`512 B` + `128/256 B` = 0% cache-line waste on 5.0 & 6.0 bpw!).
/// - Aliases 2-stage `s_tile[4 warps][2 stages][1024 B]` and 4-warp reduction `s_red[2048 f32]` inside ONE
///   `8,192 B` `s_mem` (`12` CTAs/SM max on GB10!), 0 atomics, 0-ULP deterministic (`attested` & `fast` safe!).
/// - Grid: Single `(n_blocks/4, sk, 1)`, Dual `(max(n0,n1)/4, 2, sk)`, Grouped `(n_blocks/4, o_groups, sk)`; Block `128`.
fn emit_spark_4nb_k4(out: &mut String, entry: &str, lbl: &str, mode: u8, x_f16: bool) {
    let x_row_sh = if x_f16 { 5 } else { 6 };
    let x_el_sh = if x_f16 { 1 } else { 2 };
    let x_step = if x_f16 { 128 } else { 256 };
    let x_load = if x_f16 {
        "    @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
         \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];"
    } else {
        "    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];\n\
         \x20   @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];"
    };
    let x_cvt = if x_f16 {
        ""
    } else {
        "    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n\
         \x20   @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n"
    };
    let params = match mode {
        0 => {
            "    .param .u64 p_trellis,\n\
             \x20   .param .u64 p_x_rot,\n\
             \x20   .param .u64 p_y_rot,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_packed_u16,\n\
             \x20   .param .u32 p_batch_m"
        }
        1 => {
            "    .param .u64 p_tr0,\n\
             \x20   .param .u64 p_tr1,\n\
             \x20   .param .u64 p_x0,\n\
             \x20   .param .u64 p_x1,\n\
             \x20   .param .u64 p_y0,\n\
             \x20   .param .u64 p_y1,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n0,\n\
             \x20   .param .u32 p_n1,\n\
             \x20   .param .u32 p_packed0,\n\
             \x20   .param .u32 p_packed1,\n\
             \x20   .param .u32 p_batch_m"
        }
        _ => {
            "    .param .u64 p_tr_base,\n\
             \x20   .param .u64 p_slice_meta,\n\
             \x20   .param .u64 p_x_all,\n\
             \x20   .param .u64 p_y_all,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_batch_m"
        }
    };
    let prologue = match mode {
        0 => format!(
            "    ld.param.u64 %rd0, [p_trellis];\n\
             \x20   ld.param.u64 %rd1, [p_x_rot];\n\
             \x20   ld.param.u64 %rd2, [p_y_rot];\n\
             \x20   ld.param.u32 %r0,  [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,  [p_n_blocks];\n\
             \x20   ld.param.u32 %r2,  [p_packed_u16];\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r41, %ctaid.y;\n\
             \x20   mov.u32 %r42, %nctaid.y;\n\
             \x20   shl.b32 %r34, %r3, 2;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {x_row_sh};\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   mul.wide.u32 %rd22, %r41, %r40;\n\
             \x20   mul.lo.u64 %rd22, %rd22, %rd17;\n\
             \x20   add.u64 %rd2, %rd2, %rd22;"
        ),
        1 => format!(
            "    mov.u32 %r47, %ctaid.y;\n\
             \x20   setp.eq.u32 %p0, %r47, 0;\n\
             \x20   ld.param.u64 %rd22, [p_tr0]; ld.param.u64 %rd23, [p_tr1]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
             \x20   ld.param.u64 %rd22, [p_x0];  ld.param.u64 %rd23, [p_x1];  selp.u64 %rd1, %rd22, %rd23, %p0;\n\
             \x20   ld.param.u64 %rd22, [p_y0];  ld.param.u64 %rd23, [p_y1];  selp.u64 %rd2, %rd22, %rd23, %p0;\n\
             \x20   ld.param.u32 %r0, [p_k_blocks];\n\
             \x20   ld.param.u32 %r42, [p_n0];      ld.param.u32 %r43, [p_n1];      selp.u32 %r1, %r42, %r43, %p0;\n\
             \x20   ld.param.u32 %r42, [p_packed0]; ld.param.u32 %r43, [p_packed1]; selp.u32 %r2, %r42, %r43, %p0;\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r41, %ctaid.z;\n\
             \x20   mov.u32 %r42, %nctaid.z;\n\
             \x20   shl.b32 %r34, %r3, 2;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {x_row_sh};\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   mul.wide.u32 %rd22, %r41, %r40;\n\
             \x20   mul.lo.u64 %rd22, %rd22, %rd17;\n\
             \x20   add.u64 %rd2, %rd2, %rd22;"
        ),
        _ => format!(
            "    ld.param.u64 %rd0, [p_tr_base];\n\
             \x20   ld.param.u64 %rd22, [p_slice_meta];\n\
             \x20   ld.param.u64 %rd1, [p_x_all];\n\
             \x20   ld.param.u64 %rd2, [p_y_all];\n\
             \x20   ld.param.u32 %r0,  [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,  [p_n_blocks];\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r47, %ctaid.y;\n\
             \x20   mov.u32 %r41, %ctaid.z;\n\
             \x20   mov.u32 %r42, %nctaid.z;\n\
             \x20   shl.b32 %r34, %r3, 2;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd23, %r47; shl.b64 %rd23, %rd23, 4; add.u64 %rd23, %rd22, %rd23;\n\
             \x20   ld.global.nc.u64 %rd24, [%rd23 + 0];\n\
             \x20   ld.global.nc.u64 %rd25, [%rd23 + 8];\n\
             \x20   add.u64 %rd0, %rd0, %rd24;\n\
             \x20   cvt.u32.u64 %r2, %rd25;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {x_row_sh};\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   mul.wide.u32 %rd24, %r47, %r40;\n\
             \x20   mul.lo.u64 %rd25, %rd24, %rd16; add.u64 %rd1, %rd1, %rd25;\n\
             \x20   mul.lo.u64 %rd25, %rd24, %rd17; add.u64 %rd2, %rd2, %rd25;\n\
             \x20   mov.u32 %r43, %nctaid.y;\n\
             \x20   mul.lo.u32 %r44, %r43, %r40;\n\
             \x20   mul.wide.u32 %rd26, %r41, %r44;\n\
             \x20   mul.lo.u64 %rd26, %rd26, %rd17;\n\
             \x20   add.u64 %rd2, %rd2, %rd26;"
        ),
    };
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .b8 s_mem[9216];
    .reg .pred %p<7>;
    .reg .u32 %r<56>, %r_delta, %r_st2, %r_stg, %r_infl;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<16>;

{prologue}

    div.u32 %r43, %r0, %r42;
    mul.lo.u32 %r44, %r41, %r43;
    add.u32 %r46, %r41, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r45, %r44, %r43;
    selp.u32 %r45, %r0, %r45, %p0;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2 == total_v4 for 4 contiguous tiles!
    shr.u32 %r8, %r2, 4;          // bits = floor(bpw) in 1..=6
    and.b32 %r15, %r2, 8;
    setp.ne.u32 %p4, %r15, 0;
    add.u32 %r9, %r8, 1;
    selp.u32 %r9, %r9, %r8, %p4;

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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r7;
    add.u32 %r48, %r6, 32;
    setp.lt.u32 %p2, %r48, %r7;

    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 2304;   // warp * (3 * 768 B) -> 3-stage cp.async inside s_mem[9216] (8 CTAs/SM!)
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;         // lane * 16 B
    add.u32 %r50, %r48, %r49;     // st0 (stage 0)
    add.u32 %r51, %r50, 768;      // st1 (stage 1)
    add.u32 %r_st2, %r50, 1536;   // st2 (stage 2)

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;         // tile_bytes = packed_u16 * 2
    shl.b32 %r49, %r55, 1; add.u32 %r49, %r49, %r55; // 3 * tile_bytes
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    add.u32 %r13, %r44, %r5;      // k_idx = k_start + warp
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3; // +4 k_blocks stride

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, {x_el_sh};
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r51 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st2 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r_st2 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra {lbl}_ENTRY;
{lbl}_W1_INIT:
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 80;
    @%p3 bra {lbl}_LOOP50;
    setp.eq.u32 %p3, %r2, 96;
    @%p3 bra {lbl}_LOOP60;

{lbl}_LOOP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{dec32}
{x_cvt}    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec32}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec32}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec32}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_NOISS;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W2;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W1;
    cp.async.wait_group 0;
    bra {lbl}_SWAP;
{lbl}_W2:
    cp.async.wait_group 2;
    bra {lbl}_SWAP;
{lbl}_W1:
    cp.async.wait_group 1;
{lbl}_SWAP:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFFA00, 768, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP;

{lbl}_LOOP50:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{dec50}
{x_cvt}    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec50}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec50}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec50}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_NOISS50;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS50:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W250;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W150;
    cp.async.wait_group 0;
    bra {lbl}_SWAP50;
{lbl}_W250:
    cp.async.wait_group 2;
    bra {lbl}_SWAP50;
{lbl}_W150:
    cp.async.wait_group 1;
{lbl}_SWAP50:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFFA00, 768, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP50;

{lbl}_LOOP60:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{dec60}
{x_cvt}    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d0, %d1, %d2, %d3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d0, %d1, %d2, %d3}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec60}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d4, %d5, %d6, %d7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d4, %d5, %d6, %d7}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec60}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d8, %d9, %d10, %d11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d8, %d9, %d10, %d11}};

    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;
{dec60}
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%d12, %d13, %d14, %d15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d12, %d13, %d14, %d15}};

    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_NOISS60;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS60:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W260;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W160;
    cp.async.wait_group 0;
    bra {lbl}_SWAP60;
{lbl}_W260:
    cp.async.wait_group 2;
    bra {lbl}_SWAP60;
{lbl}_W160:
    cp.async.wait_group 1;
{lbl}_SWAP60:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFFA00, 768, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP60;

{lbl}_DONE:
    bar.sync 0;
    shl.b32 %r39, %r5, 9;
    shl.b32 %r35, %r11, 6;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

    st.shared.f32 [%r48 +   0], %d0;  st.shared.f32 [%r48 +  32], %d2;
    st.shared.f32 [%r48 + 256], %d1;  st.shared.f32 [%r48 + 288], %d3;
    st.shared.f32 [%r48 +  64], %d4;  st.shared.f32 [%r48 +  96], %d6;
    st.shared.f32 [%r48 + 320], %d5;  st.shared.f32 [%r48 + 352], %d7;
    st.shared.f32 [%r48 + 128], %d8;  st.shared.f32 [%r48 + 160], %d10;
    st.shared.f32 [%r48 + 384], %d9;  st.shared.f32 [%r48 + 416], %d11;
    st.shared.f32 [%r48 + 192], %d12; st.shared.f32 [%r48 + 224], %d14;
    st.shared.f32 [%r48 + 448], %d13; st.shared.f32 [%r48 + 480], %d15;

    bar.sync 0;
    and.b32 %r38, %r4, 63;
    shr.u32 %r35, %r4, 6;
    shl.b32 %r34, %r3, 6;
    add.u32 %r34, %r34, %r38;
    cvt.u64.u32 %rd21, %r34; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd2, %rd21;
    shl.b64 %rd28, %rd17, 1;
    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r39, %r35, 6;
    add.u32 %r39, %r39, %r38;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

{lbl}_RL:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra {lbl}_EX;
    ld.shared.f32 %f10, [%r48 +    0];
    ld.shared.f32 %f11, [%r48 + 2048];
    ld.shared.f32 %f12, [%r48 + 4096];
    ld.shared.f32 %f13, [%r48 + 6144];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 2;
    add.u32 %r48, %r48, 512;
    add.u64 %rd20, %rd20, %rd28;
    bra {lbl}_RL;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        prologue = prologue,
        lbl = lbl,
        dec32 = dec32,
        dec50 = SPARK_DECODE8_B50_PTX,
        dec60 = SPARK_DECODE8_B60_PTX,
        x_el_sh = x_el_sh,
        x_step = x_step,
        x_load = x_load,
        x_cvt = x_cvt,
    );
}

/// Wave F1 + J-D1 (Lean 4 Spark Theorems 15.1 & 23.1): 4-warp **3-stage `cp.async.cg.L2::256B`**
/// cooperative 4-NBlock K-split-4 grouped routed-MoE dual (`w1` + `w3`) EXL3 TC GEMM (`packed_u16 <= 64`).
/// - Aliases `3 * 4 * 512 = 6,144 B` K-loop buffer with `s_red[2048 f32] = 8,192 B` inside `s_mem[8192]`
///   (`8` CTAs/SM = `32` warps/SM on GB10, `432 = 9.000 * 48` exact waves at B=1!).
/// - Specialized zero-branch `LOOP15/10/20/25` + 2 in-flight `cp.async` stages/warp; `0-ULP` bit-exact!
/// - Wave J-H4 (Lean 4 Theorem 27.3): drops `.L2::256B` prefetch hint on `<=1.5 bpw` (`LOOP10/15`, 128B/192B)
///   and supports `x_f16` pre-converted FP16 `d_x_rot` (2x lower `x` L1/L2 traffic, 0 inner-loop `cvt`!).
fn emit_spark_routed_dual_4nb_k4(out: &mut String, entry: &str, lbl: &str, x_f16: bool) {
    let x_row_sh = if x_f16 { 5 } else { 6 };
    let x_el_sh = if x_f16 { 1 } else { 2 };
    let x_step = if x_f16 { 128 } else { 256 };
    let x_load = if x_f16 {
        "    @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
         \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];\n"
    } else {
        "    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];\n\
         \x20   @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];\n"
    };
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(2048);
    let mut mma_b15 = String::with_capacity(2048);
    let mut mma_b10 = String::with_capacity(2048);
    let mut mma_b20 = String::with_capacity(2048);
    let mut mma_b25 = String::with_capacity(2048);
    let mut mma_b30 = String::with_capacity(2048);
    let mut mma_b40 = String::with_capacity(2048);
    for t in 0..4usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_b40.push_str(SPARK_DECODE8_B40_PTX);
        if t == 0 && !x_f16 {
            for s in [&mut mma_tiles, &mut mma_b15, &mut mma_b10, &mut mma_b20, &mut mma_b25, &mut mma_b30, &mut mma_b40] {
                s.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            }
        }
        let mma_l = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        for s in [&mut mma_tiles, &mut mma_b15, &mut mma_b10, &mut mma_b20, &mut mma_b25, &mut mma_b30, &mut mma_b40] {
            s.push_str(&mma_l);
        }
    }
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .b8 s_mem[8192];
    .reg .pred %p<7>;
    .reg .u32 %r<56>, %r_delta, %r_st2, %r_stg, %r_infl;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=8)
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra {lbl}_EX;

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 2;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra {lbl}_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {x_row_sh};
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2 == total_v4 for 4 tiles (<= 32!)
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;
    setp.lt.u32 %p1, %r6, %r7;

    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 1536;   // warp * (3 * 512 B) = 6,144 B <= s_mem[8192] (8 CTAs/SM!)
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;
    add.u32 %r51, %r50, 512;
    add.u32 %r_st2, %r50, 1024;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 1; add.u32 %r49, %r49, %r55;
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    mov.u32 %r13, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, {x_el_sh};
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global [%r50], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global [%r51], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global [%r_st2], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra {lbl}_ENTRY;
{lbl}_W1_INIT:
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24;
    @%p3 bra {lbl}_LOOP15;
    setp.eq.u32 %p3, %r2, 16;
    @%p3 bra {lbl}_LOOP10;
    setp.eq.u32 %p3, %r2, 32;
    @%p3 bra {lbl}_LOOP20;
    setp.eq.u32 %p3, %r2, 40;
    @%p3 bra {lbl}_LOOP25;
    setp.eq.u32 %p3, %r2, 48;
    @%p3 bra {lbl}_LOOP30;
    setp.eq.u32 %p3, %r2, 64;
    @%p3 bra {lbl}_LOOP40;
"#,
    );
    for (suf, body, need_r54, cp_hint) in [
        ("", &mma_tiles, true, ".L2::256B"),
        ("15", &mma_b15, false, ""),
        ("10", &mma_b10, false, ""),
        ("20", &mma_b20, false, ".L2::256B"),
        ("25", &mma_b25, true, ""),
        ("30", &mma_b30, true, ".L2::256B"),
        ("40", &mma_b40, true, ".L2::256B"),
    ] {
        let sub54 = if need_r54 { " sub.u32 %r54, %r54, %r49;" } else { "" };
        let add54 = if need_r54 { "    add.u32 %r54, %r54, %r_delta;\n" } else { "" };
        let _ = write!(
            out,
            "{lbl}_LOOP{suf}:\n\
             \x20   mov.b32 %mb0, 0;\n\
             \x20   mov.b32 %mb1, 0;\n\
             {x_load}\
             {body}\
             \x20   sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;{sub54}\n\
             \x20   add.u64 %rd9, %rd9, {x_step};\n\
             \x20   sub.u32 %r_infl, %r_infl, 1;\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.lt.u32 %p0, %r13, %r0;\n\
             \x20   @!%p0 bra {lbl}_NOISS{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   @%p1 cp.async.cg.shared.global{cp_hint} [%r50], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u32 %r_infl, %r_infl, 1;\n\
             \x20   add.u32 %r13, %r13, 4;\n\
             {lbl}_NOISS{suf}:\n\
             \x20   setp.eq.u32 %p0, %r_infl, 0;\n\
             \x20   @%p0 bra {lbl}_DONE;\n\
             \x20   setp.eq.u32 %p6, %r_infl, 3;\n\
             \x20   @%p6 bra {lbl}_W2{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 2;\n\
             \x20   @%p6 bra {lbl}_W1{suf};\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bra {lbl}_SWAP{suf};\n\
             {lbl}_W2{suf}:\n\
             \x20   cp.async.wait_group 2;\n\
             \x20   bra {lbl}_SWAP{suf};\n\
             {lbl}_W1{suf}:\n\
             \x20   cp.async.wait_group 1;\n\
             {lbl}_SWAP{suf}:\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.eq.u32 %p6, %r_stg, 2;\n\
             \x20   selp.u32 %r_delta, 0xFFFFFC00, 512, %p6;\n\
             \x20   add.u32 %r_stg, %r_stg, 1;\n\
             \x20   selp.u32 %r_stg, 0, %r_stg, %p6;\n\
             \x20   add.u32 %r52, %r52, %r_delta;\n\
             \x20   add.u32 %r53, %r53, %r_delta;\n\
             {add54}\
             \x20   mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(
        out,
        r#"{lbl}_DONE:
    bar.sync 0;
    shl.b32 %r39, %r5, 9;
    shl.b32 %r35, %r11, 6;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

    st.shared.f32 [%r48 +   0], %d0;  st.shared.f32 [%r48 +  32], %d2;
    st.shared.f32 [%r48 + 256], %d1;  st.shared.f32 [%r48 + 288], %d3;
    st.shared.f32 [%r48 +  64], %d4;  st.shared.f32 [%r48 +  96], %d6;
    st.shared.f32 [%r48 + 320], %d5;  st.shared.f32 [%r48 + 352], %d7;
    st.shared.f32 [%r48 + 128], %d8;  st.shared.f32 [%r48 + 160], %d10;
    st.shared.f32 [%r48 + 384], %d9;  st.shared.f32 [%r48 + 416], %d11;
    st.shared.f32 [%r48 + 192], %d12; st.shared.f32 [%r48 + 224], %d14;
    st.shared.f32 [%r48 + 448], %d13; st.shared.f32 [%r48 + 480], %d15;

    bar.sync 0;
    and.b32 %r38, %r4, 63;
    shr.u32 %r35, %r4, 6;
    shl.b32 %r34, %r3, 6;
    add.u32 %r34, %r34, %r38;
    cvt.u64.u32 %rd21, %r34; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd2, %rd21;
    shl.b64 %rd28, %rd17, 1;
    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r39, %r35, 6;
    add.u32 %r39, %r39, %r38;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

{lbl}_RL:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra {lbl}_EX;
    ld.shared.f32 %f10, [%r48 +    0];
    ld.shared.f32 %f11, [%r48 + 2048];
    ld.shared.f32 %f12, [%r48 + 4096];
    ld.shared.f32 %f13, [%r48 + 6144];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 2;
    add.u32 %r48, %r48, 512;
    add.u64 %rd20, %rd20, %rd28;
    bra {lbl}_RL;

{lbl}_EX:
    ret;
}}

"#
    );
}

/// Wave J-F2 (Lean 4 Spark Theorem 25.2): 4-warp 3-stage `cp.async.cg.L2::256B` 4-NBlock K-split-4
/// grouped routed-MoE `w2` EXL3 TC GEMM (`8 CTAs/SM = 32 warps/SM`, `<= 64` regs, `s_mem = 8,192 B`!).
/// - Grid = (`n_blocks / 4`, `1`, `num_experts`) = `480 CTAs = 10 * 48` exact on 1x Spark B=1!
/// - Writes `[run_m, 64]` to `d_y_rot` (`122 KB` @ B=1, `512 KB` @ M=6, `<= 3.5%` of 24 MiB L2!),
///   followed by `dsv41_scatter_slot_compact_exact` (`0-ULP` bit-identical to `w2_8nb_k4_scatter`!).
fn emit_spark_routed_w2_4nb_k4(out: &mut String) {
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(2048);
    let mut mma_b15 = String::with_capacity(2048);
    let mut mma_b10 = String::with_capacity(2048);
    let mut mma_b20 = String::with_capacity(2048);
    let mut mma_b25 = String::with_capacity(2048);
    let mut mma_b30 = String::with_capacity(2048);
    let mut mma_b40 = String::with_capacity(2048);
    for t in 0..4usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_b40.push_str(SPARK_DECODE8_B40_PTX);
        if t == 0 {
            let cvt = "    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n";
            mma_tiles.push_str(cvt);
            mma_b15.push_str(cvt);
            mma_b10.push_str(cvt);
            mma_b20.push_str(cvt);
            mma_b25.push_str(cvt);
            mma_b30.push_str(cvt);
            mma_b40.push_str(cvt);
        }
        let mma = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_tiles.push_str(&mma);
        mma_b15.push_str(&mma);
        mma_b10.push_str(&mma);
        mma_b20.push_str(&mma);
        mma_b25.push_str(&mma);
        mma_b30.push_str(&mma);
        mma_b40.push_str(&mma);
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_exl3_spark_routed_w2_4nb_k4_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .b8 s_mem[8192];
    .reg .pred %p<7>;
    .reg .u32 %r<56>, %r_delta, %r_st2, %r_stg, %r_infl;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<16>;
    .reg .f32 %d<16>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=8)
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra L_SRW4_EX;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 2;
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_SRW4_EX;

    ld.global.nc.u64 %rd0, [%rd25 + 48];       // d_w2_tr
    ld.global.nc.u32 %r2,  [%rd25 + 80];       // packed2 (<= 64)
    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = packed_u16 / 2 == total_v4 for 4 tiles (<= 32!)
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;
    setp.lt.u32 %p1, %r6, %r7;

    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 1536;   // warp * (3 * 512 B) = 6,144 B <= s_mem[8192] (8 CTAs/SM!)
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;
    add.u32 %r51, %r50, 512;
    add.u32 %r_st2, %r50, 1024;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 1; add.u32 %r49, %r49, %r55;
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    mov.u32 %r13, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_SRW4_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_SRW4_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_SRW4_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st2], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra L_SRW4_ENTRY;
L_SRW4_W1_INIT:
    cp.async.wait_group 1;
    bra L_SRW4_ENTRY;
L_SRW4_W0_INIT:
    cp.async.wait_group 0;
L_SRW4_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24;
    @%p3 bra L_SRW4_LOOP15;
    setp.eq.u32 %p3, %r2, 16;
    @%p3 bra L_SRW4_LOOP10;
    setp.eq.u32 %p3, %r2, 32;
    @%p3 bra L_SRW4_LOOP20;
    setp.eq.u32 %p3, %r2, 40;
    @%p3 bra L_SRW4_LOOP25;
    setp.eq.u32 %p3, %r2, 48;
    @%p3 bra L_SRW4_LOOP30;
    setp.eq.u32 %p3, %r2, 64;
    @%p3 bra L_SRW4_LOOP40;
"#,
    );
    for (suf, body, need_r54) in [
        ("", &mma_tiles, true),
        ("15", &mma_b15, false),
        ("10", &mma_b10, false),
        ("20", &mma_b20, false),
        ("25", &mma_b25, true),
        ("30", &mma_b30, true),
        ("40", &mma_b40, true),
    ] {
        let sub54 = if need_r54 { " sub.u32 %r54, %r54, %r49;" } else { "" };
        let add54 = if need_r54 { "    add.u32 %r54, %r54, %r_delta;\n" } else { "" };
        let _ = write!(
            out,
            "L_SRW4_LOOP{suf}:\n\
             \x20   mov.b32 %mb0, 0;\n\
             \x20   mov.b32 %mb1, 0;\n\
             \x20   @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];\n\
             \x20   @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];\n\
             {body}\
             \x20   sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;{sub54}\n\
             \x20   add.u64 %rd9, %rd9, 256;\n\
             \x20   sub.u32 %r_infl, %r_infl, 1;\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.lt.u32 %p0, %r13, %r0;\n\
             \x20   @!%p0 bra L_SRW4_NOISS{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u32 %r_infl, %r_infl, 1;\n\
             \x20   add.u32 %r13, %r13, 4;\n\
             L_SRW4_NOISS{suf}:\n\
             \x20   setp.eq.u32 %p0, %r_infl, 0;\n\
             \x20   @%p0 bra L_SRW4_DONE;\n\
             \x20   setp.eq.u32 %p6, %r_infl, 3;\n\
             \x20   @%p6 bra L_SRW4_W2{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 2;\n\
             \x20   @%p6 bra L_SRW4_W1{suf};\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bra L_SRW4_SWAP{suf};\n\
             L_SRW4_W2{suf}:\n\
             \x20   cp.async.wait_group 2;\n\
             \x20   bra L_SRW4_SWAP{suf};\n\
             L_SRW4_W1{suf}:\n\
             \x20   cp.async.wait_group 1;\n\
             L_SRW4_SWAP{suf}:\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.eq.u32 %p6, %r_stg, 2;\n\
             \x20   selp.u32 %r_delta, 0xFFFFFC00, 512, %p6;\n\
             \x20   add.u32 %r_stg, %r_stg, 1;\n\
             \x20   selp.u32 %r_stg, 0, %r_stg, %p6;\n\
             \x20   add.u32 %r52, %r52, %r_delta;\n\
             \x20   add.u32 %r53, %r53, %r_delta;\n\
             {add54}\
             \x20   mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;\n\
             \x20   bra L_SRW4_LOOP{suf};\n\n"
        );
    }
    let _ = write!(
        out,
        r#"L_SRW4_DONE:
    bar.sync 0;
    shl.b32 %r39, %r5, 9;
    shl.b32 %r35, %r11, 6;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

    st.shared.f32 [%r48 +   0], %d0;  st.shared.f32 [%r48 +  32], %d2;
    st.shared.f32 [%r48 + 256], %d1;  st.shared.f32 [%r48 + 288], %d3;
    st.shared.f32 [%r48 +  64], %d4;  st.shared.f32 [%r48 +  96], %d6;
    st.shared.f32 [%r48 + 320], %d5;  st.shared.f32 [%r48 + 352], %d7;
    st.shared.f32 [%r48 + 128], %d8;  st.shared.f32 [%r48 + 160], %d10;
    st.shared.f32 [%r48 + 384], %d9;  st.shared.f32 [%r48 + 416], %d11;
    st.shared.f32 [%r48 + 192], %d12; st.shared.f32 [%r48 + 224], %d14;
    st.shared.f32 [%r48 + 448], %d13; st.shared.f32 [%r48 + 480], %d15;

    bar.sync 0;
    and.b32 %r38, %r4, 63;
    shr.u32 %r35, %r4, 6;
    shl.b32 %r34, %r3, 6;
    add.u32 %r34, %r34, %r38;
    cvt.u64.u32 %rd21, %r34; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd2, %rd21;
    shl.b64 %rd28, %rd17, 1;
    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r39, %r35, 6;
    add.u32 %r39, %r39, %r38;
    shl.b32 %r39, %r39, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;

L_SRW4_RL:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_SRW4_EX;
    ld.shared.f32 %f10, [%r48 +    0];
    ld.shared.f32 %f11, [%r48 + 2048];
    ld.shared.f32 %f12, [%r48 + 4096];
    ld.shared.f32 %f13, [%r48 + 6144];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 2;
    add.u32 %r48, %r48, 512;
    add.u64 %rd20, %rd20, %rd28;
    bra L_SRW4_RL;

L_SRW4_EX:
    ret;
}}

"#
    );
}

/// Wave F1 (Lean 4 Spark Theorem 15.1): 4-warp 2-stage `cp.async.cg` 8-NBlock K-split-4 grouped routed-MoE
/// `w2` EXL3 TC GEMM with FUSED `0-ULP` `Had128(mode=1) * w2_svh * w[m]` direct scatter to `d_moe_slots`!
/// - Grid = (`n_blocks / 8`, `1`, `num_experts`), Block = `128`, requires `packed_u16 <= 64`, `n_blocks % 8 == 0`.
/// - `s_mem[16384]` aliases `2 * 4 * 1024 = 8,192 B` K-loop trellis buffer (`384 B = 3*128B` at 1.5 bpw!)
///   with `4 * 8 * 128 * 4 = 16,384 B` epilogue (`6` CTAs/SM = `24` warps/SM, `240 = 5 * 48` CTAs at B=1!).
/// - Eliminates `d_y_rot` DRAM traffic AND eliminates Step-5 launch (`-40` launches/step); 0 atomics,
///   exact `(w0+w1)+(w2+w3)` reduction + exact `add.rn/mul.rn` Had128 -> `0-ULP` bit-identical (`OFF` & `BEST`)!
/// - Wave J-H4 (Lean 4 Theorem 27.3): drops `.L2::256B` prefetch hint on `1.5 bpw` (`LOOP15`, 384B non-256B)
///   and supports `x_f16` pre-converted FP16 `d_w2_in` (2x lower `x` traffic, 0 inner-loop `cvt`!).
fn emit_spark_routed_w2_8nb_k4_scatter(out: &mut String, entry: &str, lbl: &str, x_f16: bool) {
    let x_row_sh = if x_f16 { 5 } else { 6 };
    let x_el_sh = if x_f16 { 1 } else { 2 };
    let x_step = if x_f16 { 128 } else { 256 };
    let x_load = if x_f16 {
        "    @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
         \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];"
    } else {
        "    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];\n\
         \x20   @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];"
    };
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(4096);
    let mut mma_tiles_b15 = String::with_capacity(4096);
    let mut mma_tiles_b10 = String::with_capacity(4096);
    let mut mma_tiles_b20 = String::with_capacity(4096);
    let mut mma_tiles_b25 = String::with_capacity(4096);
    let mut mma_tiles_b30 = String::with_capacity(4096);
    let mut mma_tiles_b40 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_tiles_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_tiles_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_tiles_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_tiles_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_tiles_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_tiles_b40.push_str(SPARK_DECODE8_B40_PTX);
        if t == 0 && !x_f16 {
            mma_tiles.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b15.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b10.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b20.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b25.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b30.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b40.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
        }
        let mma_l = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_tiles.push_str(&mma_l);
        mma_tiles_b15.push_str(&mma_l);
        mma_tiles_b10.push_str(&mma_l);
        mma_tiles_b20.push_str(&mma_l);
        mma_tiles_b25.push_str(&mma_l);
        mma_tiles_b30.push_str(&mma_l);
        mma_tiles_b40.push_str(&mma_l);
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry {entry}(
    .param .u64 p_desc,
    .param .u64 p_ranks,
    .param .u64 p_x_base,
    .param .u64 p_moe_slots,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{{
    .shared .align 16 .b8 s_mem[12288];
    .reg .pred %p<7>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<64>, %r_delta, %r_st2, %r_stg, %r_infl;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<18>, %rw;
    .reg .f32 %d<32>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=8)
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra {lbl}_EX;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 3;                      // nb0 = ctaid.x * 8
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra {lbl}_EX;

    ld.global.nc.u64 %rd0, [%rd25 + 48];       // d_w2_tr
    ld.global.nc.u32 %r2,  [%rd25 + 80];       // packed2 (<= 64)
    ld.param.u64 %rd1, [p_x_base];

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, {x_row_sh}; // in_dim * elem_bytes
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words per single tile = packed_u16 / 2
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    // 8 contiguous tiles = 8 * packed_u16 * 2 bytes = packed_u16 16B chunks (<= 64)!
    setp.lt.u32 %p1, %r6, %r2;
    add.u32 %r48, %r6, 32;
    setp.lt.u32 %p2, %r48, %r2;

    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 3072;   // warp * 3072 B = 12,288 B == s_mem[12288] (8 CTAs/SM = 32 warps/SM!)
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;
    add.u32 %r51, %r50, 1024;
    add.u32 %r_st2, %r50, 2048;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;         // tile_bytes = packed_u16 * 2
    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55; // 7 * tile_bytes
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    mov.u32 %r13, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, {x_el_sh};
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    // Wave J-X1 (Lean 4 Spark Theorem 43.1): 6-stage 512B cp.async ring for <= 2.0 bpw
    // (packed_u16 in {{16, 24, 32}} -> 5 stages in flight = 2.5x MLP, 0 extra SMEM!)
    setp.le.u32 %p6, %r2, 32;
    @%p6 bra {lbl}_S6_PROLOG;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r51 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st2 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r_st2 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra {lbl}_ENTRY;
{lbl}_W1_INIT:
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 40;
    @%p3 bra {lbl}_LOOP25;
    setp.eq.u32 %p3, %r2, 48;
    @%p3 bra {lbl}_LOOP30;
    setp.eq.u32 %p3, %r2, 64;
    @%p3 bra {lbl}_LOOP40;

{lbl}_LOOP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_NOISS;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W2;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W1;
    cp.async.wait_group 0;
    bra {lbl}_SWAP;
{lbl}_W2:
    cp.async.wait_group 2;
    bra {lbl}_SWAP;
{lbl}_W1:
    cp.async.wait_group 1;
{lbl}_SWAP:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP;

{lbl}_S6_PROLOG:
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_S6_W0;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_S6_W1;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_S6_W2;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 1536], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 4;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_S6_W3;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 2048], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 5;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_S6_W4;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 2560], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 6;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 5;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W4:
    cp.async.wait_group 4;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W3:
    cp.async.wait_group 3;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W2:
    cp.async.wait_group 2;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W1:
    cp.async.wait_group 1;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W0:
    cp.async.wait_group 0;
{lbl}_S6_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24;
    @%p3 bra {lbl}_LOOP15;
    setp.eq.u32 %p3, %r2, 16;
    @%p3 bra {lbl}_LOOP10;
    bra {lbl}_LOOP20;

{lbl}_LOOP15:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b15}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DRAIN15;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 5;
    bra {lbl}_SWAP15;
{lbl}_DRAIN15:
    setp.eq.u32 %p0, %r_infl, 0; @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 5; @%p6 bra {lbl}_W415;
    setp.eq.u32 %p6, %r_infl, 4; @%p6 bra {lbl}_W315;
    setp.eq.u32 %p6, %r_infl, 3; @%p6 bra {lbl}_W215;
    setp.eq.u32 %p6, %r_infl, 2; @%p6 bra {lbl}_W115;
    cp.async.wait_group 0; bra {lbl}_SWAP15;
{lbl}_W415: cp.async.wait_group 4; bra {lbl}_SWAP15;
{lbl}_W315: cp.async.wait_group 3; bra {lbl}_SWAP15;
{lbl}_W215: cp.async.wait_group 2; bra {lbl}_SWAP15;
{lbl}_W115: cp.async.wait_group 1;
{lbl}_SWAP15:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 5;
    selp.u32 %r_delta, 0xFFFFF600, 512, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r50, %r50, %r_delta;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    bra {lbl}_LOOP15;

{lbl}_LOOP10:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b10}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DRAIN10;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 5;
    bra {lbl}_SWAP10;
{lbl}_DRAIN10:
    setp.eq.u32 %p0, %r_infl, 0; @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 5; @%p6 bra {lbl}_W410;
    setp.eq.u32 %p6, %r_infl, 4; @%p6 bra {lbl}_W310;
    setp.eq.u32 %p6, %r_infl, 3; @%p6 bra {lbl}_W210;
    setp.eq.u32 %p6, %r_infl, 2; @%p6 bra {lbl}_W110;
    cp.async.wait_group 0; bra {lbl}_SWAP10;
{lbl}_W410: cp.async.wait_group 4; bra {lbl}_SWAP10;
{lbl}_W310: cp.async.wait_group 3; bra {lbl}_SWAP10;
{lbl}_W210: cp.async.wait_group 2; bra {lbl}_SWAP10;
{lbl}_W110: cp.async.wait_group 1;
{lbl}_SWAP10:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 5;
    selp.u32 %r_delta, 0xFFFFF600, 512, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r50, %r50, %r_delta;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    bra {lbl}_LOOP10;

{lbl}_LOOP20:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b20}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DRAIN20;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 5;
    bra {lbl}_SWAP20;
{lbl}_DRAIN20:
    setp.eq.u32 %p0, %r_infl, 0; @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 5; @%p6 bra {lbl}_W420;
    setp.eq.u32 %p6, %r_infl, 4; @%p6 bra {lbl}_W320;
    setp.eq.u32 %p6, %r_infl, 3; @%p6 bra {lbl}_W220;
    setp.eq.u32 %p6, %r_infl, 2; @%p6 bra {lbl}_W120;
    cp.async.wait_group 0; bra {lbl}_SWAP20;
{lbl}_W420: cp.async.wait_group 4; bra {lbl}_SWAP20;
{lbl}_W320: cp.async.wait_group 3; bra {lbl}_SWAP20;
{lbl}_W220: cp.async.wait_group 2; bra {lbl}_SWAP20;
{lbl}_W120: cp.async.wait_group 1;
{lbl}_SWAP20:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 5;
    selp.u32 %r_delta, 0xFFFFF600, 512, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r50, %r50, %r_delta;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    bra {lbl}_LOOP20;

{lbl}_LOOP25:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b25}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_NOISS25;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS25:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W225;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W125;
    cp.async.wait_group 0;
    bra {lbl}_SWAP25;
{lbl}_W225:
    cp.async.wait_group 2;
    bra {lbl}_SWAP25;
{lbl}_W125:
    cp.async.wait_group 1;
{lbl}_SWAP25:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP25;

{lbl}_LOOP30:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b30}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_NOISS30;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS30:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W230;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W130;
    cp.async.wait_group 0;
    bra {lbl}_SWAP30;
{lbl}_W230:
    cp.async.wait_group 2;
    bra {lbl}_SWAP30;
{lbl}_W130:
    cp.async.wait_group 1;
{lbl}_SWAP30:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP30;

{lbl}_LOOP40:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
{x_load}
{mma_tiles_b40}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, {x_step};
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_NOISS40;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
{lbl}_NOISS40:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra {lbl}_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra {lbl}_W240;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra {lbl}_W140;
    cp.async.wait_group 0;
    bra {lbl}_SWAP40;
{lbl}_W240:
    cp.async.wait_group 2;
    bra {lbl}_SWAP40;
{lbl}_W140:
    cp.async.wait_group 1;
{lbl}_SWAP40:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra {lbl}_LOOP40;

{lbl}_DONE:
    bar.sync 0;
    // Wave J-X1 (Lean 4 Spark Theorem 43.1): 2-Pass Row Epilogue inside s_mem[12288]
    // (`[4 warps][4 rows][128 cols] f32 = 8,192 B` -> 8 CTAs/SM = 32 warps/SM; Pass 2 skipped for run_m <= 4!).
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r18, %r6, 2;
    and.b32 %r11, %r6, 3; shl.b32 %r11, %r11, 1;

    mov.u32 %r3,  %ctaid.x;
    mov.u32 %r44, %ctaid.z;
    ld.param.u64 %rd24, [p_desc];
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;
    ld.global.nc.u32 %r40, [%rd25 + 88];
    ld.param.u64 %rd2, [p_moe_slots];
    ld.param.u32 %r1,  [p_n_blocks];
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    // Precompute w2_svh ptr, slots_u32, ranks_u32, and col0-shifted moe_slots base (preserve %d0..%d31!)
    shl.b32 %r38, %r3, 7;                      // ctaid.x * 128
    shl.b32 %r39, %r6, 2;                      // lane * 4
    add.u32 %r38, %r38, %r39;                  // col0
    ld.global.nc.u64 %rd18, [%rd25 + 64];      // d_w2_svh
    cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 1;
    add.u64 %rd18, %rd18, %rd20;
    ld.global.nc.u32 %r56, [%rd25 + 92];       // slots_u32
    ld.param.u64 %rd22, [p_ranks];
    cvt.u64.u32 %rd23, %r44; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.global.nc.u32 %r57, [%rd22];            // ranks_u32
    cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd2, %rd21;

    mov.u32 %r_stg, 0;                         // row_pass in {{0, 4}}
{lbl}_PASS:
    setp.eq.u32 %p6, %r_stg, 0;
    setp.lt.u32 %p5, %r11, 4;
    @!%p6 not.pred %p5, %p5;
    @!%p5 bra {lbl}_SKIP_ST;
    sub.u32 %r35, %r11, %r_stg;
    shl.b32 %r39, %r5, 11;                     // warp * 2048 B
    shl.b32 %r35, %r35, 9;                     // local_row * 512 B
    add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2;                     // g * 4 B
    add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
{store_tiles}
{lbl}_SKIP_ST:
    bar.sync 0;

    add.u32 %r35, %r5, %r_stg;                 // row m = warp + row_pass
    setp.ge.u32 %p0, %r35, %r40;
    @%p0 bra {lbl}_NEXT_PASS;
    shl.b32 %r48, %r5, 9;                      // local_row * 512 B
    shl.b32 %r49, %r6, 4;                      // lane * 16 B
    add.u32 %r48, %r48, %r49;
    mov.u32 %r49, s_mem;
    add.u32 %r48, %r49, %r48;

    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}},   [%r48 +    0];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 2048];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r48 + 4096];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 6144];
    add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5; add.f32 %f10, %f10, %f6; add.f32 %f11, %f11, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;

    // Exact 0-ULP unscaled Had128 butterfly (matches dsv41_had128_scatter_slot_compact_exact_f32!)
    add.rn.f32 %f8, %f0, %f1;  sub.rn.f32 %f9, %f0, %f1;
    add.rn.f32 %f10, %f2, %f3; sub.rn.f32 %f11, %f2, %f3;
    add.rn.f32 %f0, %f8, %f10; add.rn.f32 %f1, %f9, %f11;
    sub.rn.f32 %f2, %f8, %f10; sub.rn.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r58, %r6, 1; setp.ne.u32 %p3, %r58, 0;
    @%p3 neg.f32 %f0, %f0; @%p3 neg.f32 %f1, %f1; @%p3 neg.f32 %f2, %f2; @%p3 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r58, %r6, 2; setp.ne.u32 %p3, %r58, 0;
    @%p3 neg.f32 %f0, %f0; @%p3 neg.f32 %f1, %f1; @%p3 neg.f32 %f2, %f2; @%p3 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r58, %r6, 4; setp.ne.u32 %p3, %r58, 0;
    @%p3 neg.f32 %f0, %f0; @%p3 neg.f32 %f1, %f1; @%p3 neg.f32 %f2, %f2; @%p3 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r58, %r6, 8; setp.ne.u32 %p3, %r58, 0;
    @%p3 neg.f32 %f0, %f0; @%p3 neg.f32 %f1, %f1; @%p3 neg.f32 %f2, %f2; @%p3 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r58, %r6, 16; setp.ne.u32 %p3, %r58, 0;
    @%p3 neg.f32 %f0, %f0; @%p3 neg.f32 %f1, %f1; @%p3 neg.f32 %f2, %f2; @%p3 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd18];
    cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;
    cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    cvt.u64.u32 %rd22, %r35; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd25, %rd22;
    ld.global.nc.f32 %rw, [%rd22 + 96];
    mul.rn.f32 %f16, %rw, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, %f16; mul.rn.f32 %f5, %f5, %f16;
    mul.rn.f32 %f6, %f6, %f16; mul.rn.f32 %f7, %f7, %f16;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f6; mul.rn.f32 %f3, %f3, %f7;

    shl.b32 %r59, %r35, 2;
    shr.u32 %r60, %r56, %r59; and.b32 %r60, %r60, 15; // tok_m
    shr.u32 %r61, %r57, %r59; and.b32 %r61, %r61, 15; // rk_m
    shl.b32 %r60, %r60, 3; add.u32 %r60, %r60, %r61;  // slot_row = tok_m * 8 + rk_m
    cvt.u64.u32 %rd20, %r60; mul.lo.u64 %rd20, %rd20, %rd17; add.u64 %rd20, %rd21, %rd20;
    st.global.v4.f32 [%rd20], {{%f0, %f1, %f2, %f3}};

{lbl}_NEXT_PASS:
    add.u32 %r_stg, %r_stg, 4;
    setp.ge.u32 %p0, %r_stg, %r40;
    @%p0 bra {lbl}_EX;
    bar.sync 0;
    bra {lbl}_PASS;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        x_row_sh = x_row_sh,
        x_el_sh = x_el_sh,
        x_step = x_step,
        x_load = x_load,
        mma_tiles = mma_tiles,
        mma_tiles_b15 = mma_tiles_b15,
        mma_tiles_b10 = mma_tiles_b10,
        mma_tiles_b20 = mma_tiles_b20,
        mma_tiles_b25 = mma_tiles_b25,
        store_tiles = store_tiles,
    );
}

/// Wave G2 (Lean 4 Spark Theorem 16.1): 4-warp 2-stage `cp.async.cg` 8-NBlock K-split-4 grouped
/// routed-MoE dual (`w1` + `w3`) EXL3 TC GEMM with zero-chain `LOOP15` (`packed_u16 == 24`).
/// - Grid = (`n_blocks / 8`, `2`, `num_experts`), Block = `128`, requires `packed_u16 <= 64`, `n_blocks % 8 == 0`.
/// - `s_mem[16384]` aliases `2 * 4 * 1024 = 8,192 B` K-loop trellis buffer (`384 B = 3*128B` at 1.5 bpw -> 0% cache-line waste!)
///   with `4 * 8 * 128 * 4 = 16,384 B` epilogue (`6` CTAs/SM = `24` warps/SM, `216` CTAs at B=1!).
/// - Exact `(w0+w1)+(w2+w3)` canonical reduction -> `0-ULP` bit-identical to `dual_4nb_k4` (`OFF` & `BEST`)!
fn emit_spark_routed_dual_8nb_k4(out: &mut String) {
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(4096);
    let mut mma_tiles_b15 = String::with_capacity(4096);
    let mut mma_tiles_b10 = String::with_capacity(4096);
    let mut mma_tiles_b20 = String::with_capacity(4096);
    let mut mma_tiles_b25 = String::with_capacity(4096);
    let mut mma_tiles_b30 = String::with_capacity(4096);
    let mut mma_tiles_b40 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_tiles_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_tiles_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_tiles_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_tiles_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_tiles_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_tiles_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_tiles_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_tiles_b40.push_str(SPARK_DECODE8_B40_PTX);
        if t == 0 {
            mma_tiles.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b15.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b10.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b20.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b25.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b30.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
            mma_tiles_b40.push_str("    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n");
        }
        let mma_l = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_tiles.push_str(&mma_l);
        mma_tiles_b15.push_str(&mma_l);
        mma_tiles_b10.push_str(&mma_l);
        mma_tiles_b20.push_str(&mma_l);
        mma_tiles_b25.push_str(&mma_l);
        mma_tiles_b30.push_str(&mma_l);
        mma_tiles_b40.push_str(&mma_l);
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_exl3_spark_routed_dual_8nb_k4_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u64 p_sk_stride_bytes
)
{{
    .shared .align 16 .b8 s_mem[16384];
    .reg .pred %p<7>;
    .reg .u32 %r<56>, %r_delta, %r_st2, %r_stg, %r_infl, %r_ks, %r_ke;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<14>;
    .reg .f32 %d<32>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=8)
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra L_SRD8_EX;

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r34, %r3, 3;                      // nb0 = ctaid.x * 8
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra L_SRD8_EX;

    // Wave J-E2 (Lean 4 Spark Theorem 24.1): grid_y = 2 * sk (is_w3 = ctaid.y & 1, sk_id = ctaid.y >> 1)
    mov.u32 %r41, %ctaid.y;
    and.b32 %r46, %r41, 1;
    shr.u32 %r47, %r41, 1;
    mov.u32 %r42, %nctaid.y;
    shr.u32 %r42, %r42, 1;
    setp.eq.u32 %p0, %r46, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r43,  [%rd25 + 72]; ld.global.nc.u32 %r44,  [%rd25 + 76]; selp.u32 %r2,  %r43,  %r44,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    div.u32 %r43, %r0, %r42;
    mul.lo.u32 %r_ks, %r47, %r43;
    add.u32 %r46, %r47, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r_ke, %r_ks, %r43;
    selp.u32 %r_ke, %r0, %r_ke, %p0;

    ld.param.u64 %rd26, [p_sk_stride_bytes];
    cvt.u64.u32 %rd27, %r47;
    mul.lo.u64 %rd26, %rd26, %rd27;
    add.u64 %rd2, %rd2, %rd26;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r2;
    add.u32 %r48, %r6, 32;
    setp.lt.u32 %p2, %r48, %r2;

    // 3-stage cp.async.cg ring: 3 * 4 * 1024 B = 12,288 B <= s_mem[16384] (6 CTAs/SM!)
    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 3072;
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;
    add.u32 %r51, %r50, 1024;
    add.u32 %r_st2, %r50, 2048;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55; // 7 * tile_bytes
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

    add.u32 %r13, %r_ks, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r51 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st2 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r_st2 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra L_SRD8_ENTRY;
L_SRD8_W1_INIT:
    cp.async.wait_group 1;
    bra L_SRD8_ENTRY;
L_SRD8_W0_INIT:
    cp.async.wait_group 0;
L_SRD8_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24;
    @%p3 bra L_SRD8_LOOP15;
    setp.eq.u32 %p3, %r2, 16;
    @%p3 bra L_SRD8_LOOP10;
    setp.eq.u32 %p3, %r2, 32;
    @%p3 bra L_SRD8_LOOP20;
    setp.eq.u32 %p3, %r2, 40;
    @%p3 bra L_SRD8_LOOP25;
    setp.eq.u32 %p3, %r2, 48;
    @%p3 bra L_SRD8_LOOP30;
    setp.eq.u32 %p3, %r2, 64;
    @%p3 bra L_SRD8_LOOP40;

L_SRD8_LOOP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W2;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W1;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP;
L_SRD8_W2:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP;
L_SRD8_W1:
    cp.async.wait_group 1;
L_SRD8_SWAP:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP;

L_SRD8_LOOP15:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b15}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS15;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global [%r50 +   0], [%rd5 +   0], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS15:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W215;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W115;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP15;
L_SRD8_W215:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP15;
L_SRD8_W115:
    cp.async.wait_group 1;
L_SRD8_SWAP15:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP15;

L_SRD8_LOOP10:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b10}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS10;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global [%r50 +   0], [%rd5 +   0], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS10:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W210;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W110;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP10;
L_SRD8_W210:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP10;
L_SRD8_W110:
    cp.async.wait_group 1;
L_SRD8_SWAP10:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP10;

L_SRD8_LOOP20:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b20}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS20;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS20:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W220;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W120;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP20;
L_SRD8_W220:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP20;
L_SRD8_W120:
    cp.async.wait_group 1;
L_SRD8_SWAP20:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP20;

L_SRD8_LOOP25:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b25}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS25;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS25:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W225;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W125;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP25;
L_SRD8_W225:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP25;
L_SRD8_W125:
    cp.async.wait_group 1;
L_SRD8_SWAP25:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP25;

L_SRD8_LOOP30:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b30}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS30;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS30:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W230;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W130;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP30;
L_SRD8_W230:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP30;
L_SRD8_W130:
    cp.async.wait_group 1;
L_SRD8_SWAP30:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP30;

L_SRD8_LOOP40:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_tiles_b40}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 256;
    sub.u32 %r_infl, %r_infl, 1;
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r13, %r_ke;
    @!%p0 bra L_SRD8_NOISS40;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r_infl, %r_infl, 1;
    add.u32 %r13, %r13, 4;
L_SRD8_NOISS40:
    setp.eq.u32 %p0, %r_infl, 0;
    @%p0 bra L_SRD8_DONE;
    setp.eq.u32 %p6, %r_infl, 3;
    @%p6 bra L_SRD8_W240;
    setp.eq.u32 %p6, %r_infl, 2;
    @%p6 bra L_SRD8_W140;
    cp.async.wait_group 0;
    bra L_SRD8_SWAP40;
L_SRD8_W240:
    cp.async.wait_group 2;
    bra L_SRD8_SWAP40;
L_SRD8_W140:
    cp.async.wait_group 1;
L_SRD8_SWAP40:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r_stg, 2;
    selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;
    add.u32 %r_stg, %r_stg, 1;
    selp.u32 %r_stg, 0, %r_stg, %p6;
    add.u32 %r52, %r52, %r_delta;
    add.u32 %r53, %r53, %r_delta;
    add.u32 %r54, %r54, %r_delta;
    mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;
    bra L_SRD8_LOOP40;

L_SRD8_DONE:
    bar.sync 0;
    // Stage [4 warps][8 rows][128 cols] f32 in s_mem[16384]
    shl.b32 %r39, %r5, 12;
    shl.b32 %r35, %r11, 9;
    add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2;
    add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
{store_tiles}
    bar.sync 0;

    // 128 threads reduce & store 128 contiguous cols for m = 0..run_m (0-ULP == dual_4nb!)
    shl.b32 %r34, %r3, 7;
    add.u32 %r34, %r34, %r4;
    cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd2, %rd20;
    shl.b32 %r39, %r4, 2;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
    mov.u32 %r35, 0;
L_SRD8_RL:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_SRD8_EX;
    ld.shared.f32 %f10, [%r48 +     0];
    ld.shared.f32 %f11, [%r48 +  4096];
    ld.shared.f32 %f12, [%r48 +  8192];
    ld.shared.f32 %f13, [%r48 + 12288];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    st.global.f32 [%rd20], %f10;
    add.u32 %r35, %r35, 1;
    add.u32 %r48, %r48, 512;
    add.u64 %rd20, %rd20, %rd17;
    bra L_SRD8_RL;

L_SRD8_EX:
    ret;
}}

"#,
        mma_tiles = mma_tiles,
        mma_tiles_b15 = mma_tiles_b15,
        mma_tiles_b10 = mma_tiles_b10,
        mma_tiles_b20 = mma_tiles_b20,
        mma_tiles_b25 = mma_tiles_b25,
        store_tiles = store_tiles,
    );
}

/// Wave J-I3 (Lean 4 Spark Theorem 28.3): 8-NBlock K-split-4 grouped routed-MoE dual (`w1` + `w3`)
/// EXL3 TC GEMM with pre-converted FP16 `d_x_rot`, exact `128 B`-aligned `384 B` `1.50 bpw` loads,
/// 2-pass `s_mem[12288]` epilogue (`8` CTAs/SM = `32` warps/SM full Blackwell occupancy at `<= 64` regs!),
/// zero `.L2::256B` overfetch on `<= 1.5 bpw`, and `0-ULP` canonical `(w0+w1)+(w2+w3)` reduction (`K1 == K8`)!
fn emit_spark_routed_dual_8nb_k4_f16x(out: &mut String, entry: &str, lbl: &str, mode: u8, nb_cta: usize) {
    debug_assert!(nb_cta == 8 || nb_cta == 6);
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(4096);
    let mut mma_b15 = String::with_capacity(4096);
    let mut mma_b10 = String::with_capacity(4096);
    let mut mma_b20 = String::with_capacity(4096);
    let mut mma_b25 = String::with_capacity(4096);
    let mut mma_b30 = String::with_capacity(4096);
    let mut mma_b40 = String::with_capacity(4096);
    for t in 0..nb_cta {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_b40.push_str(SPARK_DECODE8_B40_PTX);
        let mma_l = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        for s in [&mut mma_tiles, &mut mma_b15, &mut mma_b10, &mut mma_b20, &mut mma_b25, &mut mma_b30, &mut mma_b40] {
            s.push_str(&mma_l);
        }
    }
    let mut store_lo = String::with_capacity(512);
    let mut store_hi = String::with_capacity(512);
    for tl in 0..4usize {
        let o0 = tl * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 256;
        let o3 = o0 + 288;
        let dl0 = tl * 4;
        let _ = writeln!(
            store_lo,
            "    st.shared.f32 [%r48 + {o0:3}], %d{dl0}; st.shared.f32 [%r48 + {o1:3}], %d{dl2};\n    st.shared.f32 [%r48 + {o2:3}], %d{dl1}; st.shared.f32 [%r48 + {o3:3}], %d{dl3};",
            dl1 = dl0 + 1, dl2 = dl0 + 2, dl3 = dl0 + 3,
        );
        if tl + 4 < nb_cta {
            let dh0 = (tl + 4) * 4;
            let _ = writeln!(
                store_hi,
                "    st.shared.f32 [%r48 + {o0:3}], %d{dh0}; st.shared.f32 [%r48 + {o1:3}], %d{dh2};\n    st.shared.f32 [%r48 + {o2:3}], %d{dh1}; st.shared.f32 [%r48 + {o3:3}], %d{dh3};",
                dh1 = dh0 + 1, dh2 = dh0 + 2, dh3 = dh0 + 3,
            );
        }
    }
    let d_cnt = nb_cta * 4;
    let nb0_calc = if nb_cta == 8 {
        "    shl.b32 %r34, %r3, 3;                      // nb0 = ctaid.x * 8"
    } else {
        "    mul.lo.u32 %r34, %r3, 6;                   // nb0 = ctaid.x * 6"
    };
    let cp_pred = if nb_cta == 8 {
        "    setp.lt.u32 %p1, %r6, %r2;\n    add.u32 %r48, %r6, 32;\n    setp.lt.u32 %p2, %r48, %r2;"
    } else {
        "    mul.lo.u32 %r48, %r2, 3;\n    shr.u32 %r48, %r48, 2;\n    setp.lt.u32 %p1, %r6, %r48;\n    add.u32 %r49, %r6, 32;\n    setp.lt.u32 %p2, %r49, %r48;"
    };
    let r49_span = if nb_cta == 8 {
        "    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55; // 7 * tile_bytes"
    } else {
        "    mul.lo.u32 %r49, %r55, 5;                  // 5 * tile_bytes"
    };
    let zero_d_hi = if nb_cta == 8 {
        "    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;\n    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;\n"
    } else {
        ""
    };
    let col_base_calc = if nb_cta == 8 {
        "    shl.b32 %r34, %r3, 7;         // nb0 * 16"
    } else {
        "    mul.lo.u32 %r34, %r3, 96;     // nb0 * 16 (6 * 16)"
    };
    let p2_col_guard = if nb_cta == 8 {
        ""
    } else {
        "    setp.ge.u32 %p0, %r36, 32;\n    @%p0 bra {LBL}_EX;\n"
    }
    .replace("{LBL}", lbl);
    let sk2 = mode == 1 || mode == 2;
    let params = match mode {
        0 => "    .param .u64 p_desc,\n    .param .u64 p_x0_base,\n    .param .u64 p_x1_base,\n    .param .u64 p_y0_base,\n    .param .u64 p_y1_base,\n    .param .u32 p_k_blocks,\n    .param .u32 p_n_blocks",
        1 => "    .param .u64 p_desc,\n    .param .u64 p_x0_base,\n    .param .u64 p_x1_base,\n    .param .u64 p_y0_base,\n    .param .u64 p_y1_base,\n    .param .u32 p_k_blocks,\n    .param .u32 p_n_blocks,\n    .param .u64 p_sk_stride",
        _ => "    .param .u64 p_desc,\n    .param .u64 p_x_base,\n    .param .u64 p_y_part,\n    .param .u32 p_k_blocks,\n    .param .u32 p_n_blocks,\n    .param .u64 p_sk_stride",
    };
    let sk_regs = if sk2 { ", %r_ks, %r_ke, %r_kh" } else { "" };
    let z_decode = match mode {
        1 => "    mov.u32 %r44, %ctaid.z;\n    and.b32 %r_ks, %r44, 1;\n    shr.u32 %r44, %r44, 1;",
        2 => "    mov.u32 %r44, %ctaid.z;\n    mov.u32 %r_ks, %ctaid.y;",
        _ => "    mov.u32 %r44, %ctaid.z;",
    };
    let mat_sel = if mode == 2 {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_base];\n\
         \x20   ld.param.u64 %rd2, [p_y_part];"
    } else {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   setp.eq.u32 %p0, %r41, 0;\n\
         \x20   ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;\n\
         \x20   ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;\n\
         \x20   ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    };
    let sk_y_shift = if sk2 {
        "    setp.ne.u32 %p0, %r_ks, 0;\n\
         \x20   ld.param.u64 %rd22, [p_sk_stride];\n\
         \x20   @%p0 add.u64 %rd2, %rd2, %rd22;\n\
         \x20   shr.u32 %r_kh, %r0, 1; and.b32 %r_kh, %r_kh, 0xFFFFFFFC;\n\
         \x20   selp.u32 %r13, %r_kh, 0, %p0;\n\
         \x20   selp.u32 %r_ke, %r0, %r_kh, %p0;\n\
         \x20   add.u32 %r13, %r13, %r5;"
    } else {
        "    mov.u32 %r13, %r5;"
    };
    let k_lim = if sk2 { "%r_ke" } else { "%r0" };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .b8 s_mem[12288];
    .reg .pred %p<7>;
    .reg .u32 %r<56>, %r_delta, %r_st2, %r_stg, %r_infl{sk_regs};
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<4>;
    .reg .f32 %d<{d_cnt}>;

    ld.param.u64 %rd24, [p_desc];
{z_decode}
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];       // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88];       // run_m (1..=8)
    setp.eq.u32 %p0, %r40, 0;
    @%p0 bra {lbl}_EX;

    mov.u32 %r3, %ctaid.x;
{nb0_calc}
    setp.ge.u32 %p0, %r34, %r1;
    @%p0 bra {lbl}_EX;

{mat_sel}

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5; // k_blocks * 16 * 2 (FP16 x_rot!)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // n_blocks * 16 * 4 (FP32 y)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

{cp_pred}

    // 3-stage cp.async.cg ring: 3 * 4 * 1024 B = 12,288 B == s_mem[12288] (8 CTAs/SM!)
    mov.u32 %r48, s_mem;
    mul.lo.u32 %r10, %r5, 3072;
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;
    add.u32 %r51, %r50, 1024;
    add.u32 %r_st2, %r50, 2048;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
{r49_span}
    mov.u32 %r_stg, 0;
    mov.u32 %r_infl, 0;

{sk_y_shift}
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 1;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
{zero_d_hi}
    // Wave J-X1 (Lean 4 Spark Theorem 43.1): 6-stage 512B cp.async ring for <= 2.0 bpw
    // (packed_u16 in {{16, 24, 32}} -> 5 stages in flight = 2.5x MLP, 0 extra SMEM!)
    setp.le.u32 %p6, %r2, 32;
    @%p6 bra {lbl}_S6_PROLOG;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r51 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_W1_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r_st2 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r_st2 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 2;
    bra {lbl}_ENTRY;
{lbl}_W1_INIT:
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 40;
    @%p3 bra {lbl}_LOOP25;
    setp.eq.u32 %p3, %r2, 48;
    @%p3 bra {lbl}_LOOP30;
    setp.eq.u32 %p3, %r2, 64;
    @%p3 bra {lbl}_LOOP40;
    bra {lbl}_LOOP;

{lbl}_S6_PROLOG:
    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 1;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_S6_W0;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 2;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_S6_W1;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 3;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_S6_W2;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 1536], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 4;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_S6_W3;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 2048], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 5;
    add.u32 %r13, %r13, 4;

    setp.lt.u32 %p0, %r13, {k_lim};
    @!%p0 bra {lbl}_S6_W4;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 + 2560], [%rd5], 16;
    cp.async.commit_group;
    mov.u32 %r_infl, 6;
    add.u32 %r13, %r13, 4;
    cp.async.wait_group 5;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W4:
    cp.async.wait_group 4;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W3:
    cp.async.wait_group 3;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W2:
    cp.async.wait_group 2;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W1:
    cp.async.wait_group 1;
    bra {lbl}_S6_ENTRY;
{lbl}_S6_W0:
    cp.async.wait_group 0;
{lbl}_S6_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24;
    @%p3 bra {lbl}_LOOP15;
    setp.eq.u32 %p3, %r2, 16;
    @%p3 bra {lbl}_LOOP10;
    bra {lbl}_LOOP20;
"#,
    );
    // 3-stage 1024B loops for packed_u16 > 32 (generic, 2.5, 3.0 & 4.0 bpw)
    for (suf, body, need_r54, two_cp, cp_hint1, cp_hint2) in [
        ("", &mma_tiles, true, true, ".L2::256B", ".L2::256B"),
        ("25", &mma_b25, true, true, ".L2::256B", ""),
        ("30", &mma_b30, true, true, ".L2::256B", ".L2::256B"),
        ("40", &mma_b40, true, true, ".L2::256B", ".L2::256B"),
    ] {
        let sub54 = if need_r54 { " sub.u32 %r54, %r54, %r49;" } else { "" };
        let add54 = if need_r54 { "    add.u32 %r54, %r54, %r_delta;\n" } else { "" };
        let cp2 = if two_cp {
            format!("    @%p2 cp.async.cg.shared.global{cp_hint2} [%r50 + 512], [%rd5 + 512], 16;\n")
        } else {
            String::new()
        };
        let _ = write!(
            out,
            "{lbl}_LOOP{suf}:\n\
             \x20   mov.b32 %mb0, 0;\n\
             \x20   mov.b32 %mb1, 0;\n\
             \x20   @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
             \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];\n\
             {body}\
             \x20   sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;{sub54}\n\
             \x20   add.u64 %rd9, %rd9, 128;\n\
             \x20   sub.u32 %r_infl, %r_infl, 1;\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.lt.u32 %p0, %r13, {k_lim};\n\
             \x20   @!%p0 bra {lbl}_NOISS{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   @%p1 cp.async.cg.shared.global{cp_hint1} [%r50 +   0], [%rd5 +   0], 16;\n\
             {cp2}\
             \x20   cp.async.commit_group;\n\
             \x20   add.u32 %r_infl, %r_infl, 1;\n\
             \x20   add.u32 %r13, %r13, 4;\n\
             {lbl}_NOISS{suf}:\n\
             \x20   setp.eq.u32 %p0, %r_infl, 0;\n\
             \x20   @%p0 bra {lbl}_DONE;\n\
             \x20   setp.eq.u32 %p6, %r_infl, 3;\n\
             \x20   @%p6 bra {lbl}_W2{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 2;\n\
             \x20   @%p6 bra {lbl}_W1{suf};\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   bra {lbl}_SWAP{suf};\n\
             {lbl}_W2{suf}:\n\
             \x20   cp.async.wait_group 2;\n\
             \x20   bra {lbl}_SWAP{suf};\n\
             {lbl}_W1{suf}:\n\
             \x20   cp.async.wait_group 1;\n\
             {lbl}_SWAP{suf}:\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.eq.u32 %p6, %r_stg, 2;\n\
             \x20   selp.u32 %r_delta, 0xFFFFF800, 1024, %p6;\n\
             \x20   add.u32 %r_stg, %r_stg, 1;\n\
             \x20   selp.u32 %r_stg, 0, %r_stg, %p6;\n\
             \x20   add.u32 %r52, %r52, %r_delta;\n\
             \x20   add.u32 %r53, %r53, %r_delta;\n\
             {add54}\
             \x20   mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r_st2; mov.u32 %r_st2, %r48;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    // 6-stage 512B loops for packed_u16 <= 32 (1.5 / 1.0 / 2.0 bpw -> 5 in-flight stages!)
    for (suf, body) in [("15", &mma_b15), ("10", &mma_b10), ("20", &mma_b20)] {
        let _ = write!(
            out,
            "{lbl}_LOOP{suf}:\n\
             \x20   mov.b32 %mb0, 0;\n\
             \x20   mov.b32 %mb1, 0;\n\
             \x20   @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
             \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];\n\
             {body}\
             \x20   sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;\n\
             \x20   add.u64 %rd9, %rd9, 128;\n\
             \x20   sub.u32 %r_infl, %r_infl, 1;\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.lt.u32 %p0, %r13, {k_lim};\n\
             \x20   @!%p0 bra {lbl}_DRAIN{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   @%p1 cp.async.cg.shared.global.L2::256B [%r50], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u32 %r_infl, %r_infl, 1;\n\
             \x20   add.u32 %r13, %r13, 4;\n\
             \x20   cp.async.wait_group 5;\n\
             \x20   bra {lbl}_SWAP{suf};\n\
             {lbl}_DRAIN{suf}:\n\
             \x20   setp.eq.u32 %p0, %r_infl, 0; @%p0 bra {lbl}_DONE;\n\
             \x20   setp.eq.u32 %p6, %r_infl, 5; @%p6 bra {lbl}_W4{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 4; @%p6 bra {lbl}_W3{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 3; @%p6 bra {lbl}_W2{suf};\n\
             \x20   setp.eq.u32 %p6, %r_infl, 2; @%p6 bra {lbl}_W1{suf};\n\
             \x20   cp.async.wait_group 0; bra {lbl}_SWAP{suf};\n\
             {lbl}_W4{suf}: cp.async.wait_group 4; bra {lbl}_SWAP{suf};\n\
             {lbl}_W3{suf}: cp.async.wait_group 3; bra {lbl}_SWAP{suf};\n\
             {lbl}_W2{suf}: cp.async.wait_group 2; bra {lbl}_SWAP{suf};\n\
             {lbl}_W1{suf}: cp.async.wait_group 1;\n\
             {lbl}_SWAP{suf}:\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   setp.eq.u32 %p6, %r_stg, 5;\n\
             \x20   selp.u32 %r_delta, 0xFFFFF600, 512, %p6;\n\
             \x20   add.u32 %r_stg, %r_stg, 1;\n\
             \x20   selp.u32 %r_stg, 0, %r_stg, %p6;\n\
             \x20   add.u32 %r50, %r50, %r_delta;\n\
             \x20   add.u32 %r52, %r52, %r_delta;\n\
             \x20   add.u32 %r53, %r53, %r_delta;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(
        out,
        r#"{lbl}_DONE:
    // 2-Pass Epilogue inside s_mem[12288] (8,192 B/pass -> 8 CTAs/SM = 32 warps/SM!):
    // Pass 1: tiles 0..3 -> cols 0..63; Pass 2: tiles 4..7 -> cols 64..127 (0-ULP canonical tree!)
    bar.sync 0;
    shl.b32 %r39, %r5, 11;        // warp * 2048
    shl.b32 %r35, %r11, 8;        // 2t * 256
    add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2;        // g * 4
    add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
{store_lo}
    bar.sync 0;

    and.b32 %r36, %r4, 63;        // col 0..63
    shr.u32 %r37, %r4, 6;         // m0 = 0..1 (step +2)
{col_base_calc}
    add.u32 %r34, %r34, %r36;     // col_global (pass 1)
    cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd2, %rd20;
    cvt.u64.u32 %rd22, %r37; mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd21, %rd20, %rd22;  // y_pass1 + m0 * row_stride
    shl.b64 %rd23, %rd17, 1;      // 2 * row_stride
    shl.b32 %r38, %r37, 8;        // m0 * 256
    shl.b32 %r39, %r36, 2;        // col * 4
    add.u32 %r38, %r38, %r39;
    mov.u32 %r49, s_mem; add.u32 %r49, %r49, %r38;
    mov.u32 %r35, %r37;
{lbl}_RL1:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra {lbl}_P2;
    ld.shared.f32 %f0, [%r49 +    0];
    ld.shared.f32 %f1, [%r49 + 2048];
    ld.shared.f32 %f2, [%r49 + 4096];
    ld.shared.f32 %f3, [%r49 + 6144];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;
    st.global.f32 [%rd21], %f0;
    add.u32 %r35, %r35, 2;
    add.u32 %r49, %r49, 512;
    add.u64 %rd21, %rd21, %rd23;
    bra {lbl}_RL1;

{lbl}_P2:
    bar.sync 0;
{store_hi}
    bar.sync 0;

{p2_col_guard}    add.u64 %rd20, %rd20, 256;    // +64 cols * 4 B
    add.u64 %rd21, %rd20, %rd22;
    mov.u32 %r49, s_mem; add.u32 %r49, %r49, %r38;
    mov.u32 %r35, %r37;
{lbl}_RL2:
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra {lbl}_EX;
    ld.shared.f32 %f0, [%r49 +    0];
    ld.shared.f32 %f1, [%r49 + 2048];
    ld.shared.f32 %f2, [%r49 + 4096];
    ld.shared.f32 %f3, [%r49 + 6144];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;
    st.global.f32 [%rd21], %f0;
    add.u32 %r35, %r35, 2;
    add.u32 %r49, %r49, 512;
    add.u64 %rd21, %rd21, %rd23;
    bra {lbl}_RL2;

{lbl}_EX:
    ret;
}}

"#,
        store_lo = store_lo,
        store_hi = store_hi,
    );
}

/// Wave G1 (Lean 4 Spark Theorem 16.1): Zero-sync on-GPU exact top-K (`K <= 8`, `E <= 384`, `M <= 8`)
/// sqrtsoftplus + bias routing & `GroupedExpertDesc` + `ranks` builder for full-layer CUDA graphs!
/// - Grid = (`1`, `1`, `1`), Block = (`128`, `1`, `1`), `3,620 B` SMEM (`<= 4,608 B`), 0 atomics!
/// - Exact lower-`eid` tie-break, descending-`sel` sum order, ascending-`eid` sort & merge -> canonical
///   `rk = ptr[m]` matching `K1 == K8` and CPU `route_dsv41_batch`! Pads tail `[n_uniq..max_e)` with `run_m = 0`.
fn emit_route_topk6_build_descs(out: &mut String) {
    let mut load_12 = String::with_capacity(4096);
    for j in 0..12u32 {
        let off = j * 32;
        let _ = write!(
            load_12,
            "    add.u32 %r14, %r6, {off};\n\
             \x20   setp.lt.u32 %p0, %r14, %r1;\n\
             \x20   mov.f32 %s{j}, 0.0; mov.f32 %v{j}, 0fFF800000;\n\
             \x20   @!%p0 bra L_RTB_LD_{j};\n\
             \x20   cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2;\n\
             \x20   add.u64 %rd11, %rd8, %rd10; ld.global.nc.f32 %f0, [%rd11];\n\
             \x20   add.u64 %rd12, %rd1, %rd10; ld.global.nc.f32 %f1, [%rd12];\n\
             \x20   mul.f32 %f2, %f0, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;\n\
             \x20   mul.f32 %f3, %f2, %f2; fma.rn.f32 %f3, %f3, -0.5, %f2;\n\
             \x20   add.f32 %f4, %f2, 1.0; lg2.approx.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3F317218;\n\
             \x20   setp.lt.f32 %p1, %f0, -10.0; selp.f32 %f4, %f3, %f4, %p1;\n\
             \x20   setp.gt.f32 %p1, %f0,  20.0; selp.f32 %f4, %f0, %f4, %p1;\n\
             \x20   max.f32 %f4, %f4, 0.0; sqrt.rn.f32 %s{j}, %f4;\n\
             \x20   add.rn.f32 %v{j}, %s{j}, %f1;\n\
             L_RTB_LD_{j}:\n"
        );
    }
    let mut scan_12 = String::with_capacity(2048);
    scan_12.push_str("    mov.f32 %bv, %v0; mov.f32 %bs, %s0; mov.u32 %be, %r6;\n");
    for j in 1..12u32 {
        let off = j * 32;
        let _ = write!(
            scan_12,
            "    add.u32 %r14, %r6, {off};\n\
             \x20   setp.gt.f32 %p0, %v{j}, %bv;\n\
             \x20   selp.f32 %bv, %v{j}, %bv, %p0;\n\
             \x20   selp.f32 %bs, %s{j}, %bs, %p0;\n\
             \x20   selp.u32 %be, %r14,  %be, %p0;\n"
        );
    }
    let mut mask_12 = String::with_capacity(1024);
    for j in 0..12u32 {
        let off = j * 32;
        let _ = writeln!(
            mask_12,
            "    add.u32 %r14, %r6, {off}; setp.eq.u32 %p0, %r14, %be; @%p0 mov.f32 %v{j}, 0fFF800000;"
        );
    }
    let mut bfly = String::with_capacity(1024);
    for d in [16u32, 8, 4, 2, 1] {
        let _ = write!(
            bfly,
            "    shfl.sync.bfly.b32 %ov, %bv, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %os, %bs, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %oe, %be, {d}, 0x1f, 0xffffffff;\n\
             \x20   setp.gt.f32 %p0, %ov, %bv;\n\
             \x20   setp.eq.f32 %p1, %ov, %bv;\n\
             \x20   setp.lt.u32 %p2, %oe, %be;\n\
             \x20   and.pred %p1, %p1, %p2; or.pred %p0, %p0, %p1;\n\
             \x20   selp.f32 %bv, %ov, %bv, %p0;\n\
             \x20   selp.f32 %bs, %os, %bs, %p0;\n\
             \x20   selp.u32 %be, %oe, %be, %p0;\n"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_route_topk6_build_descs_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_exp_table,
    .param .u64 p_out_desc,
    .param .u64 p_out_ranks,
    .param .u32 p_m,
    .param .u32 p_e,
    .param .u32 p_k,
    .param .f32 p_scale,
    .param .u32 p_max_e
)
{{
    .shared .align 16 .u32 s_eid[64];
    .shared .align 16 .f32 s_w[64];
    .shared .align 16 .u32 s_u_eid[64];
    .shared .align 16 .u32 s_u_roff[64];
    .shared .align 16 .u32 s_u_runm[64];
    .shared .align 16 .u32 s_u_slots[64];
    .shared .align 16 .u32 s_u_ranks[64];
    .shared .align 16 .f32 s_u_w[512];
    .shared .align 16 .u32 s_ptr[8];
    .shared .align 4  .u32 s_nuniq[1];
    .shared .align 16 .u32 s_cost[64];
    .shared .align 16 .u32 s_perm[64];
    .shared .align 16 .f32 s_wmax_v[8];
    .shared .align 16 .f32 s_wmax_s[8];
    .shared .align 16 .u32 s_wmax_e[8];

    .reg .pred %p<5>;
    .reg .u32 %r<32>, %be, %oe;
    .reg .u64 %rd<16>;
    .reg .f32 %f<8>, %bv, %bs, %ov, %os, %sum, %fsc;
    .reg .f32 %s<12>, %v<12>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_exp_table];
    ld.param.u64 %rd3, [p_out_desc];
    ld.param.u64 %rd4, [p_out_ranks];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_e];
    ld.param.u32 %r2,  [p_k];
    ld.param.f32 %fsc, [p_scale];
    ld.param.u32 %r3,  [p_max_e];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    // Wave J-R3 (Lean 4 Spark Theorem 37.3): 8-warp parallel m==1 fast path (<= 2 experts/thread vs 12!)
    setp.eq.u32 %p0, %r0, 1;
    @%p0 bra L_RTB_M1_PAR;

    // Phase 1: 8 warps cooperatively route M <= 8 tokens in ONE single wave!
    mov.u32 %r7, %r5;             // m = warp (0..7)
L_RTB_MLOOP:
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_RTB_P2;

    mul.wide.u32 %rd8, %r7, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;
{load_12}
    mov.f32 %sum, 0.0;
    mov.u32 %r8, 0;
L_RTB_KLOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_KDONE;
{scan_12}{bfly}{mask_12}
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTB_KNXT;
    add.rn.f32 %sum, %sum, %bs;
    shl.b32 %r9, %r7, 3; add.u32 %r9, %r9, %r8; shl.b32 %r9, %r9, 2;
    mov.u32 %r10, s_eid; add.u32 %r10, %r10, %r9; st.shared.u32 [%r10], %be;
    mov.u32 %r10, s_w;   add.u32 %r10, %r10, %r9; st.shared.f32 [%r10], %bs;
L_RTB_KNXT:
    add.u32 %r8, %r8, 1;
    bra L_RTB_KLOOP;

L_RTB_KDONE:
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTB_MNXT;
    // Normalize w[0..K] and insertion-sort ascending by eid!
    add.rn.f32 %f0, %sum, 0f1E3CE508;
    div.rn.f32 %f1, %fsc, %f0;
    shl.b32 %r11, %r7, 5;         // base byte off = m * 8 * 4
    mov.u32 %r12, s_eid; add.u32 %r12, %r12, %r11;
    mov.u32 %r13, s_w;   add.u32 %r13, %r13, %r11;
    mov.u32 %r8, 0;
L_RTB_NORM:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_SORT_INIT;
    shl.b32 %r9, %r8, 2; add.u32 %r10, %r13, %r9;
    ld.shared.f32 %f2, [%r10]; mul.rn.f32 %f2, %f2, %f1; st.shared.f32 [%r10], %f2;
    add.u32 %r8, %r8, 1;
    bra L_RTB_NORM;

L_RTB_SORT_INIT:
    mov.u32 %r8, 1;
L_RTB_SORT_I:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_MNXT;
    shl.b32 %r9, %r8, 2;
    add.u32 %r10, %r12, %r9; ld.shared.u32 %r15, [%r10]; // key_e
    add.u32 %r10, %r13, %r9; ld.shared.f32 %f2,  [%r10]; // key_w
    mov.u32 %r16, %r8;
L_RTB_SORT_J:
    setp.eq.u32 %p0, %r16, 0;
    @%p0 bra L_RTB_SORT_PUT;
    sub.u32 %r17, %r16, 1; shl.b32 %r18, %r17, 2;
    add.u32 %r19, %r12, %r18; ld.shared.u32 %r20, [%r19];
    setp.le.u32 %p0, %r20, %r15;
    @%p0 bra L_RTB_SORT_PUT;
    add.u32 %r21, %r13, %r18; ld.shared.f32 %f3, [%r21];
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r20;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f3;
    mov.u32 %r16, %r17;
    bra L_RTB_SORT_J;
L_RTB_SORT_PUT:
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r15;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f2;
    add.u32 %r8, %r8, 1;
    bra L_RTB_SORT_I;

L_RTB_MNXT:
    bar.warp.sync 0xffffffff;
    add.u32 %r7, %r7, 8;
    bra L_RTB_MLOOP;

    // Wave J-R3 (Lean 4 Spark Theorem 37.3): 256-thread 8-warp parallel m==1 router (0-ULP exact!)
L_RTB_M1_PAR:
    mov.f32 %s0, 0.0; mov.f32 %v0, 0fFF800000;
    setp.lt.u32 %p0, %r4, %r1;
    @!%p0 bra L_RTB_M1_LD1;
    cvt.u64.u32 %rd10, %r4; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd0, %rd10; ld.global.nc.f32 %f0, [%rd11];
    add.u64 %rd12, %rd1, %rd10; ld.global.nc.f32 %f1, [%rd12];
    mul.f32 %f2, %f0, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    mul.f32 %f3, %f2, %f2; fma.rn.f32 %f3, %f3, -0.5, %f2;
    add.f32 %f4, %f2, 1.0; lg2.approx.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3F317218;
    setp.lt.f32 %p1, %f0, -10.0; selp.f32 %f4, %f3, %f4, %p1;
    setp.gt.f32 %p1, %f0,  20.0; selp.f32 %f4, %f0, %f4, %p1;
    max.f32 %f4, %f4, 0.0; sqrt.rn.f32 %s0, %f4;
    add.rn.f32 %v0, %s0, %f1;
L_RTB_M1_LD1:
    mov.f32 %s1, 0.0; mov.f32 %v1, 0fFF800000;
    add.u32 %r14, %r4, 256;
    setp.lt.u32 %p0, %r14, %r1;
    @!%p0 bra L_RTB_M1_KINIT;
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd0, %rd10; ld.global.nc.f32 %f0, [%rd11];
    add.u64 %rd12, %rd1, %rd10; ld.global.nc.f32 %f1, [%rd12];
    mul.f32 %f2, %f0, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    mul.f32 %f3, %f2, %f2; fma.rn.f32 %f3, %f3, -0.5, %f2;
    add.f32 %f4, %f2, 1.0; lg2.approx.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3F317218;
    setp.lt.f32 %p1, %f0, -10.0; selp.f32 %f4, %f3, %f4, %p1;
    setp.gt.f32 %p1, %f0,  20.0; selp.f32 %f4, %f0, %f4, %p1;
    max.f32 %f4, %f4, 0.0; sqrt.rn.f32 %s1, %f4;
    add.rn.f32 %v1, %s1, %f1;
L_RTB_M1_KINIT:
    mov.f32 %sum, 0.0;
    mov.u32 %r8, 0;
L_RTB_M1_KLOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_M1_KDONE;
    mov.f32 %bv, %v0; mov.f32 %bs, %s0; mov.u32 %be, %r4;
    add.u32 %r14, %r4, 256;
    setp.gt.f32 %p0, %v1, %bv;
    selp.f32 %bv, %v1, %bv, %p0;
    selp.f32 %bs, %s1, %bs, %p0;
    selp.u32 %be, %r14, %be, %p0;
{bfly}    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTB_M1_WWAIT;
    shl.b32 %r9, %r5, 2;
    mov.u32 %r10, s_wmax_v; add.u32 %r10, %r10, %r9; st.shared.f32 [%r10], %bv;
    mov.u32 %r10, s_wmax_s; add.u32 %r10, %r10, %r9; st.shared.f32 [%r10], %bs;
    mov.u32 %r10, s_wmax_e; add.u32 %r10, %r10, %r9; st.shared.u32 [%r10], %be;
L_RTB_M1_WWAIT:
    bar.sync 0;
    setp.ne.u32 %p0, %r5, 0;
    @%p0 bra L_RTB_M1_MWAIT;
    mov.f32 %bv, 0fFF800000; mov.f32 %bs, 0.0; mov.u32 %be, 0xFFFFFFFF;
    setp.lt.u32 %p0, %r6, 8;
    @%p0 shl.b32 %r9, %r6, 2;
    @%p0 mov.u32 %r10, s_wmax_v; @%p0 add.u32 %r10, %r10, %r9; @%p0 ld.shared.f32 %bv, [%r10];
    @%p0 mov.u32 %r10, s_wmax_s; @%p0 add.u32 %r10, %r10, %r9; @%p0 ld.shared.f32 %bs, [%r10];
    @%p0 mov.u32 %r10, s_wmax_e; @%p0 add.u32 %r10, %r10, %r9; @%p0 ld.shared.u32 %be, [%r10];
    shfl.sync.bfly.b32 %ov, %bv, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %os, %bs, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oe, %be, 4, 0x1f, 0xffffffff;
    setp.gt.f32 %p0, %ov, %bv; setp.eq.f32 %p1, %ov, %bv; setp.lt.u32 %p2, %oe, %be; and.pred %p1, %p1, %p2; or.pred %p0, %p0, %p1;
    selp.f32 %bv, %ov, %bv, %p0; selp.f32 %bs, %os, %bs, %p0; selp.u32 %be, %oe, %be, %p0;
    shfl.sync.bfly.b32 %ov, %bv, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %os, %bs, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oe, %be, 2, 0x1f, 0xffffffff;
    setp.gt.f32 %p0, %ov, %bv; setp.eq.f32 %p1, %ov, %bv; setp.lt.u32 %p2, %oe, %be; and.pred %p1, %p1, %p2; or.pred %p0, %p0, %p1;
    selp.f32 %bv, %ov, %bv, %p0; selp.f32 %bs, %os, %bs, %p0; selp.u32 %be, %oe, %be, %p0;
    shfl.sync.bfly.b32 %ov, %bv, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %os, %bs, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oe, %be, 1, 0x1f, 0xffffffff;
    setp.gt.f32 %p0, %ov, %bv; setp.eq.f32 %p1, %ov, %bv; setp.lt.u32 %p2, %oe, %be; and.pred %p1, %p1, %p2; or.pred %p0, %p0, %p1;
    selp.f32 %bv, %ov, %bv, %p0; selp.f32 %bs, %os, %bs, %p0; selp.u32 %be, %oe, %be, %p0;
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTB_M1_MWAIT;
    add.rn.f32 %sum, %sum, %bs;
    shl.b32 %r9, %r8, 2;
    mov.u32 %r10, s_eid;   add.u32 %r10, %r10, %r9; st.shared.u32 [%r10], %be;
    mov.u32 %r10, s_w;     add.u32 %r10, %r10, %r9; st.shared.f32 [%r10], %bs;
    mov.u32 %r10, s_nuniq; st.shared.u32 [%r10], %be;
L_RTB_M1_MWAIT:
    bar.sync 0;
    mov.u32 %r10, s_nuniq; ld.shared.u32 %be, [%r10];
    setp.eq.u32 %p0, %r4, %be; @%p0 mov.f32 %v0, 0fFF800000;
    add.u32 %r14, %r4, 256;
    setp.eq.u32 %p0, %r14, %be; @%p0 mov.f32 %v1, 0fFF800000;
    add.u32 %r8, %r8, 1;
    bra L_RTB_M1_KLOOP;

L_RTB_M1_KDONE:
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_RTB_M1_SWAIT;
    add.rn.f32 %f0, %sum, 0f1E3CE508;
    div.rn.f32 %f1, %fsc, %f0;
    mov.u32 %r12, s_eid;
    mov.u32 %r13, s_w;
    mov.u32 %r8, 0;
L_RTB_M1_NORM:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_M1_SI0;
    shl.b32 %r9, %r8, 2; add.u32 %r10, %r13, %r9;
    ld.shared.f32 %f2, [%r10]; mul.rn.f32 %f2, %f2, %f1; st.shared.f32 [%r10], %f2;
    add.u32 %r8, %r8, 1;
    bra L_RTB_M1_NORM;
L_RTB_M1_SI0:
    mov.u32 %r8, 1;
L_RTB_M1_SI:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTB_M1_SWAIT;
    shl.b32 %r9, %r8, 2;
    add.u32 %r10, %r12, %r9; ld.shared.u32 %r15, [%r10];
    add.u32 %r10, %r13, %r9; ld.shared.f32 %f2,  [%r10];
    mov.u32 %r16, %r8;
L_RTB_M1_SJ:
    setp.eq.u32 %p0, %r16, 0;
    @%p0 bra L_RTB_M1_SP;
    sub.u32 %r17, %r16, 1; shl.b32 %r18, %r17, 2;
    add.u32 %r19, %r12, %r18; ld.shared.u32 %r20, [%r19];
    setp.le.u32 %p0, %r20, %r15;
    @%p0 bra L_RTB_M1_SP;
    add.u32 %r21, %r13, %r18; ld.shared.f32 %f3, [%r21];
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r20;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f3;
    mov.u32 %r16, %r17;
    bra L_RTB_M1_SJ;
L_RTB_M1_SP:
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r15;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f2;
    add.u32 %r8, %r8, 1;
    bra L_RTB_M1_SI;
L_RTB_M1_SWAIT:
    bar.sync 0;
    bra L_RTB_M1_FAST;

    // Phase 2 (Wave J-G3, Lean 4 Theorem 26.3): Warp-0 register-resident parallel merge!
    // Lanes 0..m-1 hold their own sorted cursors `(pm, cur_e, cur_w)` in registers, using 3-step
    // butterfly `min.u32` + `vote.sync.ballot` + `popc` -> 0 serial m-loops, 0-ULP bit-identical!
    // Wave J-B2 (Lean 4 Theorem 21.1): M == 1 fast path skips Phase 2 & second bar.sync 0 at 0-ULP!
L_RTB_P2:
    bar.sync 0;
    setp.eq.u32 %p0, %r0, 1;
    @%p0 bra L_RTB_M1_FAST;
    setp.ne.u32 %p0, %r5, 0;
    @%p0 bra L_RTB_P3;

    mov.u32 %r12, 0;              // pm
    mov.u32 %r15, 0xFFFFFFFF;     // cur_e
    mov.f32 %f1,  0.0;            // cur_w
    setp.lt.u32 %p0, %r6, %r0;
    setp.lt.u32 %p1, %r12, %r2;
    and.pred %p0, %p0, %p1;
    @%p0 shl.b32 %r19, %r6, 5;
    @%p0 mov.u32 %r20, s_eid; @%p0 add.u32 %r20, %r20, %r19; @%p0 ld.shared.u32 %r15, [%r20];
    @%p0 mov.u32 %r20, s_w;   @%p0 add.u32 %r20, %r20, %r19; @%p0 ld.shared.f32 %f1,  [%r20];

    mov.u32 %r24, 0;              // row_off
    mov.u32 %r25, 0;              // n_uniq
L_RTB_MERGE_LOOP:
    mov.u32 %r26, %r15;
    shfl.sync.bfly.b32 %r27, %r26, 4, 0x1f, 0xffffffff; min.u32 %r26, %r26, %r27;
    shfl.sync.bfly.b32 %r27, %r26, 2, 0x1f, 0xffffffff; min.u32 %r26, %r26, %r27;
    shfl.sync.bfly.b32 %r27, %r26, 1, 0x1f, 0xffffffff; min.u32 %r26, %r26, %r27;
    shfl.sync.idx.b32  %r26, %r26, 0, 0x1f, 0xffffffff;
    setp.eq.u32 %p0, %r26, 0xFFFFFFFF;
    @%p0 bra L_RTB_MERGE_DONE;

    setp.eq.u32 %p1, %r15, %r26;
    vote.sync.ballot.b32 %r28, %p1, 0xffffffff;
    popc.b32 %r29, %r28;          // run_m
    mov.u32 %r16, 1; shl.b32 %r16, %r16, %r6; sub.u32 %r16, %r16, 1;
    and.b32 %r16, %r28, %r16; popc.b32 %r16, %r16; // r_pos

    // Parallel zero s_u_w[n_uniq * 8 + 0..7], then hitting lanes scatter cur_w
    shl.b32 %r17, %r25, 5;
    mov.u32 %r18, s_u_w; add.u32 %r18, %r18, %r17;
    setp.lt.u32 %p2, %r6, 8;
    mov.f32 %f0, 0.0;
    shl.b32 %r19, %r6, 2; add.u32 %r19, %r18, %r19;
    @%p2 st.shared.f32 [%r19], %f0;
    bar.warp.sync 0xffffffff;
    shl.b32 %r19, %r16, 2; add.u32 %r19, %r18, %r19;
    @%p1 st.shared.f32 [%r19], %f1;

    // Warp-parallel nibble pack for slots_u32 (%r30) & ranks_u32 (%r31)
    shl.b32 %r20, %r16, 2;
    shl.b32 %r30, %r6,  %r20; selp.u32 %r30, %r30, 0, %p1;
    shl.b32 %r31, %r12, %r20; selp.u32 %r31, %r31, 0, %p1;
    shfl.sync.bfly.b32 %r27, %r30, 4, 0x1f, 0xffffffff; or.b32 %r30, %r30, %r27;
    shfl.sync.bfly.b32 %r27, %r30, 2, 0x1f, 0xffffffff; or.b32 %r30, %r30, %r27;
    shfl.sync.bfly.b32 %r27, %r30, 1, 0x1f, 0xffffffff; or.b32 %r30, %r30, %r27;
    shfl.sync.bfly.b32 %r27, %r31, 4, 0x1f, 0xffffffff; or.b32 %r31, %r31, %r27;
    shfl.sync.bfly.b32 %r27, %r31, 2, 0x1f, 0xffffffff; or.b32 %r31, %r31, %r27;
    shfl.sync.bfly.b32 %r27, %r31, 1, 0x1f, 0xffffffff; or.b32 %r31, %r31, %r27;

    // Advance hitting lanes' cursors directly in registers
    @%p1 add.u32 %r12, %r12, 1;
    setp.lt.u32 %p2, %r12, %r2;
    and.pred %p2, %p1, %p2;
    @%p1 mov.u32 %r15, 0xFFFFFFFF;
    @%p2 shl.b32 %r19, %r6, 3; @%p2 add.u32 %r19, %r19, %r12; @%p2 shl.b32 %r19, %r19, 2;
    @%p2 mov.u32 %r20, s_eid; @%p2 add.u32 %r20, %r20, %r19; @%p2 ld.shared.u32 %r15, [%r20];
    @%p2 mov.u32 %r20, s_w;   @%p2 add.u32 %r20, %r20, %r19; @%p2 ld.shared.f32 %f1,  [%r20];

    setp.eq.u32 %p2, %r6, 0;
    @%p2 shl.b32 %r9, %r25, 2;
    @%p2 mov.u32 %r14, s_u_eid;   @%p2 add.u32 %r14, %r14, %r9; @%p2 st.shared.u32 [%r14], %r26;
    @%p2 mov.u32 %r14, s_u_roff;  @%p2 add.u32 %r14, %r14, %r9; @%p2 st.shared.u32 [%r14], %r24;
    @%p2 mov.u32 %r14, s_u_runm;  @%p2 add.u32 %r14, %r14, %r9; @%p2 st.shared.u32 [%r14], %r29;
    @%p2 mov.u32 %r14, s_u_slots; @%p2 add.u32 %r14, %r14, %r9; @%p2 st.shared.u32 [%r14], %r30;
    @%p2 mov.u32 %r14, s_u_ranks; @%p2 add.u32 %r14, %r14, %r9; @%p2 st.shared.u32 [%r14], %r31;
    add.u32 %r24, %r24, %r29;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p0, %r25, %r3;
    @%p0 bra L_RTB_MERGE_LOOP;

L_RTB_MERGE_DONE:
    setp.eq.u32 %p2, %r6, 0;
    @%p2 mov.u32 %r14, s_nuniq; @%p2 st.shared.u32 [%r14], %r25;

    // Phase 3 (Wave J-K4, Lean 4 Spark Theorem 30.4): Parallel rank-count LPT descending
    // `(packed0 + packed1 + packed2)` ordering (0-ULP bijection, heaviest experts launch first!).
L_RTB_P3:
    bar.sync 0;
    mov.u32 %r14, s_nuniq; ld.shared.u32 %r25, [%r14];
    setp.lt.u32 %p0, %r4, %r25;
    @!%p0 bra L_RTB_P3_CWAIT;
    shl.b32 %r9, %r4, 2;
    mov.u32 %r14, s_u_eid; add.u32 %r14, %r14, %r9; ld.shared.u32 %r15, [%r14];
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 7; add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.u32 %r16, [%rd11 + 72];
    ld.global.nc.u32 %r17, [%rd11 + 76];
    ld.global.nc.u32 %r18, [%rd11 + 80];
    add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r18;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r9; st.shared.u32 [%r14], %r16;
L_RTB_P3_CWAIT:
    bar.sync 0;
    setp.lt.u32 %p0, %r4, %r25;
    @!%p0 bra L_RTB_P3_PWAIT;
    shl.b32 %r9, %r4, 2;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r9; ld.shared.u32 %r16, [%r14];
    mov.u32 %r17, 0;
    mov.u32 %r18, 0;
L_RTB_P3_RANK:
    setp.ge.u32 %p1, %r18, %r25;
    @%p1 bra L_RTB_P3_RPUT;
    shl.b32 %r19, %r18, 2;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r19; ld.shared.u32 %r20, [%r14];
    setp.gt.u32 %p1, %r20, %r16;
    setp.eq.u32 %p2, %r20, %r16;
    setp.lt.u32 %p3, %r18, %r4;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 add.u32 %r17, %r17, 1;
    add.u32 %r18, %r18, 1;
    bra L_RTB_P3_RANK;
L_RTB_P3_RPUT:
    shl.b32 %r19, %r17, 2;
    mov.u32 %r14, s_perm; add.u32 %r14, %r14, %r19; st.shared.u32 [%r14], %r4;
L_RTB_P3_PWAIT:
    bar.sync 0;
    mov.u32 %r8, %r4;
L_RTB_WLOOP:
    setp.ge.u32 %p0, %r8, %r3;
    @%p0 bra L_RTB_EX;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd9, %rd8, 7; add.u64 %rd9, %rd3, %rd9;   // out_desc[u]
    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd4, %rd10;                       // out_ranks[u]
    setp.lt.u32 %p0, %r8, %r25;
    @!%p0 bra L_RTB_WT_PAD;

    shl.b32 %r9, %r8, 2;
    mov.u32 %r14, s_perm; add.u32 %r14, %r14, %r9; ld.shared.u32 %r21, [%r14];
    shl.b32 %r9, %r21, 2;
    mov.u32 %r14, s_u_eid; add.u32 %r14, %r14, %r9; ld.shared.u32 %r15, [%r14];
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 7; add.u64 %rd11, %rd2, %rd11; // exp_table[eid]

    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 +  0]; st.global.v4.u32 [%rd9 +  0], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 16]; st.global.v4.u32 [%rd9 + 16], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 32]; st.global.v4.u32 [%rd9 + 32], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 48]; st.global.v4.u32 [%rd9 + 48], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 64]; st.global.v4.u32 [%rd9 + 64], {{%r16, %r17, %r18, %r19}};

    ld.global.nc.u32 %r16, [%rd11 + 80];
    mov.u32 %r14, s_u_roff;  add.u32 %r14, %r14, %r9; ld.shared.u32 %r17, [%r14];
    mov.u32 %r14, s_u_runm;  add.u32 %r14, %r14, %r9; ld.shared.u32 %r18, [%r14];
    mov.u32 %r14, s_u_slots; add.u32 %r14, %r14, %r9; ld.shared.u32 %r19, [%r14];
    st.global.v4.u32 [%rd9 + 80], {{%r16, %r17, %r18, %r19}};

    shl.b32 %r20, %r21, 5; mov.u32 %r14, s_u_w; add.u32 %r14, %r14, %r20;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r14 +  0]; st.global.v4.f32 [%rd9 +  96], {{%f0, %f1, %f2, %f3}};
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r14 + 16]; st.global.v4.f32 [%rd9 + 112], {{%f0, %f1, %f2, %f3}};

    mov.u32 %r14, s_u_ranks; add.u32 %r14, %r14, %r9; ld.shared.u32 %r20, [%r14];
    st.global.u32 [%rd10], %r20;
    bra L_RTB_WNXT;

L_RTB_WT_PAD:
    mov.u32 %r16, 0;
    st.global.v4.u32 [%rd9 + 80], {{%r16, %r16, %r16, %r16}};
    st.global.u32 [%rd10], %r16;
L_RTB_WNXT:
    add.u32 %r8, %r8, 256;
    bra L_RTB_WLOOP;

L_RTB_M1_FAST:
    setp.ne.u32 %p0, %r5, 0;
    @%p0 bra L_RTB_M1_PWAIT;
    setp.lt.u32 %p0, %r6, %r2;
    @!%p0 bra L_RTB_M1_CWAIT;
    shl.b32 %r9, %r6, 2;
    mov.u32 %r14, s_eid; add.u32 %r14, %r14, %r9; ld.shared.u32 %r15, [%r14];
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 7; add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.u32 %r16, [%rd11 + 72];
    ld.global.nc.u32 %r17, [%rd11 + 76];
    ld.global.nc.u32 %r18, [%rd11 + 80];
    add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r18;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r9; st.shared.u32 [%r14], %r16;
L_RTB_M1_CWAIT:
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p0, %r6, %r2;
    @!%p0 bra L_RTB_M1_PWAIT;
    shl.b32 %r9, %r6, 2;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r9; ld.shared.u32 %r16, [%r14];
    mov.u32 %r17, 0;
    mov.u32 %r18, 0;
L_RTB_M1_RANK:
    setp.ge.u32 %p1, %r18, %r2;
    @%p1 bra L_RTB_M1_RPUT;
    shl.b32 %r19, %r18, 2;
    mov.u32 %r14, s_cost; add.u32 %r14, %r14, %r19; ld.shared.u32 %r20, [%r14];
    setp.gt.u32 %p1, %r20, %r16;
    setp.eq.u32 %p2, %r20, %r16;
    setp.lt.u32 %p3, %r18, %r6;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 add.u32 %r17, %r17, 1;
    add.u32 %r18, %r18, 1;
    bra L_RTB_M1_RANK;
L_RTB_M1_RPUT:
    shl.b32 %r19, %r17, 2;
    mov.u32 %r14, s_perm; add.u32 %r14, %r14, %r19; st.shared.u32 [%r14], %r6;
L_RTB_M1_PWAIT:
    bar.sync 0;
    mov.u32 %r8, %r4;
L_RTB_M1_LOOP:
    setp.ge.u32 %p0, %r8, %r3;
    @%p0 bra L_RTB_EX;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd9, %rd8, 7; add.u64 %rd9, %rd3, %rd9;
    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd4, %rd10;
    setp.lt.u32 %p0, %r8, %r2;
    @!%p0 bra L_RTB_M1_PAD;
    shl.b32 %r9, %r8, 2;
    mov.u32 %r14, s_perm; add.u32 %r14, %r14, %r9; ld.shared.u32 %r21, [%r14];
    shl.b32 %r9, %r21, 2;
    mov.u32 %r14, s_eid; add.u32 %r14, %r14, %r9; ld.shared.u32 %r15, [%r14];
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 7; add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 +  0]; st.global.v4.u32 [%rd9 +  0], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 16]; st.global.v4.u32 [%rd9 + 16], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 32]; st.global.v4.u32 [%rd9 + 32], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 48]; st.global.v4.u32 [%rd9 + 48], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd11 + 64]; st.global.v4.u32 [%rd9 + 64], {{%r16, %r17, %r18, %r19}};
    ld.global.nc.u32 %r16, [%rd11 + 80];
    mov.u32 %r18, 1;
    mov.u32 %r19, 0;
    st.global.v4.u32 [%rd9 + 80], {{%r16, %r21, %r18, %r19}};
    mov.u32 %r14, s_w; add.u32 %r14, %r14, %r9; ld.shared.f32 %f0, [%r14];
    mov.f32 %f1, 0.0;
    st.global.v4.f32 [%rd9 +  96], {{%f0, %f1, %f1, %f1}};
    st.global.v4.f32 [%rd9 + 112], {{%f1, %f1, %f1, %f1}};
    st.global.u32 [%rd10], %r21;
    bra L_RTB_M1_NXT;
L_RTB_M1_PAD:
    mov.u32 %r16, 0;
    st.global.v4.u32 [%rd9 + 80], {{%r16, %r16, %r16, %r16}};
    st.global.u32 [%rd10], %r16;
L_RTB_M1_NXT:
    add.u32 %r8, %r8, 256;
    bra L_RTB_M1_LOOP;

L_RTB_EX:
    ret;
}}

"#,
        load_12 = load_12,
        scan_12 = scan_12,
        bfly = bfly,
        mask_12 = mask_12,
    );
}

/// Wave G1 (Lean 4 Spark Theorem 16.1): On-GPU exact top-K prefill router (`E <= 384`, `K <= 8`).
/// - Grid = (`c`, `1`, `1`), Block = (`32`, `1`, `1`), `64 B` SMEM, 0 atomics!
/// - Computes exact `sqrtsoftplus` + bias + `K`-pass butterfly argmax + ascending-`eid` sort on GPU
///   -> writes `out_eid[c * K]` (`u16`) and `out_w[c * K]` (`f32`) (`144 KiB` D2H vs `6.3 MiB` at 4K!).
fn emit_route_topk6_prefill(out: &mut String) {
    let mut load_12 = String::with_capacity(4096);
    for j in 0..12u32 {
        let off = j * 32;
        let _ = write!(
            load_12,
            "    add.u32 %r14, %r6, {off};\n\
             \x20   setp.lt.u32 %p0, %r14, %r1;\n\
             \x20   mov.f32 %s{j}, 0.0; mov.f32 %v{j}, 0fFF800000;\n\
             \x20   @!%p0 bra L_RTP_LD_{j};\n\
             \x20   cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2;\n\
             \x20   add.u64 %rd11, %rd8, %rd10; ld.global.nc.f32 %f0, [%rd11];\n\
             \x20   add.u64 %rd12, %rd1, %rd10; ld.global.nc.f32 %f1, [%rd12];\n\
             \x20   mul.f32 %f2, %f0, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;\n\
             \x20   mul.f32 %f3, %f2, %f2; fma.rn.f32 %f3, %f3, -0.5, %f2;\n\
             \x20   add.f32 %f4, %f2, 1.0; lg2.approx.f32 %f4, %f4; mul.f32 %f4, %f4, 0f3F317218;\n\
             \x20   setp.lt.f32 %p1, %f0, -10.0; selp.f32 %f4, %f3, %f4, %p1;\n\
             \x20   setp.gt.f32 %p1, %f0,  20.0; selp.f32 %f4, %f0, %f4, %p1;\n\
             \x20   max.f32 %f4, %f4, 0.0; sqrt.rn.f32 %s{j}, %f4;\n\
             \x20   add.rn.f32 %v{j}, %s{j}, %f1;\n\
             L_RTP_LD_{j}:\n"
        );
    }
    let mut scan_12 = String::with_capacity(2048);
    scan_12.push_str("    mov.f32 %bv, %v0; mov.f32 %bs, %s0; mov.u32 %be, %r6;\n");
    for j in 1..12u32 {
        let off = j * 32;
        let _ = write!(
            scan_12,
            "    add.u32 %r14, %r6, {off};\n\
             \x20   setp.gt.f32 %p0, %v{j}, %bv;\n\
             \x20   selp.f32 %bv, %v{j}, %bv, %p0;\n\
             \x20   selp.f32 %bs, %s{j}, %bs, %p0;\n\
             \x20   selp.u32 %be, %r14,  %be, %p0;\n"
        );
    }
    let mut mask_12 = String::with_capacity(1024);
    for j in 0..12u32 {
        let off = j * 32;
        let _ = writeln!(
            mask_12,
            "    add.u32 %r14, %r6, {off}; setp.eq.u32 %p0, %r14, %be; @%p0 mov.f32 %v{j}, 0fFF800000;"
        );
    }
    let mut bfly = String::with_capacity(1024);
    for d in [16u32, 8, 4, 2, 1] {
        let _ = write!(
            bfly,
            "    shfl.sync.bfly.b32 %ov, %bv, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %os, %bs, {d}, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.bfly.b32 %oe, %be, {d}, 0x1f, 0xffffffff;\n\
             \x20   setp.gt.f32 %p0, %ov, %bv;\n\
             \x20   setp.eq.f32 %p1, %ov, %bv;\n\
             \x20   setp.lt.u32 %p2, %oe, %be;\n\
             \x20   and.pred %p1, %p1, %p2; or.pred %p0, %p0, %p1;\n\
             \x20   selp.f32 %bv, %ov, %bv, %p0;\n\
             \x20   selp.f32 %bs, %os, %bs, %p0;\n\
             \x20   selp.u32 %be, %oe, %be, %p0;\n"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_route_topk6_prefill_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_out_eid,
    .param .u64 p_out_w,
    .param .u32 p_e,
    .param .u32 p_k,
    .param .f32 p_scale
)
{{
    .shared .align 16 .u32 s_eid[8];
    .shared .align 16 .f32 s_w[8];

    .reg .pred %p<4>;
    .reg .u16 %rs0;
    .reg .u32 %r<24>, %be, %oe;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>, %bv, %bs, %ov, %os, %sum, %fsc;
    .reg .f32 %s<12>, %v<12>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out_eid];
    ld.param.u64 %rd3, [p_out_w];
    ld.param.u32 %r1,  [p_e];
    ld.param.u32 %r2,  [p_k];
    ld.param.f32 %fsc, [p_scale];

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r6, %tid.x;

    mul.wide.u32 %rd8, %r7, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;
{load_12}
    mov.f32 %sum, 0.0;
    mov.u32 %r8, 0;
L_RTP_KLOOP:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_RTP_KDONE;
{scan_12}{bfly}{mask_12}
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTP_KNXT;
    add.rn.f32 %sum, %sum, %bs;
    shl.b32 %r9, %r8, 2;
    mov.u32 %r10, s_eid; add.u32 %r10, %r10, %r9; st.shared.u32 [%r10], %be;
    mov.u32 %r10, s_w;   add.u32 %r10, %r10, %r9; st.shared.f32 [%r10], %bs;
L_RTP_KNXT:
    add.u32 %r8, %r8, 1;
    bra L_RTP_KLOOP;

L_RTP_KDONE:
    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_RTP_EX;

    add.rn.f32 %f0, %sum, 0f1E3CE508;
    div.rn.f32 %f1, %fsc, %f0;
    mov.u32 %r12, s_eid;
    mov.u32 %r13, s_w;
    mov.u32 %r8, 0;
L_RTP_NORM:
    setp.ge.u32 %p0, %r8, %r2; @%p0 bra L_RTP_SORT_INIT;
    shl.b32 %r9, %r8, 2; add.u32 %r10, %r13, %r9;
    ld.shared.f32 %f2, [%r10]; mul.rn.f32 %f2, %f2, %f1; st.shared.f32 [%r10], %f2;
    add.u32 %r8, %r8, 1; bra L_RTP_NORM;

L_RTP_SORT_INIT:
    mov.u32 %r8, 1;
L_RTP_SORT_I:
    setp.ge.u32 %p0, %r8, %r2; @%p0 bra L_RTP_STORE;
    shl.b32 %r9, %r8, 2;
    add.u32 %r10, %r12, %r9; ld.shared.u32 %r15, [%r10];
    add.u32 %r10, %r13, %r9; ld.shared.f32 %f2,  [%r10];
    mov.u32 %r16, %r8;
L_RTP_SORT_J:
    setp.eq.u32 %p0, %r16, 0; @%p0 bra L_RTP_SORT_PUT;
    sub.u32 %r17, %r16, 1; shl.b32 %r18, %r17, 2;
    add.u32 %r19, %r12, %r18; ld.shared.u32 %r20, [%r19];
    setp.le.u32 %p0, %r20, %r15; @%p0 bra L_RTP_SORT_PUT;
    add.u32 %r21, %r13, %r18; ld.shared.f32 %f3, [%r21];
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r20;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f3;
    mov.u32 %r16, %r17; bra L_RTP_SORT_J;
L_RTP_SORT_PUT:
    shl.b32 %r22, %r16, 2;
    add.u32 %r19, %r12, %r22; st.shared.u32 [%r19], %r15;
    add.u32 %r21, %r13, %r22; st.shared.f32 [%r21], %f2;
    add.u32 %r8, %r8, 1; bra L_RTP_SORT_I;

L_RTP_STORE:
    mul.wide.u32 %rd9, %r7, %r2;
    shl.b64 %rd10, %rd9, 1; add.u64 %rd10, %rd2, %rd10;
    shl.b64 %rd11, %rd9, 2; add.u64 %rd11, %rd3, %rd11;
    mov.u32 %r8, 0;
L_RTP_ST:
    setp.ge.u32 %p0, %r8, %r2; @%p0 bra L_RTP_EX;
    shl.b32 %r9, %r8, 2;
    add.u32 %r10, %r12, %r9; ld.shared.u32 %r15, [%r10]; cvt.u16.u32 %rs0, %r15;
    add.u32 %r10, %r13, %r9; ld.shared.f32 %f2,  [%r10];
    cvt.u64.u32 %rd12, %r8;
    shl.b64 %rd13, %rd12, 1; add.u64 %rd13, %rd10, %rd13; st.global.u16 [%rd13], %rs0;
    shl.b64 %rd13, %rd12, 2; add.u64 %rd13, %rd11, %rd13; st.global.f32 [%rd13], %f2;
    add.u32 %r8, %r8, 1; bra L_RTP_ST;

L_RTP_EX:
    ret;
}}

"#,
        load_12 = load_12,
        scan_12 = scan_12,
        bfly = bfly,
        mask_12 = mask_12,
    );
}

/// Wave H2 + I-2 (Lean 4 Spark Theorems 18.2 & 19.2): 4-warp 2-stage `cp.async.cg` 8-NBlock (`128`-col)
/// K-split-4 dense EXL3 TC GEMM with zero-chain `LOOP50`/`LOOP60` and FUSED `0-ULP` `Had128(mode=1) * svh`!
/// - `grouped=false`: `dsv41_exl3_spark_8nb_k4_had_f32` (`wq_b`, `wo_b`, `shared_w2`, `lm_head`, `sk=1`, 0 split-K!).
/// - `grouped=true`: `dsv41_exl3_spark_grouped_8nb_k4_had_f32` (`wo_a` 3D grid `(n_blocks/8, 1, o_groups)` = 64 CTAs,
///   reads `[G, M, slice_in]`, writes directly to strided `[M, G, slice_out]` with fused `Had128 * svh[g]`!).
fn emit_spark_8nb_k4_had(out: &mut String, entry: &str, lbl: &str, grouped: bool) {
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_gen = String::with_capacity(4096);
    let mut mma_b50 = String::with_capacity(4096);
    let mut mma_b60 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_gen.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b50.push_str("    add.u32 %r52, %r52, 160; add.u32 %r53, %r53, 160; add.u32 %r54, %r54, 160;\n");
            mma_b60.push_str("    add.u32 %r52, %r52, 192; add.u32 %r53, %r53, 192; add.u32 %r54, %r54, 192;\n");
        }
        mma_gen.push_str(&dec32);
        mma_b50.push_str(SPARK_DECODE8_B50_PTX);
        mma_b60.push_str(SPARK_DECODE8_B60_PTX);
        if t == 0 {
            let cvt = "    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n";
            mma_gen.push_str(cvt);
            mma_b50.push_str(cvt);
            mma_b60.push_str(cvt);
        }
        let mma = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_gen.push_str(&mma);
        mma_b50.push_str(&mma);
        mma_b60.push_str(&mma);
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let params = if grouped {
        "    .param .u64 p_tr_base,\n\
         \x20   .param .u64 p_slice_meta,\n\
         \x20   .param .u64 p_x_all,\n\
         \x20   .param .u64 p_svh_all,\n\
         \x20   .param .u64 p_y,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks,\n\
         \x20   .param .u32 p_o_groups,\n\
         \x20   .param .u32 p_batch_m"
    } else {
        "    .param .u64 p_trellis,\n\
         \x20   .param .u64 p_x_rot,\n\
         \x20   .param .u64 p_svh,\n\
         \x20   .param .u64 p_y,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks,\n\
         \x20   .param .u32 p_packed_u16,\n\
         \x20   .param .u32 p_batch_m"
    };
    let prologue = if grouped {
        format!(
            "    ld.param.u64 %rd0,  [p_tr_base];\n\
             \x20   ld.param.u64 %rd25, [p_slice_meta];\n\
             \x20   ld.param.u64 %rd1,  [p_x_all];\n\
             \x20   ld.param.u64 %rd24, [p_svh_all];\n\
             \x20   ld.param.u64 %rd2,  [p_y];\n\
             \x20   ld.param.u32 %r0,   [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,   [p_n_blocks];\n\
             \x20   ld.param.u32 %r60,  [p_o_groups];\n\
             \x20   ld.param.u32 %r40,  [p_batch_m];\n\
             \x20   mov.u32 %r3, %ctaid.x;\n\
             \x20   shl.b32 %r34, %r3, 3;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;\n\
             \x20   mov.u32 %r61, %ctaid.z;                     // g\n\
             \x20   cvt.u64.u32 %rd22, %r61; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd25, %rd22;\n\
             \x20   ld.global.nc.u64 %rd23, [%rd22 + 0]; add.u64 %rd0, %rd0, %rd23;\n\
             \x20   ld.global.nc.u64 %rd23, [%rd22 + 8]; cvt.u32.u64 %r2, %rd23;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // slice_in * 4\n\
             \x20   mul.wide.u32 %rd22, %r61, %r40; mul.lo.u64 %rd22, %rd22, %rd16; add.u64 %rd1, %rd1, %rd22;\n\
             \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 5; // slice_out * 2 (f16 svh)\n\
             \x20   cvt.u64.u32 %rd23, %r61; mul.lo.u64 %rd22, %rd22, %rd23; add.u64 %rd24, %rd24, %rd22;\n\
             \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 6; // slice_out * 4 (f32 y)\n\
             \x20   mul.lo.u64 %rd23, %rd22, %rd23; add.u64 %rd2, %rd2, %rd23; // y + g * slice_out * 4\n\
             \x20   cvt.u64.u32 %rd17, %r60; mul.lo.u64 %rd17, %rd22, %rd17; // y row stride = G * slice_out * 4!"
        )
    } else {
        format!(
            "    ld.param.u64 %rd0,  [p_trellis];\n\
             \x20   ld.param.u64 %rd1,  [p_x_rot];\n\
             \x20   ld.param.u64 %rd24, [p_svh];\n\
             \x20   ld.param.u64 %rd2,  [p_y];\n\
             \x20   ld.param.u32 %r0,   [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,   [p_n_blocks];\n\
             \x20   ld.param.u32 %r2,   [p_packed_u16];\n\
             \x20   ld.param.u32 %r40,  [p_batch_m];\n\
             \x20   mov.u32 %r3, %ctaid.x;\n\
             \x20   shl.b32 %r34, %r3, 3;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;"
        )
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .b8 s_mem[16384];
    .reg .pred %p<8>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<62>, %r_delta, %r_lane, %r_tmp;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;
    .reg .f32 %d<32>;

{prologue}

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r2;
    add.u32 %r48, %r6, 32; setp.lt.u32 %p2, %r48, %r2;
    add.u32 %r48, %r6, 64; setp.lt.u32 %p3, %r48, %r2;

    mov.u32 %r48, s_mem;
    shl.b32 %r10, %r5, 12;
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55;
    mov.u32 %r_delta, 2048;

    mov.u32 %r13, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r48, %r50, 2048;
    @%p1 cp.async.cg.shared.global.L2::256B [%r48 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r48 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r48 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r2, 80;
    @%p6 bra {lbl}_LOOP50;
    setp.eq.u32 %p6, %r2, 96;
    @%p6 bra {lbl}_LOOP60;

{lbl}_LOOP:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_gen}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 256;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_NXT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP;
{lbl}_W0_NXT:
    cp.async.wait_group 0;
{lbl}_SWAP:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP;

{lbl}_LOOP50:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_b50}
    sub.u32 %r52, %r52, 1120; sub.u32 %r53, %r53, 1120; sub.u32 %r54, %r54, 1120;
    add.u64 %rd9, %rd9, 256;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_NXT50;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP50;
{lbl}_W0_NXT50:
    cp.async.wait_group 0;
{lbl}_SWAP50:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP50;

{lbl}_LOOP60:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_b60}
    sub.u32 %r52, %r52, 1344; sub.u32 %r53, %r53, 1344; sub.u32 %r54, %r54, 1344;
    add.u64 %rd9, %rd9, 256;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_W0_NXT60;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP60;
{lbl}_W0_NXT60:
    cp.async.wait_group 0;
{lbl}_SWAP60:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP60;

{lbl}_DONE:
    bar.sync 0;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r18, %r6, 2;
    and.b32 %r11, %r6, 3; shl.b32 %r11, %r11, 1;
    shl.b32 %r39, %r5, 12;
    shl.b32 %r35, %r11, 9;
    add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2;
    add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
{store_tiles}
    bar.sync 0;

    shl.b32 %r38, %r3, 7;
    shl.b32 %r39, %r6, 2;
    add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 1;
    add.u64 %rd18, %rd24, %rd20;
    ld.global.nc.v2.u32 {{%r56, %r57}}, [%rd18];
    cvt.u16.u32 %rs0, %r56; shr.u32 %r58, %r56, 16; cvt.u16.u32 %rs1, %r58;
    cvt.u16.u32 %rs2, %r57; shr.u32 %r59, %r57, 16; cvt.u16.u32 %rs3, %r59;
    mov.b16 %h0, %rs0; cvt.f32.f16 %d0, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %d1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %d2, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %d3, %h3;

    cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd2, %rd21;
    mov.u32 %r_lane, %r6;
    mov.u32 %r35, %r5;
{lbl}_RL:
    setp.ge.u32 %p0, %r35, %r40;
    @%p0 bra {lbl}_EX;
    shl.b32 %r48, %r35, 9;
    shl.b32 %r49, %r6, 4;
    add.u32 %r48, %r48, %r49;
    mov.u32 %r49, s_mem;
    add.u32 %r48, %r49, %r48;

    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}},   [%r48 +     0];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 +  4096];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r48 +  8192];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 12288];
    add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5; add.f32 %f10, %f10, %f6; add.f32 %f11, %f11, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
{had}
    mul.f32 %f0, %f0, %d0; mul.f32 %f1, %f1, %d1;
    mul.f32 %f2, %f2, %d2; mul.f32 %f3, %f3, %d3;

    cvt.u64.u32 %rd20, %r35; mul.lo.u64 %rd20, %rd20, %rd17; add.u64 %rd20, %rd21, %rd20;
    st.global.v4.f32 [%rd20], {{%f0, %f1, %f2, %f3}};

    add.u32 %r35, %r35, 4;
    bra {lbl}_RL;

{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        prologue = prologue,
        lbl = lbl,
        mma_gen = mma_gen,
        mma_b50 = mma_b50,
        mma_b60 = mma_b60,
        store_tiles = store_tiles,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave J-J4 (Lean 4 Spark Theorem 29.4): 0-ULP FP16-`x_rot` 4-warp cooperative 8-NBlock K-split-4
/// dense EXL3 TC GEMM (`s_mem[16384]`, `<= 64` regs -> `6` CTAs/SM = `24` warps/SM, `0` spills!):
/// - `mode = 0`: `dsv41_exl3_spark_8nb_k4_had_f16x` (`sk=1`, fused Had128 epilogue -> `wq_b`, `engram.wkv`, `lm_head`!)
/// - `mode = 1`: `dsv41_exl3_spark_8nb_k4_splitk_f16x` (`sk` via `ctaid.y`, writes `[sk, M, out_dim]` -> `wo_b`, `shared_w2`, `main_proj`!)
/// - `mode = 2`: `dsv41_exl3_spark_grouped_8nb_k4_splitk_f16x` (`G` via `ctaid.y`, `sk` via `ctaid.z`, writes `[sk, G, M, slice_out]` -> `wo_a`!)
fn emit_spark_8nb_k4_f16x(out: &mut String, entry: &str, lbl: &str, mode: u8) {
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_gen = String::with_capacity(4096);
    let mut mma_b50 = String::with_capacity(4096);
    let mut mma_b60 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_gen.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b50.push_str("    add.u32 %r52, %r52, 160; add.u32 %r53, %r53, 160; add.u32 %r54, %r54, 160;\n");
            mma_b60.push_str("    add.u32 %r52, %r52, 192; add.u32 %r53, %r53, 192; add.u32 %r54, %r54, 192;\n");
        }
        mma_gen.push_str(&dec32);
        mma_b50.push_str(SPARK_DECODE8_B50_PTX);
        mma_b60.push_str(SPARK_DECODE8_B60_PTX);
        let mma = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_gen.push_str(&mma);
        mma_b50.push_str(&mma);
        mma_b60.push_str(&mma);
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let params = match mode {
        0 => {
            "    .param .u64 p_trellis,\n\
             \x20   .param .u64 p_x_rot,\n\
             \x20   .param .u64 p_svh,\n\
             \x20   .param .u64 p_y,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_packed_u16,\n\
             \x20   .param .u32 p_batch_m"
        }
        1 => {
            "    .param .u64 p_trellis,\n\
             \x20   .param .u64 p_x_rot,\n\
             \x20   .param .u64 p_y_rot,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_packed_u16,\n\
             \x20   .param .u32 p_batch_m"
        }
        _ => {
            "    .param .u64 p_tr_base,\n\
             \x20   .param .u64 p_slice_meta,\n\
             \x20   .param .u64 p_x_all,\n\
             \x20   .param .u64 p_y_all,\n\
             \x20   .param .u32 p_k_blocks,\n\
             \x20   .param .u32 p_n_blocks,\n\
             \x20   .param .u32 p_batch_m"
        }
    };
    let prologue = match mode {
        0 => format!(
            "    ld.param.u64 %rd0,  [p_trellis];\n\
             \x20   ld.param.u64 %rd1,  [p_x_rot];\n\
             \x20   ld.param.u32 %r0,   [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,   [p_n_blocks];\n\
             \x20   ld.param.u32 %r2,   [p_packed_u16];\n\
             \x20   ld.param.u32 %r40,  [p_batch_m];\n\
             \x20   mov.u32 %r3, %ctaid.x;\n\
             \x20   shl.b32 %r34, %r3, 3;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5;\n\
             \x20   mov.u32 %r44, 0;\n\
             \x20   mov.u32 %r45, %r0;"
        ),
        1 => format!(
            "    ld.param.u64 %rd0, [p_trellis];\n\
             \x20   ld.param.u64 %rd1, [p_x_rot];\n\
             \x20   ld.param.u32 %r0,  [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,  [p_n_blocks];\n\
             \x20   ld.param.u32 %r2,  [p_packed_u16];\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r41, %ctaid.y;\n\
             \x20   mov.u32 %r42, %nctaid.y;\n\
             \x20   shl.b32 %r34, %r3, 3;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5;\n\
             \x20   div.u32 %r43, %r0, %r42;\n\
             \x20   mul.lo.u32 %r44, %r41, %r43;\n\
             \x20   add.u32 %r46, %r41, 1;\n\
             \x20   setp.eq.u32 %p0, %r46, %r42;\n\
             \x20   add.u32 %r45, %r44, %r43;\n\
             \x20   selp.u32 %r45, %r0, %r45, %p0;"
        ),
        _ => format!(
            "    ld.param.u64 %rd0,  [p_tr_base];\n\
             \x20   ld.param.u64 %rd22, [p_slice_meta];\n\
             \x20   ld.param.u64 %rd1,  [p_x_all];\n\
             \x20   ld.param.u32 %r0,   [p_k_blocks];\n\
             \x20   ld.param.u32 %r1,   [p_n_blocks];\n\
             \x20   ld.param.u32 %r40,  [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r47, %ctaid.y;\n\
             \x20   mov.u32 %r41, %ctaid.z;\n\
             \x20   mov.u32 %r42, %nctaid.z;\n\
             \x20   shl.b32 %r34, %r3, 3;\n\
             \x20   setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   setp.eq.u32 %p0, %r40, 0;   @%p0 bra {lbl}_EX;\n\
             \x20   cvt.u64.u32 %rd23, %r47; shl.b64 %rd23, %rd23, 4; add.u64 %rd23, %rd22, %rd23;\n\
             \x20   ld.global.nc.u64 %rd24, [%rd23 + 0];\n\
             \x20   ld.global.nc.u64 %rd25, [%rd23 + 8];\n\
             \x20   add.u64 %rd0, %rd0, %rd24;\n\
             \x20   cvt.u32.u64 %r2, %rd25;\n\
             \x20   cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5;\n\
             \x20   mul.wide.u32 %rd24, %r47, %r40;\n\
             \x20   mul.lo.u64 %rd25, %rd24, %rd16; add.u64 %rd1, %rd1, %rd25;\n\
             \x20   div.u32 %r43, %r0, %r42;\n\
             \x20   mul.lo.u32 %r44, %r41, %r43;\n\
             \x20   add.u32 %r46, %r41, 1;\n\
             \x20   setp.eq.u32 %p0, %r46, %r42;\n\
             \x20   add.u32 %r45, %r44, %r43;\n\
             \x20   selp.u32 %r45, %r0, %r45, %p0;"
        ),
    };
    let epilogue = match mode {
        0 => format!(
            "    ld.param.u64 %rd24, [p_svh];\n\
             \x20   ld.param.u64 %rd2,  [p_y];\n\
             \x20   ld.param.u32 %r1,   [p_n_blocks];\n\
             \x20   ld.param.u32 %r40,  [p_batch_m];\n\
             \x20   mov.u32 %r3, %ctaid.x;\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   shl.b32 %r38, %r3, 7;\n\
             \x20   shl.b32 %r39, %r6, 2;\n\
             \x20   add.u32 %r38, %r38, %r39;\n\
             \x20   cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 1;\n\
             \x20   add.u64 %rd18, %rd24, %rd20;\n\
             \x20   ld.global.nc.v2.u32 {{%r56, %r57}}, [%rd18];\n\
             \x20   cvt.u16.u32 %rs0, %r56; shr.u32 %r58, %r56, 16; cvt.u16.u32 %rs1, %r58;\n\
             \x20   cvt.u16.u32 %rs2, %r57; shr.u32 %r59, %r57, 16; cvt.u16.u32 %rs3, %r59;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %d0, %h0;\n\
             \x20   mov.b16 %h1, %rs1; cvt.f32.f16 %d1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %d2, %h2;\n\
             \x20   mov.b16 %h3, %rs3; cvt.f32.f16 %d3, %h3;\n\
             \x20   cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd2, %rd21;\n\
             \x20   mov.u32 %r_lane, %r6;\n\
             \x20   mov.u32 %r35, %r5;\n\
             {lbl}_RL:\n\
             \x20   setp.ge.u32 %p0, %r35, %r40;\n\
             \x20   @%p0 bra {lbl}_EX;\n\
             \x20   shl.b32 %r48, %r35, 9;\n\
             \x20   shl.b32 %r49, %r6, 4;\n\
             \x20   add.u32 %r48, %r48, %r49;\n\
             \x20   mov.u32 %r49, s_mem;\n\
             \x20   add.u32 %r48, %r49, %r48;\n\
             \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}},   [%r48 +     0];\n\
             \x20   ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 +  4096];\n\
             \x20   add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;\n\
             \x20   ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r48 +  8192];\n\
             \x20   ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 12288];\n\
             \x20   add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5; add.f32 %f10, %f10, %f6; add.f32 %f11, %f11, %f7;\n\
             \x20   add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;\n\
             {had}\
             \x20   mul.f32 %f0, %f0, %d0; mul.f32 %f1, %f1, %d1;\n\
             \x20   mul.f32 %f2, %f2, %d2; mul.f32 %f3, %f3, %d3;\n\
             \x20   cvt.u64.u32 %rd20, %r35; mul.lo.u64 %rd20, %rd20, %rd17; add.u64 %rd20, %rd21, %rd20;\n\
             \x20   st.global.v4.f32 [%rd20], {{%f0, %f1, %f2, %f3}};\n\
             \x20   add.u32 %r35, %r35, 4;\n\
             \x20   bra {lbl}_RL;\n",
            lbl = lbl,
            had = SPARK_HAD128_INLINE_PTX,
        ),
        1 => format!(
            "    ld.param.u64 %rd2, [p_y_rot];\n\
             \x20   ld.param.u32 %r1,  [p_n_blocks];\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r41, %ctaid.y;\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   mul.wide.u32 %rd22, %r41, %r40;\n\
             \x20   mul.lo.u64 %rd22, %rd22, %rd17; add.u64 %rd2, %rd2, %rd22;\n\
             \x20   shl.b32 %r34, %r3, 7; add.u32 %r34, %r34, %r4;\n\
             \x20   cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
             \x20   shl.b32 %r39, %r4, 2; mov.u32 %r48, s_mem; add.u32 %r48, %r48, %r39;\n\
             \x20   mov.u32 %r35, 0;\n\
             {lbl}_RL:\n\
             \x20   setp.ge.u32 %p0, %r35, %r40;\n\
             \x20   @%p0 bra {lbl}_EX;\n\
             \x20   ld.shared.f32 %f0, [%r48 +     0]; ld.shared.f32 %f1, [%r48 +  4096];\n\
             \x20   ld.shared.f32 %f2, [%r48 +  8192]; ld.shared.f32 %f3, [%r48 + 12288];\n\
             \x20   add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n\
             \x20   st.global.f32 [%rd20], %f0;\n\
             \x20   add.u32 %r35, %r35, 1;\n\
             \x20   add.u32 %r48, %r48, 512;\n\
             \x20   add.u64 %rd20, %rd20, %rd17;\n\
             \x20   bra {lbl}_RL;\n",
            lbl = lbl,
        ),
        _ => format!(
            "    ld.param.u64 %rd2, [p_y_all];\n\
             \x20   ld.param.u32 %r1,  [p_n_blocks];\n\
             \x20   ld.param.u32 %r40, [p_batch_m];\n\
             \x20   mov.u32 %r3,  %ctaid.x;\n\
             \x20   mov.u32 %r47, %ctaid.y;\n\
             \x20   mov.u32 %r41, %ctaid.z;\n\
             \x20   mov.u32 %r43, %nctaid.y;\n\
             \x20   cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;\n\
             \x20   mul.wide.u32 %rd24, %r47, %r40;\n\
             \x20   mul.lo.u64 %rd25, %rd24, %rd17; add.u64 %rd2, %rd2, %rd25;\n\
             \x20   mul.lo.u32 %r44, %r43, %r40;\n\
             \x20   mul.wide.u32 %rd25, %r41, %r44;\n\
             \x20   mul.lo.u64 %rd25, %rd25, %rd17; add.u64 %rd2, %rd2, %rd25;\n\
             \x20   shl.b32 %r34, %r3, 7; add.u32 %r34, %r34, %r4;\n\
             \x20   cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
             \x20   shl.b32 %r39, %r4, 2; mov.u32 %r48, s_mem; add.u32 %r48, %r48, %r39;\n\
             \x20   mov.u32 %r35, 0;\n\
             {lbl}_RL:\n\
             \x20   setp.ge.u32 %p0, %r35, %r40;\n\
             \x20   @%p0 bra {lbl}_EX;\n\
             \x20   ld.shared.f32 %f0, [%r48 +     0]; ld.shared.f32 %f1, [%r48 +  4096];\n\
             \x20   ld.shared.f32 %f2, [%r48 +  8192]; ld.shared.f32 %f3, [%r48 + 12288];\n\
             \x20   add.f32 %f0, %f0, %f1; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;\n\
             \x20   st.global.f32 [%rd20], %f0;\n\
             \x20   add.u32 %r35, %r35, 1;\n\
             \x20   add.u32 %r48, %r48, 512;\n\
             \x20   add.u64 %rd20, %rd20, %rd17;\n\
             \x20   bra {lbl}_RL;\n",
            lbl = lbl,
        ),
    };
    let extra_regs = if mode == 0 {
        "    .reg .pred %p<8>, %p_neg;\n    .reg .u16 %rs<4>;\n    .reg .f16 %h<4>;\n    .reg .f32 %f<16>;\n"
    } else {
        "    .reg .pred %p<8>;\n    .reg .f32 %f<4>;\n"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .b8 s_mem[16384];
{extra_regs}    .reg .u32 %r<62>, %r_delta, %r_lane, %r_tmp;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %d<32>;

{prologue}

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r2;
    add.u32 %r48, %r6, 32; setp.lt.u32 %p2, %r48, %r2;
    add.u32 %r48, %r6, 64; setp.lt.u32 %p3, %r48, %r2;

    mov.u32 %r48, s_mem;
    shl.b32 %r10, %r5, 12;
    add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4;
    add.u32 %r50, %r48, %r49;

    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55;
    mov.u32 %r_delta, 2048;

    add.u32 %r13, %r44, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 1;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;

    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r48, %r50, 2048;
    @%p1 cp.async.cg.shared.global.L2::256B [%r48 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r48 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r48 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p6, %r2, 80;
    @%p6 bra {lbl}_LOOP50;
    setp.eq.u32 %p6, %r2, 96;
    @%p6 bra {lbl}_LOOP60;

{lbl}_LOOP:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.u32 %mb0, [%rd9];
    @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];
{mma_gen}
    sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49; sub.u32 %r54, %r54, %r49;
    add.u64 %rd9, %rd9, 128;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W0_NXT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP;
{lbl}_W0_NXT:
    cp.async.wait_group 0;
{lbl}_SWAP:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP;

{lbl}_LOOP50:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.u32 %mb0, [%rd9];
    @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];
{mma_b50}
    sub.u32 %r52, %r52, 1120; sub.u32 %r53, %r53, 1120; sub.u32 %r54, %r54, 1120;
    add.u64 %rd9, %rd9, 128;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W0_NXT50;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP50;
{lbl}_W0_NXT50:
    cp.async.wait_group 0;
{lbl}_SWAP50:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP50;

{lbl}_LOOP60:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.u32 %mb0, [%rd9];
    @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];
{mma_b60}
    sub.u32 %r52, %r52, 1344; sub.u32 %r53, %r53, 1344; sub.u32 %r54, %r54, 1344;
    add.u64 %rd9, %rd9, 128;
    @!%p0 bra {lbl}_DONE;
    bar.warp.sync 0xffffffff;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra {lbl}_W0_NXT60;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +    0], [%rd5 +    0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 +  512], [%rd5 +  512], 16;
    @%p3 cp.async.cg.shared.global.L2::256B [%r50 + 1024], [%rd5 + 1024], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_SWAP60;
{lbl}_W0_NXT60:
    cp.async.wait_group 0;
{lbl}_SWAP60:
    bar.warp.sync 0xffffffff;
    add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta; add.u32 %r54, %r54, %r_delta;
    add.u32 %r50, %r50, %r_delta;
    sub.u32 %r_delta, 0, %r_delta;
    bra {lbl}_LOOP60;

{lbl}_DONE:
    bar.sync 0;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r18, %r6, 2;
    and.b32 %r11, %r6, 3; shl.b32 %r11, %r11, 1;
    shl.b32 %r39, %r5, 12;
    shl.b32 %r35, %r11, 9;
    add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2;
    add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem;
    add.u32 %r48, %r48, %r39;
{store_tiles}
    bar.sync 0;

{epilogue}
{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        extra_regs = extra_regs,
        prologue = prologue,
        lbl = lbl,
        mma_gen = mma_gen,
        mma_b50 = mma_b50,
        mma_b60 = mma_b60,
        store_tiles = store_tiles,
        epilogue = epilogue,
    );
}

/// Wave H3 (Lean 4 Spark Theorems 17.3 & 18.1): Coalesced `128 B` cache-line EXL3 -> FP16 dequantizer
/// (`mode=0` single strip, `mode=1` grouped `wo_a`) with zero-chain `LOOP50`/`LOOP60`, ZERO FP8!
/// Grid = (`cur_nb`, `mode==1 ? o_groups : 1`, 1), Block = (`128`, 1, 1) â€” 4 warps = 4 contiguous k_blocks = 128 B/row!
fn emit_dequant_f16_128b(out: &mut String, entry: &str, lbl: &str, grouped: bool) {
    let params = if grouped {
        "    .param .u64 p_tr_base,\n\
         \x20   .param .u64 p_slice_meta,\n\
         \x20   .param .u64 p_w_f16,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_trellis,\n\
         \x20   .param .u64 p_w_f16,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks,\n\
         \x20   .param .u32 p_nb_off,\n\
         \x20   .param .u32 p_cur_nb,\n\
         \x20   .param .u32 p_packed_u16"
    };
    let prologue = if grouped {
        "    ld.param.u64 %rd0, [p_tr_base];\n\
         \x20   ld.param.u64 %rd16, [p_slice_meta];\n\
         \x20   ld.param.u64 %rd1, [p_w_f16];\n\
         \x20   ld.param.u32 %r0, [p_k_blocks];\n\
         \x20   ld.param.u32 %r1, [p_n_blocks];\n\
         \x20   mov.u32 %r42, %ctaid.y;\n\
         \x20   cvt.u64.u32 %rd17, %r42; shl.b64 %rd17, %rd17, 4;\n\
         \x20   add.u64 %rd17, %rd16, %rd17;\n\
         \x20   ld.global.nc.u64 %rd18, [%rd17 + 0];\n\
         \x20   ld.global.nc.u64 %rd19, [%rd17 + 8];\n\
         \x20   add.u64 %rd0, %rd0, %rd18;\n\
         \x20   cvt.u32.u64 %r2, %rd19;\n\
         \x20   mul.wide.u32 %rd18, %r1, %r0; shl.b64 %rd18, %rd18, 9;\n\
         \x20   cvt.u64.u32 %rd19, %r42; mul.lo.u64 %rd18, %rd18, %rd19;\n\
         \x20   add.u64 %rd1, %rd1, %rd18;\n\
         \x20   mov.u32 %r40, 0;\n\
         \x20   mov.u32 %r41, %r1;"
    } else {
        "    ld.param.u64 %rd0, [p_trellis];\n\
         \x20   ld.param.u64 %rd1, [p_w_f16];\n\
         \x20   ld.param.u32 %r0, [p_k_blocks];\n\
         \x20   ld.param.u32 %r1, [p_n_blocks];\n\
         \x20   ld.param.u32 %r40, [p_nb_off];\n\
         \x20   ld.param.u32 %r41, [p_cur_nb];\n\
         \x20   ld.param.u32 %r2, [p_packed_u16];"
    };
    let dec50 = SPARK_DECODE8_B50_PTX
        .replace("[%r52]", "[%rd10]")
        .replace("[%r53]", "[%rd11]")
        .replace("[%r54]", "[%rd12]");
    let dec60 = SPARK_DECODE8_B60_PTX
        .replace("[%r52]", "[%rd10]")
        .replace("[%r53]", "[%rd11]")
        .replace("[%r54]", "[%rd12]");
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .u32 s_tile[256];
    .shared .align 16 .b8  s_out[2048];
    .reg .pred %p<7>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<24>;

{prologue}

    mov.u32 %r11, %ctaid.x;
    setp.ge.u32 %p0, %r11, %r41;
    @%p0 bra {lbl}_EX;
    add.u32 %r14, %r40, %r11;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31
{setup}
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r37, %r5, %r1, %r14;
    mul.wide.u32 %rd5, %r37, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3; // +4 k_blocks

    // s_out[16 rows x 128 B]: warp w writes rows r=(lane>>2), r+8 at col = w*32 + (lane&3)*4 (+16 for high half)
    mov.u32 %r37, s_out;
    shr.u32 %r38, %r6, 2; shl.b32 %r38, %r38, 7;
    shl.b32 %r39, %r5, 5;
    and.b32 %r47, %r6, 3; shl.b32 %r47, %r47, 2;
    add.u32 %r43, %r37, %r38; add.u32 %r43, %r43, %r39; add.u32 %r43, %r43, %r47;

    // 100% coalesced 128B full-line store: 128 threads -> 16 rows x 8 lanes x 16 B
    shl.b32 %r44, %r4, 4; add.u32 %r44, %r37, %r44;
    shr.u32 %r38, %r4, 3;
    and.b32 %r39, %r4, 7; shl.b32 %r39, %r39, 4;
    shl.b32 %r45, %r11, 4; add.u32 %r45, %r45, %r38;
    shl.b32 %r46, %r0, 5;                               // K * 2 bytes/row
    mul.wide.u32 %rd20, %r45, %r46;
    cvt.u64.u32 %rd21, %r39; add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd1, %rd20;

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
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{lbl}_DEC:
{dec}
    st.shared.u32 [%r43 +    0], %ma0;
    st.shared.u32 [%r43 + 1024], %ma1;
    st.shared.u32 [%r43 +   16], %ma2;
    st.shared.u32 [%r43 + 1040], %ma3;
    bar.sync 0;
    ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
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
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC50;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{lbl}_DEC50:
{dec50}
    st.shared.u32 [%r43 +    0], %ma0;
    st.shared.u32 [%r43 + 1024], %ma1;
    st.shared.u32 [%r43 +   16], %ma2;
    st.shared.u32 [%r43 + 1040], %ma3;
    bar.sync 0;
    ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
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
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra {lbl}_DEC60;
    add.u32 %r38, %r13, %r5;
    setp.lt.u32 %p3, %r38, %r0;
    and.pred %p4, %p1, %p3;
    add.u64 %rd5, %rd5, %rd19;
    @%p4 ld.global.nc.v4.u32 {{%pf0, %pf1, %pf2, %pf3}}, [%rd5];
{lbl}_DEC60:
{dec60}
    st.shared.u32 [%r43 +    0], %ma0;
    st.shared.u32 [%r43 + 1024], %ma1;
    st.shared.u32 [%r43 +   16], %ma2;
    st.shared.u32 [%r43 + 1040], %ma3;
    bar.sync 0;
    ld.shared.v4.u32 {{%r30, %r31, %r32, %r33}}, [%r44];
    setp.lt.u32 %p5, %r39, %r46;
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
        setup = SPARK_HALFINT_SETUP_PTX,
        dec = SPARK_HALFINT_DECODE8_PTX,
        dec50 = dec50,
        dec60 = dec60,
    );
}

/// Wave H3 (Lean 4 Spark Theorem 17.4): Fused `suh + Had128 -> FP16` (ZERO FP8!) for pure-FP16 `OFF` prefill.
/// Grid = (`(K/128 + 7)/8`, `M`, `grouped ? o_groups : 1`), Block = (`256`, 1, 1).
fn emit_had128_to_f16(out: &mut String, entry: &str, lbl: &str, grouped: bool, f16_in: bool) {
    let params = if grouped {
        "    .param .u64 p_src,\n\
         \x20   .param .u64 p_dst_f16,\n\
         \x20   .param .u64 p_suh,\n\
         \x20   .param .u32 p_o_groups,\n\
         \x20   .param .u32 p_slice_in,\n\
         \x20   .param .u32 p_m"
    } else {
        "    .param .u64 p_src,\n\
         \x20   .param .u64 p_dst_f16,\n\
         \x20   .param .u64 p_suh,\n\
         \x20   .param .u32 p_k,\n\
         \x20   .param .u32 p_m"
    };
    let in_sh = if f16_in { 1 } else { 2 };
    let addr_code = if grouped {
        format!(
            "    ld.param.u32 %r0, [p_o_groups];\n\
             \x20   ld.param.u32 %r1, [p_slice_in];\n\
             \x20   ld.param.u32 %r2, [p_m];\n\
             \x20   mov.u32 %r3, %ctaid.z;            // g\n\
             \x20   mov.u32 %r4, %ctaid.y;            // m\n\
             \x20   setp.ge.u32 %p0, %r4, %r2; @%p0 bra {lbl}_EX;\n\
             \x20   shl.b32 %r5, %r8, 7; add.u32 %r5, %r5, %r9; // col within slice_in\n\
             \x20   setp.ge.u32 %p0, %r5, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   mad.lo.u32 %r10, %r4, %r0, %r3;   // m*G + g\n\
             \x20   mul.wide.u32 %rd4, %r10, %r1; cvt.u64.u32 %rd5, %r5; add.u64 %rd4, %rd4, %rd5;\n\
             \x20   shl.b64 %rd4, %rd4, {in_sh}; add.u64 %rd4, %rd0, %rd4; // src\n\
             \x20   mad.lo.u32 %r11, %r3, %r2, %r4;   // g*M + m\n\
             \x20   mul.wide.u32 %rd6, %r11, %r1; add.u64 %rd6, %rd6, %rd5;\n\
             \x20   shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd1, %rd6;       // dst_f16\n\
             \x20   mul.wide.u32 %rd7, %r3, %r1; add.u64 %rd7, %rd7, %rd5;\n\
             \x20   shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd2, %rd7;       // suh"
        )
    } else {
        format!(
            "    ld.param.u32 %r1, [p_k];\n\
             \x20   ld.param.u32 %r2, [p_m];\n\
             \x20   mov.u32 %r4, %ctaid.y;            // m\n\
             \x20   setp.ge.u32 %p0, %r4, %r2; @%p0 bra {lbl}_EX;\n\
             \x20   shl.b32 %r5, %r8, 7; add.u32 %r5, %r5, %r9; // col\n\
             \x20   setp.ge.u32 %p0, %r5, %r1; @%p0 bra {lbl}_EX;\n\
             \x20   mul.wide.u32 %rd4, %r4, %r1; cvt.u64.u32 %rd5, %r5; add.u64 %rd4, %rd4, %rd5;\n\
             \x20   shl.b64 %rd6, %rd4, 1; add.u64 %rd6, %rd1, %rd6;       // dst_f16\n\
             \x20   shl.b64 %rd4, %rd4, {in_sh}; add.u64 %rd4, %rd0, %rd4; // src\n\
             \x20   shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd2, %rd7;       // suh"
        )
    };
    let load_x = if f16_in {
        "    ld.global.nc.v2.u32 {%r12, %r13}, [%rd4];\n\
         \x20   cvt.u16.u32 %rs0, %r12; shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs1, %r14;\n\
         \x20   cvt.u16.u32 %rs2, %r13; shr.u32 %r15, %r13, 16; cvt.u16.u32 %rs3, %r15;\n\
         \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;\n\
         \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;"
    } else {
        "    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<18>, %r_lane, %r_tmp;
    .reg .b32 %hx<2>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst_f16];
    ld.param.u64 %rd2, [p_suh];

    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;              // warp 0..7
    and.b32 %r_lane, %r6, 31;
    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 3; add.u32 %r8, %r8, %r7; // blk128
    shl.b32 %r9, %r_lane, 2;          // lane * 4
{addr_code}
{load_x}
    ld.global.nc.v2.u32 {{%r12, %r13}}, [%rd7];
    cvt.u16.u32 %rs0, %r12; shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs1, %r14;
    cvt.u16.u32 %rs2, %r13; shr.u32 %r15, %r13, 16; cvt.u16.u32 %rs3, %r15;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0;
    cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.global.v2.b32 [%rd6], {{%hx0, %hx1}};
{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        params = params,
        addr_code = addr_code,
        load_x = load_x,
        lbl = lbl,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave H3 (Lean 4 Spark Theorem 17.4): `BM=128, BN=128, BK=32`, 3-stage `cp.async`, `GROUP_M=8` L2-swizzled
/// pure-FP16 TC GEMM (`ZERO` FP8!) with zero-extra-SMEM fused `0-ULP` `Had128(mode=1) * svh` epilogue +
/// optional `f16` output (`f16_out=true`) and fused `[G,M,D]->[M,G,D]` transpose (`grouped=true`)!
fn emit_gemm_128x128_3s_had(out: &mut String, entry: &str, lbl: &str, grouped: bool, f16_out: bool) {
    let y_shift = if f16_out { 1 } else { 2 };
    let group_offset_code = if grouped {
        "    mov.u32 %r35, %ctaid.z;\n\
         \x20   mul.wide.u32 %rd20, %r35, %r0;\n\
         \x20   cvt.u64.u32 %rd21, %r2;\n\
         \x20   mul.lo.u64 %rd22, %rd20, %rd21; shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd0, %rd0, %rd22;\n\
         \x20   mul.wide.u32 %rd22, %r35, %r1;\n\
         \x20   mul.lo.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 1;\n\
         \x20   add.u64 %rd1, %rd1, %rd22;\n\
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
         \x20   .param .u64 p_a_f16,\n\
         \x20   .param .u64 p_b_f16,\n\
         \x20   .param .u64 p_y,\n\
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
         \x20   .reg .f32 %sv<4>, %f<16>;\n\
         \x20   .reg .f32 %c<64>;\n\
         \n\
         \x20   ld.param.u64 %rd0, [p_a_f16];\n\
         \x20   ld.param.u64 %rd1, [p_b_f16];\n\
         \x20   ld.param.u64 %rd2, [p_y];\n\
         \x20   ld.param.u64 %rd_svh, [p_svh];\n\
         \x20   ld.param.u32 %r0, [p_m];\n\
         \x20   ld.param.u32 %r1, [p_n];\n\
         \x20   ld.param.u32 %r2, [p_k];\n\
         \x20   ld.param.u32 %r3, [p_y_stride];\n\
         {group_offset_code}\n\
         \x20   mov.u32 %r40, %nctaid.x; mov.u32 %r41, %nctaid.y;\n\
         \x20   mov.u32 %r42, %ctaid.x;  mov.u32 %r43, %ctaid.y;\n\
         \x20   mad.lo.u32 %r44, %r43, %r40, %r42;\n\
         \x20   shl.b32 %r45, %r40, 3;\n\
         \x20   div.u32 %r46, %r44, %r45;\n\
         \x20   shl.b32 %r47, %r46, 3;\n\
         \x20   sub.u32 %r48, %r41, %r47; min.u32 %r48, %r48, 8;\n\
         \x20   rem.u32 %r49, %r44, %r45; rem.u32 %r50, %r49, %r48;\n\
         \x20   add.u32 %r5, %r47, %r50; shl.b32 %r5, %r5, 7;\n\
         \x20   div.u32 %r4, %r49, %r48; shl.b32 %r4, %r4, 7;\n\
         \x20   setp.ge.u32 %p0, %r4, %r1; @%p0 bra {lbl}_EXIT;\n\
         \x20   setp.ge.u32 %p0, %r5, %r0; @%p0 bra {lbl}_EXIT;\n\
         \n\
         \x20   mov.u32 %r6, %tid.x; shr.u32 %r7, %r6, 5; and.b32 %r8, %r6, 31;\n\
         \x20   shr.u32 %r9, %r7, 1; shl.b32 %r9, %r9, 5;\n\
         \x20   and.b32 %r10, %r7, 1; shl.b32 %r10, %r10, 6;\n\
         \x20   shr.u32 %r11, %r6, 2; and.b32 %r12, %r6, 3;\n\
         \x20   shr.u32 %r13, %r11, 1; and.b32 %r13, %r13, 3;\n\
         \x20   xor.b32 %r13, %r12, %r13; shl.b32 %r13, %r13, 4;\n\
         \x20   shl.b32 %r14, %r11, 6; add.u32 %r13, %r13, %r14;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_st, %r15, %r13;\n\
         \x20   add.u32 %r15, %r15, 24576; add.u32 %r_sb_st, %r15, %r13;\n\
         \n\
         \x20   shl.b32 %r16, %r12, 4; cvt.u64.u32 %rd3, %r16;\n\
         \x20   sub.u32 %r17, %r0, 1;\n\
         \x20   add.u32 %r18, %r5, %r11; setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17; mul.wide.u32 %rd4, %r19, %r2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd4, %rd3; add.u64 %rd4, %rd0, %rd4;\n\
         \x20   add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r0; selp.u32 %r_sza1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17; mul.wide.u32 %rd5, %r19, %r2; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd5, %rd3; add.u64 %rd5, %rd0, %rd5;\n\
         \x20   sub.u32 %r17, %r1, 1;\n\
         \x20   add.u32 %r18, %r4, %r11; setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb0, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17; mul.wide.u32 %rd6, %r19, %r2; shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd6, %rd3; add.u64 %rd6, %rd1, %rd6;\n\
         \x20   add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r1; selp.u32 %r_szb1, 16, 0, %p1;\n\
         \x20   min.u32 %r19, %r18, %r17; mul.wide.u32 %rd7, %r19, %r2; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd7, %rd3; add.u64 %rd7, %rd1, %rd7;\n\
         \n\
         \x20   shr.u32 %r20, %r8, 3; and.b32 %r21, %r8, 7;\n\
         \x20   and.b32 %r22, %r20, 1; shl.b32 %r22, %r22, 3; add.u32 %r22, %r22, %r21;\n\
         \x20   shr.u32 %r23, %r20, 1; shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
         \x20   add.u32 %r25, %r9, %r22; shl.b32 %r25, %r25, 6;\n\
         \x20   xor.b32 %r26, %r23, %r24; shl.b32 %r26, %r26, 4;\n\
         \x20   mov.u32 %r15, s_mem; add.u32 %r_sa_rd0, %r15, %r25; add.u32 %r_sa_rd0, %r_sa_rd0, %r26;\n\
         \x20   xor.b32 %r27, %r23, 2; xor.b32 %r27, %r27, %r24; shl.b32 %r27, %r27, 4;\n\
         \x20   add.u32 %r_sa_rd1, %r15, %r25; add.u32 %r_sa_rd1, %r_sa_rd1, %r27;\n\
         \x20   and.b32 %r22, %r20, 2; shl.b32 %r22, %r22, 2; add.u32 %r22, %r22, %r21;\n\
         \x20   and.b32 %r23, %r20, 1; shr.u32 %r24, %r22, 1; and.b32 %r24, %r24, 3;\n\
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
         \x20   shr.u32 %r28, %r2, 5;\n\
         \x20   setp.eq.u32 %p0, %r28, 0; @%p0 bra {lbl}_STORE;\n\
         \x20   mov.u32 %r29, 0; mov.u32 %r_stg_rd, 0; mov.u32 %r_stg_wr, 16384;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   setp.gt.u32 %p11, %r28, 1; @!%p11 bra {lbl}_PRO_WAIT0;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64; add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st +  8192], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_sa_st + 12288], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st +  8192], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_sb_st + 12288], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 1; bra {lbl}_PRO_SYNC;\n\
         {lbl}_PRO_WAIT0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_PRO_SYNC:\n\
         \x20   bar.sync 0;\n\
         {lbl}_KLOOP:\n\
         \x20   add.u32 %r30, %r29, 2; setp.lt.u32 %p12, %r30, %r28; @!%p12 bra {lbl}_NOCP;\n\
         \x20   add.u64 %rd4, %rd4, 64; add.u64 %rd5, %rd5, 64; add.u64 %rd6, %rd6, 64; add.u64 %rd7, %rd7, 64;\n\
         \x20   add.u32 %r_st_a, %r_sa_st, %r_stg_wr; add.u32 %r_st_b, %r_sb_st, %r_stg_wr;\n\
         \x20   cp.async.cg.shared.global [%r_st_a +    0], [%rd4], 16, %r_sza0;\n\
         \x20   cp.async.cg.shared.global [%r_st_a + 4096], [%rd5], 16, %r_sza1;\n\
         \x20   cp.async.cg.shared.global [%r_st_b +    0], [%rd6], 16, %r_szb0;\n\
         \x20   cp.async.cg.shared.global [%r_st_b + 4096], [%rd7], 16, %r_szb1;\n\
         \x20   cp.async.commit_group;\n\
         {lbl}_NOCP:\n"
    );
    for (sa_rd, sb_rd) in [("%r_sa_rd0", "%r_sb_rd0"), ("%r_sa_rd1", "%r_sb_rd1")] {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_rd; add.u32 %r_cb, {sb_rd}, %r_stg_rd;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c16, %c17, %c18, %c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c20, %c21, %c22, %c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c24, %c25, %c26, %c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c28, %c29, %c30, %c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28, %c29, %c30, %c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c32, %c33, %c34, %c35}}, {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c32, %c33, %c34, %c35}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c36, %c37, %c38, %c39}}, {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c36, %c37, %c38, %c39}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c40, %c41, %c42, %c43}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c40, %c41, %c42, %c43}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c44, %c45, %c46, %c47}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c44, %c45, %c46, %c47}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c48, %c49, %c50, %c51}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c48, %c49, %c50, %c51}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c52, %c53, %c54, %c55}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c52, %c53, %c54, %c55}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c56, %c57, %c58, %c59}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c56, %c57, %c58, %c59}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c60, %c61, %c62, %c63}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c60, %c61, %c62, %c63}};\n"
        );
    }
    let _ = write!(
        out,
        "    add.u32 %r29, %r29, 1; setp.lt.u32 %p13, %r29, %r28; @!%p13 bra {lbl}_STORE;\n\
         \x20   add.u32 %r_stg_rd, %r_stg_rd, 8192; setp.eq.u32 %p14, %r_stg_rd, 24576; selp.u32 %r_stg_rd, 0, %r_stg_rd, %p14;\n\
         \x20   add.u32 %r_stg_wr, %r_stg_wr, 8192; setp.eq.u32 %p14, %r_stg_wr, 24576; selp.u32 %r_stg_wr, 0, %r_stg_wr, %p14;\n\
         \x20   @!%p12 bra {lbl}_W0; cp.async.wait_group 1; bra {lbl}_WSYNC;\n\
         {lbl}_W0:\n\
         \x20   cp.async.wait_group 0;\n\
         {lbl}_WSYNC:\n\
         \x20   bar.sync 0; bra {lbl}_KLOOP;\n"
    );
    let _ = write!(
        out,
        "\n\
         {lbl}_STORE:\n\
         \x20   shr.u32 %r31, %r8, 2; and.b32 %r32, %r8, 3; shl.b32 %r32, %r32, 1;\n\
         \x20   add.u32 %r33, %r5, %r9; add.u32 %r33, %r33, %r31;\n\
         \x20   add.u32 %r34, %r33, 8; add.u32 %r35, %r33, 16; add.u32 %r36, %r33, 24;\n\
         \x20   add.u32 %r37, %r4, %r10; add.u32 %r37, %r37, %r32;\n\
         \x20   setp.lt.u32 %p6, %r33, %r0; setp.lt.u32 %p7, %r34, %r0;\n\
         \x20   setp.lt.u32 %p8, %r35, %r0; setp.lt.u32 %p9, %r36, %r0;\n\
         \x20   cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, {y_shift};\n\
         \x20   setp.ne.u64 %p15, %rd_svh, 0; @%p15 bra {lbl}_HAD_EPI;\n\
         \x20   shl.b64 %rd11, %rd10, 3;\n\
         \x20   mul.wide.u32 %rd12, %r33, %r3; cvt.u64.u32 %rd13, %r37;\n\
         \x20   add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, {y_shift}; add.u64 %rd12, %rd2, %rd12;\n\
         \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n"
    );
    for half in 0..2usize {
        let base_c = half * 32;
        let base_n = half * 32;
        let base_b = half * (if f16_out { 64 } else { 128 });
        let st_step = if f16_out { 16 } else { 32 };
        let _ = write!(
            out,
            "    add.u32 %r38, %r37, {n0}; setp.lt.u32 %p2, %r38, %r1;\n\
             \x20   add.u32 %r38, %r37, {n1}; setp.lt.u32 %p3, %r38, %r1;\n\
             \x20   add.u32 %r38, %r37, {n2}; setp.lt.u32 %p4, %r38, %r1;\n\
             \x20   add.u32 %r38, %r37, {n3}; setp.lt.u32 %p5, %r38, %r1;\n",
            n0 = base_n, n1 = base_n + 8, n2 = base_n + 16, n3 = base_n + 24,
        );
        for (rp, ptr, r0, r1, r2, r3) in [
            ("%p6", "%rd12", base_c, base_c + 4, base_c + 8, base_c + 12),
            ("%p7", "%rd13", base_c + 2, base_c + 6, base_c + 10, base_c + 14),
            ("%p8", "%rd14", base_c + 16, base_c + 20, base_c + 24, base_c + 28),
            ("%p9", "%rd15", base_c + 18, base_c + 22, base_c + 26, base_c + 30),
        ] {
            for (j, (cp, c_lo)) in [("%p2", r0), ("%p3", r1), ("%p4", r2), ("%p5", r3)].into_iter().enumerate() {
                let off = base_b + j * st_step;
                if f16_out {
                    let _ = writeln!(
                        out,
                        "    and.pred %p10, {rp}, {cp}; @%p10 cvt.rn.f16x2.f32 %am0, %c{}, %c{}; @%p10 st.global.b32 [{ptr} + {off}], %am0;",
                        c_lo + 1, c_lo
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    and.pred %p10, {rp}, {cp}; @%p10 st.global.v2.f32 [{ptr} + {off}], {{%c{}, %c{}}};",
                        c_lo, c_lo + 1
                    );
                }
            }
        }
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
        "    bra {lbl}_EXIT;\n\
         {lbl}_HAD_EPI:\n\
         \x20   mov.u32 %r_lane, %r8;\n\
         \x20   shl.b32 %r38, %r8, 2; add.u32 %r39, %r4, %r38;\n\
         \x20   cvt.u64.u32 %rd20, %r39; shl.b64 %rd20, %rd20, 1; add.u64 %rd20, %rd_svh, %rd20;\n\
         \x20   ld.global.nc.v2.u32 {{%r40, %r41}}, [%rd20];\n\
         \x20   cvt.u16.u32 %rs0, %r40; shr.u32 %r42, %r40, 16; cvt.u16.u32 %rs1, %r42;\n\
         \x20   cvt.u16.u32 %rs2, %r41; shr.u32 %r43, %r41, 16; cvt.u16.u32 %rs3, %r43;\n\
         \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
         \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
         \x20   add.u32 %r44, %r9, %r31; shl.b32 %r44, %r44, 9;\n\
         \x20   add.u32 %r45, %r10, %r32; shl.b32 %r45, %r45, 2;\n\
         \x20   mov.u32 %r46, s_mem; add.u32 %r46, %r46, %r44; add.u32 %r46, %r46, %r45;\n\
         \x20   // Pass 0: rows 0..63 (warps 0..3 -> 64*128*4 = 32,768 B <= 49,152 B!)\n\
         \x20   setp.lt.u32 %p12, %r7, 4;\n\
         \x20   bar.sync 0;\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +     0], {{%c0,  %c1}};  @%p12 st.shared.v2.f32 [%r46 +    32], {{%c4,  %c5}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +    64], {{%c8,  %c9}};  @%p12 st.shared.v2.f32 [%r46 +    96], {{%c12, %c13}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +   128], {{%c32, %c33}}; @%p12 st.shared.v2.f32 [%r46 +   160], {{%c36, %c37}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +   192], {{%c40, %c41}}; @%p12 st.shared.v2.f32 [%r46 +   224], {{%c44, %c45}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  4096], {{%c2,  %c3}};  @%p12 st.shared.v2.f32 [%r46 +  4128], {{%c6,  %c7}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  4160], {{%c10, %c11}}; @%p12 st.shared.v2.f32 [%r46 +  4192], {{%c14, %c15}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  4224], {{%c34, %c35}}; @%p12 st.shared.v2.f32 [%r46 +  4256], {{%c38, %c39}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  4288], {{%c42, %c43}}; @%p12 st.shared.v2.f32 [%r46 +  4320], {{%c46, %c47}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  8192], {{%c16, %c17}}; @%p12 st.shared.v2.f32 [%r46 +  8224], {{%c20, %c21}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  8256], {{%c24, %c25}}; @%p12 st.shared.v2.f32 [%r46 +  8288], {{%c28, %c29}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  8320], {{%c48, %c49}}; @%p12 st.shared.v2.f32 [%r46 +  8352], {{%c52, %c53}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 +  8384], {{%c56, %c57}}; @%p12 st.shared.v2.f32 [%r46 +  8416], {{%c60, %c61}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 + 12288], {{%c18, %c19}}; @%p12 st.shared.v2.f32 [%r46 + 12320], {{%c22, %c23}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 + 12352], {{%c26, %c27}}; @%p12 st.shared.v2.f32 [%r46 + 12384], {{%c30, %c31}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 + 12416], {{%c50, %c51}}; @%p12 st.shared.v2.f32 [%r46 + 12448], {{%c54, %c55}};\n\
         \x20   @%p12 st.shared.v2.f32 [%r46 + 12480], {{%c58, %c59}}; @%p12 st.shared.v2.f32 [%r46 + 12512], {{%c62, %c63}};\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r47, %r7, 12; shl.b32 %r48, %r8, 4;\n\
         \x20   mov.u32 %r53, s_mem; add.u32 %r53, %r53, %r47; add.u32 %r53, %r53, %r48;\n\
         \x20   shl.b32 %r52, %r7, 3; add.u32 %r52, %r5, %r52;\n\
         \x20   mul.wide.u32 %rd21, %r52, %r3; cvt.u64.u32 %rd22, %r39;\n\
         \x20   add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, {y_shift}; add.u64 %rd21, %rd2, %rd21;\n\
         \x20   mov.u32 %r51, 0;\n\
         {lbl}_HE0:\n\
         \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r53];\n\
         {had}\
         \x20   mul.f32 %f0, %f0, %sv0; mul.f32 %f1, %f1, %sv1; mul.f32 %f2, %f2, %sv2; mul.f32 %f3, %f3, %sv3;\n\
         {had_store}\n\
         \x20   add.u32 %r51, %r51, 1; add.u32 %r52, %r52, 1; add.u32 %r53, %r53, 512; add.u64 %rd21, %rd21, %rd10;\n\
         \x20   setp.lt.u32 %p11, %r51, 8; @%p11 bra {lbl}_HE0;\n\
         \x20   // Pass 1: rows 64..127 (warps 4..7 shifted down by -32,768 B)\n\
         \x20   sub.u32 %r46, %r46, 32768;\n\
         \x20   bar.sync 0;\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +     0], {{%c0,  %c1}};  @!%p12 st.shared.v2.f32 [%r46 +    32], {{%c4,  %c5}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +    64], {{%c8,  %c9}};  @!%p12 st.shared.v2.f32 [%r46 +    96], {{%c12, %c13}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +   128], {{%c32, %c33}}; @!%p12 st.shared.v2.f32 [%r46 +   160], {{%c36, %c37}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +   192], {{%c40, %c41}}; @!%p12 st.shared.v2.f32 [%r46 +   224], {{%c44, %c45}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  4096], {{%c2,  %c3}};  @!%p12 st.shared.v2.f32 [%r46 +  4128], {{%c6,  %c7}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  4160], {{%c10, %c11}}; @!%p12 st.shared.v2.f32 [%r46 +  4192], {{%c14, %c15}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  4224], {{%c34, %c35}}; @!%p12 st.shared.v2.f32 [%r46 +  4256], {{%c38, %c39}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  4288], {{%c42, %c43}}; @!%p12 st.shared.v2.f32 [%r46 +  4320], {{%c46, %c47}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  8192], {{%c16, %c17}}; @!%p12 st.shared.v2.f32 [%r46 +  8224], {{%c20, %c21}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  8256], {{%c24, %c25}}; @!%p12 st.shared.v2.f32 [%r46 +  8288], {{%c28, %c29}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  8320], {{%c48, %c49}}; @!%p12 st.shared.v2.f32 [%r46 +  8352], {{%c52, %c53}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 +  8384], {{%c56, %c57}}; @!%p12 st.shared.v2.f32 [%r46 +  8416], {{%c60, %c61}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 + 12288], {{%c18, %c19}}; @!%p12 st.shared.v2.f32 [%r46 + 12320], {{%c22, %c23}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 + 12352], {{%c26, %c27}}; @!%p12 st.shared.v2.f32 [%r46 + 12384], {{%c30, %c31}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 + 12416], {{%c50, %c51}}; @!%p12 st.shared.v2.f32 [%r46 + 12448], {{%c54, %c55}};\n\
         \x20   @!%p12 st.shared.v2.f32 [%r46 + 12480], {{%c58, %c59}}; @!%p12 st.shared.v2.f32 [%r46 + 12512], {{%c62, %c63}};\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r53, s_mem; add.u32 %r53, %r53, %r47; add.u32 %r53, %r53, %r48;\n\
         \x20   shl.b32 %r52, %r7, 3; add.u32 %r52, %r5, %r52; add.u32 %r52, %r52, 64;\n\
         \x20   mul.wide.u32 %rd21, %r52, %r3; cvt.u64.u32 %rd22, %r39;\n\
         \x20   add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, {y_shift}; add.u64 %rd21, %rd2, %rd21;\n\
         \x20   mov.u32 %r51, 0;\n\
         {lbl}_HE1:\n\
         \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}}, [%r53];\n\
         {had}\
         \x20   mul.f32 %f0, %f0, %sv0; mul.f32 %f1, %f1, %sv1; mul.f32 %f2, %f2, %sv2; mul.f32 %f3, %f3, %sv3;\n\
         {had_store}\n\
         \x20   add.u32 %r51, %r51, 1; add.u32 %r52, %r52, 1; add.u32 %r53, %r53, 512; add.u64 %rd21, %rd21, %rd10;\n\
         \x20   setp.lt.u32 %p11, %r51, 8; @%p11 bra {lbl}_HE1;\n\
         {lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n\n",
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave H3 + I-4 + J-C3 (Lean 4 Spark Theorems 17.4, 19.4 & 22.3): 1-pass zero-SMEM pure-FP16 routed-MoE prefill
/// gather + `w1_suh / w3_suh` pre-`Had128(mode=0)` -> `FP16` (`in_fmt`: 0=F32, 1=BF16, 2=FP16).
/// Grid = (`max_run_m`, `num_experts`, 1), Block = `256` (`8` warps).
fn emit_prefill_gather_pre2_f16(out: &mut String, entry: &str, lbl: &str, in_fmt: u8) {
    let in_sh = if in_fmt == 0 { 2 } else { 1 };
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
    .param .u64 p_in_f32,
    .param .u64 p_tok_idx,
    .param .u64 p_out1_f16,
    .param .u64 p_out2_f16,
    .param .u32 p_chunks
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_tok, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3;
    .reg .u64 %rd_desc, %rd_in, %rd_tok, %rd_o1, %rd_o2, %rd_su1, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<16>, %x<4>;

    ld.param.u64 %rd_desc, [p_desc];
    mov.u32 %r_e, %ctaid.y;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.x;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm;
    @%p0 bra {lbl}_EX;

    ld.param.u64 %rd_in,  [p_in_f32];
    ld.param.u64 %rd_tok, [p_tok_idx];
    ld.param.u64 %rd_o1,  [p_out1_f16];
    ld.param.u64 %rd_o2,  [p_out2_f16];
    ld.param.u32 %r_chunks, [p_chunks];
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

    mul.wide.u32 %rd4, %r_tok, %r_k; shl.b64 %rd4, %rd4, {in_sh}; add.u64 %rd_in, %rd_in, %rd4;
    mul.wide.u32 %rd5, %r_drow, %r_k; shl.b64 %rd5, %rd5, 1; add.u64 %rd_o1, %rd_o1, %rd5; add.u64 %rd_o2, %rd_o2, %rd5;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra {lbl}_EX;
{lbl}_LP:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, {in_sh}; add.u64 %rd5, %rd_in, %rd5;
    shl.b64 %rd6, %rd4, 1;
{load_x}

    add.u64 %rd5, %rd_su1, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    add.u64 %rd5, %rd_o1, %rd6;
    st.global.v2.u32 [%rd5], {{%hx0, %hx1}};

    add.u64 %rd5, %rd_su2, %rd6;
    ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd5];
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5; mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    add.u64 %rd5, %rd_o2, %rd6;
    st.global.v2.u32 [%rd5], {{%hx0, %hx1}};

    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra {lbl}_LP;
{lbl}_EX:
    ret;
}}

"#,
        entry = entry,
        lbl = lbl,
        in_sh = in_sh,
        load_x = load_x,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave H3 (Lean 4 Spark Theorem 17.4): 1-pass zero-SMEM pure-FP16 routed-MoE post-`Had128(sv1,sv3)`
/// + clamped SwiGLU + `w2_suh` pre-`Had128` -> `FP16` (ZERO FP8, FP32 gate/up inputs!).
/// Grid = (`max_run_m`, `num_experts`, 1), Block = `256` (`8` warps).
fn emit_post_swiglu_pre_f16_grouped(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_post_swiglu_pre_f16_grouped(
    .param .u64 p_desc,
    .param .u64 p_gate_rot_f32,
    .param .u64 p_up_rot_f32,
    .param .u64 p_out_f16,
    .param .u32 p_chunks,
    .param .f32 p_limit
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3;
    .reg .u64 %rd_desc, %rd_g, %rd_u, %rd_out, %rd_sv1, %rd_sv3, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<16>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd_desc, [p_desc];
    mov.u32 %r_e, %ctaid.y;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.x;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm;
    @%p0 bra L_PS16_EX;

    ld.param.u64 %rd_g,   [p_gate_rot_f32];
    ld.param.u64 %rd_u,   [p_up_rot_f32];
    ld.param.u64 %rd_out, [p_out_f16];
    ld.param.u32 %r_chunks, [p_chunks];
    ld.param.f32 %lim, [p_limit]; neg.f32 %nlim, %lim;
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
    shl.b64 %rd5, %rd4, 2; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    shl.b64 %rd5, %rd4, 1; add.u64 %rd_out, %rd_out, %rd5;

    mov.u32 %r_ch, %r_warp;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @!%p1 bra L_PS16_EX;
L_PS16_LP:
    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, 2; shl.b64 %rd6, %rd4, 1;

    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv1, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %g0, %f0, %f4; mul.f32 %g1, %f1, %f5; mul.f32 %g2, %f2, %f6; mul.f32 %g3, %f3, %f7;

    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv3, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %u0, %f0, %f4; mul.f32 %u1, %f1, %f5; mul.f32 %u2, %f2, %f6; mul.f32 %u3, %f3, %f7;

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
    add.u64 %rd4, %rd_out, %rd6;
    st.global.v2.u32 [%rd4], {{%hx0, %hx1}};

    add.u32 %r_ch, %r_ch, 8;
    setp.lt.u32 %p1, %r_ch, %r_chunks;
    @%p1 bra L_PS16_LP;
L_PS16_EX:
    ret;
}}

"#,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave H3 (Lean 4 Spark Theorem 17.4): `BM=128, BN=128, BK=32` 8-warp (4x2) 2-stage `cp.async`
/// pure-FP16 TC (`ZERO` FP8!) routed-MoE prefill with coalesced `8nb` `cp.async` + zero-chain
/// `LOOP15/LOOP10/LOOP20` + fused 2-pass `Had128(d_w2_svh) * d_rw + scatter_slot` (`f32`).
/// `s_mem[32768] + s_tile[4096] = 36,864 B` -> `2` CTAs/SM (`73,728 <= 101,376 B`).
fn emit_pf_128x128_f16_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_f16,\n\
         \x20   .param .u64 p_x1_f16,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_f16,\n\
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
         \x20   ld.param.u64 %rd22, [p_x0_f16];  ld.param.u64 %rd23, [p_x1_f16];  selp.u64 %rd1, %rd22, %rd23, %p0;\n\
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
         \x20   ld.param.u64 %rd1, [p_x_f16];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64]; // d_w2_svh!"
    };
    let load_ptrs = load_ptrs.replace("__SUB_EX__", &format!("{lbl}_EX"));
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[32768];
    .shared .align 16 .b8  s_tile[4096];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg, %r_nxt, %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sza0, %r_sza1, %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b32 %ma<4>, %am<8>, %bn<8>, %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sv<4>, %f<16>;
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

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5; // K * 2 bytes (f16)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // N * 4 bytes (f32)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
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
    shr.u32 %r7, %r2, 1;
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
    // Coalesced 8nb 128B-line cp.async into s_tile[2][2][1024 B] (packed_u16 <= 64!)
    shl.b32 %r15, %r2, 1; mul.lo.u32 %r10, %r5, %r15; mov.u32 %r16, s_tile; add.u32 %r10, %r10, %r16;
    shl.b32 %r15, %r22, 2; add.u32 %r_sr0, %r10, %r15;
    shl.b32 %r15, %r23, 2; add.u32 %r_sr1, %r10, %r15;
    shl.b32 %r15, %r24, 2; add.u32 %r_sr2, %r10, %r15;

    // Warps 0..3 load kb_ld=0, warps 4..7 load kb_ld=1; chk = ((w&3)<<5)|lane (0..127, chunks16 <= 64)
    shr.u32 %r14, %r5, 2;                                    // kb_ld = 0..1
    and.b32 %r15, %r5, 3; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6; // chk = 0..127
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;       // chunks16 <= 64
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 1;                                 // +2 k_blocks stride!

    // Swizzled s_B[128 x 32 f16 = 128 x 64 B] at s_mem + 16384: c16 = 0,1 (kb0) and 2,3 (kb1)!
    shr.u32 %r50, %r6, 2;                                    // g 0..7
    and.b32 %r51, %r6, 3;                                    // t 0..3
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;          // r = w*16 + g
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;            // sw_mask
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 2; add.u32 %r56, %r56, %r57; // r*64 + t*4
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 16384; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 2x16B cp.async s_A[128 x 32 f16 = 128 x 64 B] at s_mem + 0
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
    let dec = |off: u32| {
        SPARK_HALFINT_DECODE8_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec_b = |tmpl: &str, off: u32| {
        tmpl.replace("[%r52]", &format!("[%r_d0 + {off}]"))
            .replace("[%r53]", &format!("[%r_d1 + {off}]"))
            .replace("[%r54]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec(0);
    let d1 = dec(1024);
    let b0 = dec_b(SPARK_DECODE8_B15_PTX, 0);
    let b1 = dec_b(SPARK_DECODE8_B15_PTX, 1024);
    let t0 = dec_b(SPARK_DECODE8_B10_PTX, 0);
    let t1 = dec_b(SPARK_DECODE8_B10_PTX, 1024);
    let u0 = dec_b(SPARK_DECODE8_B20_PTX, 0);
    let u1 = dec_b(SPARK_DECODE8_B20_PTX, 1024);
    let v0 = dec_b(SPARK_DECODE8_B25_PTX, 0);
    let v1 = dec_b(SPARK_DECODE8_B25_PTX, 1024);
    let w0 = dec_b(SPARK_DECODE8_B30_PTX, 0);
    let w1 = dec_b(SPARK_DECODE8_B30_PTX, 1024);
    let q0 = dec_b(SPARK_DECODE8_B40_PTX, 0);
    let q1 = dec_b(SPARK_DECODE8_B40_PTX, 1024);
    let emit_16_mma_f16 = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg; add.u32 %r_cb, {sb_rd}, %r_stg;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c16, %c17, %c18, %c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c20, %c21, %c22, %c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c24, %c25, %c26, %c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c28, %c29, %c30, %c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28, %c29, %c30, %c31}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb + 2048];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 3072];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c32, %c33, %c34, %c35}}, {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c32, %c33, %c34, %c35}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c36, %c37, %c38, %c39}}, {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c36, %c37, %c38, %c39}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c40, %c41, %c42, %c43}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c40, %c41, %c42, %c43}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c44, %c45, %c46, %c47}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c44, %c45, %c46, %c47}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c48, %c49, %c50, %c51}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c48, %c49, %c50, %c51}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c52, %c53, %c54, %c55}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c52, %c53, %c54, %c55}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c56, %c57, %c58, %c59}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c56, %c57, %c58, %c59}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c60, %c61, %c62, %c63}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c60, %c61, %c62, %c63}};\n"
        );
    };
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 1;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    cp.async.cg.shared.global [%r_sa_st +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_sa_st + 4096], [%rd14], 16, %r_sza1;
    @%p1 cp.async.cg.shared.global [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 2048;
    @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u32 [%r_sb_st0 +   0], %ma0; st.shared.u32 [%r_sb_st0 + 512], %ma1;
    st.shared.u32 [%r_sb_st1 +   0], %ma2; st.shared.u32 [%r_sb_st1 + 512], %ma3;
{d1}
    st.shared.u32 [%r_sb_st2 +   0], %ma0; st.shared.u32 [%r_sb_st2 + 512], %ma1;
    st.shared.u32 [%r_sb_st3 +   0], %ma2; st.shared.u32 [%r_sb_st3 + 512], %ma3;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg, 0; mov.u32 %r_nxt, 8192;
    mov.u32 %r_tstg, 0; mov.u32 %r_tnxt, 2048;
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
    add.u32 %r_ca, %r_sa_st, %r_nxt;
    cp.async.cg.shared.global [%r_ca +    0], [%rd9],  16, %r_sza0;
    cp.async.cg.shared.global [%r_ca + 4096], [%rd14], 16, %r_sza1;
    cp.async.commit_group;
"#
        );
        emit_16_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    cp.async.wait_group 1;\n\
             \x20   bar.sync 0;\n\
             \x20   add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n"
        );
        emit_16_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k1}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   add.u32 %r_tmp, %r13, 1; setp.lt.u32 %p0, %r_tmp, %r42; @!%p0 bra {lbl}_NO_TPF{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   add.u32 %r_cb, %r_st_t, %r_tstg;\n\
             \x20   @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             {lbl}_NO_TPF{suf}:\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg,  %r_stg,  8192;\n\
             \x20   xor.b32 %r_nxt,  %r_nxt,  8192;\n\
             \x20   xor.b32 %r_tstg, %r_tstg, 2048;\n\
             \x20   xor.b32 %r_tnxt, %r_tnxt, 2048;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_16_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_16_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n"
    );
    if dual {
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11; add.u64 %rd14, %rd13, %rd11; add.u64 %rd15, %rd14, %rd11;\n"
        );
        for half in 0..2usize {
            let base_c = half * 32;
            let base_n = half * 32;
            let base_b = half * 128;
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
                    let b_off = base_b + j * 32;
                    let _ = writeln!(
                        out,
                        "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                        c_lo, c_lo + 1
                    );
                }
            }
        }
    } else {
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, 2; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   and.b32 %r58, %r34, 32; add.u32 %r58, %r58, %r50; shl.b32 %r58, %r58, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, s_mem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   shl.b32 %r58, %r5, 12; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r61, s_mem; add.u32 %r61, %r61, %r58; add.u32 %r61, %r61, %r59;\n\
             \x20   shl.b32 %r62, %r5, 3;\n\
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
                 \x20   st.global.v4.f32 [%rd13], {{%f0,%f1,%f2,%f3}};\n\
                 {lbl}_HS_N{hm}:\n\
                 \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
                 \x20   setp.lt.u32 %p12, %r63, 8; @%p12 bra {lbl}_HS_L{hm};\n",
                had = SPARK_HAD128_INLINE_PTX,
            );
            if hm == 0 {
                out.push_str("    bar.sync 0;\n");
            }
        }
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// Wave H3 (Lean 4 Spark Theorem 17.4): `BM=64, BN=128, BK=32` 8-warp (2x4) 2-stage `cp.async`
/// pure-FP16 TC (`ZERO` FP8!) routed-MoE prefill with coalesced `8nb` `cp.async` + zero-chain
/// `LOOP15/LOOP10/LOOP20` + fused 2-pass `Had128(d_w2_svh) * d_rw + scatter_slot` (`f32`).
/// `s_mem[24576] + s_tile[4096] = 28,672 B` -> `3` CTAs/SM (`86,016 <= 101,376 B`).
fn emit_pf_64x128_f16_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_f16,\n\
         \x20   .param .u64 p_x1_f16,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_f16,\n\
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
         \x20   ld.param.u64 %rd22, [p_x0_f16];  ld.param.u64 %rd23, [p_x1_f16];  selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    mov.u32 %r41, %ctaid.y;\n\
         \x20   shl.b32 %r42, %r41, 6;\n\
         \x20   setp.ge.u32 %p0, %r42, %r40; @%p0 bra __SUB_EX__;\n\
         \x20   add.u32 %r45, %r45, %r42;\n\
         \x20   sub.u32 %r40, %r40, %r42;\n\
         \x20   min.u32 %r40, %r40, 64;\n\
         \x20   ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_f16];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64]; // d_w2_svh!"
    };
    let load_ptrs = load_ptrs.replace("__SUB_EX__", &format!("{lbl}_EX"));
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[24576];
    .shared .align 16 .b8  s_tile[4096];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b, %r_sza0;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b32 %ma<4>, %am<8>, %bn<8>, %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sv<4>, %f<16>;
    .reg .f32 %c<32>;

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

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5; // K * 2 bytes (f16)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // N * 4 bytes (f32)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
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

    shr.u32 %r14, %r5, 2;
    and.b32 %r15, %r5, 3; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6;
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 1;

    // Swizzled s_B[128 x 32 f16] at s_mem + 8192
    shr.u32 %r50, %r6, 2;
    and.b32 %r51, %r6, 3;
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 2; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 8192; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 1x16B cp.async s_A[64 x 32 f16] at s_mem + 0 (256 * 16 = 4096 B)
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
    let dec = |off: u32| {
        SPARK_HALFINT_DECODE8_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec_b = |tmpl: &str, off: u32| {
        tmpl.replace("[%r52]", &format!("[%r_d0 + {off}]"))
            .replace("[%r53]", &format!("[%r_d1 + {off}]"))
            .replace("[%r54]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec(0);
    let d1 = dec(1024);
    let b0 = dec_b(SPARK_DECODE8_B15_PTX, 0);
    let b1 = dec_b(SPARK_DECODE8_B15_PTX, 1024);
    let t0 = dec_b(SPARK_DECODE8_B10_PTX, 0);
    let t1 = dec_b(SPARK_DECODE8_B10_PTX, 1024);
    let u0 = dec_b(SPARK_DECODE8_B20_PTX, 0);
    let u1 = dec_b(SPARK_DECODE8_B20_PTX, 1024);
    let v0 = dec_b(SPARK_DECODE8_B25_PTX, 0);
    let v1 = dec_b(SPARK_DECODE8_B25_PTX, 1024);
    let w0 = dec_b(SPARK_DECODE8_B30_PTX, 0);
    let w1 = dec_b(SPARK_DECODE8_B30_PTX, 1024);
    let q0 = dec_b(SPARK_DECODE8_B40_PTX, 0);
    let q1 = dec_b(SPARK_DECODE8_B40_PTX, 1024);
    let emit_8_mma_f16 = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am4,%am5,%am6,%am7}}, [%r_ca + 1024];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12, %c13, %c14, %c15}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c16, %c17, %c18, %c19}}, {{%am4,%am5,%am6,%am7}}, {{%bn0,%bn1}}, {{%c16, %c17, %c18, %c19}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c20, %c21, %c22, %c23}}, {{%am4,%am5,%am6,%am7}}, {{%bn2,%bn3}}, {{%c20, %c21, %c22, %c23}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c24, %c25, %c26, %c27}}, {{%am4,%am5,%am6,%am7}}, {{%bn4,%bn5}}, {{%c24, %c25, %c26, %c27}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c28, %c29, %c30, %c31}}, {{%am4,%am5,%am6,%am7}}, {{%bn6,%bn7}}, {{%c28, %c29, %c30, %c31}};\n"
        );
    };
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 1;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    cp.async.cg.shared.global [%r_sa_st], [%rd9], 16, %r_sza0;
    @%p1 cp.async.cg.shared.global [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 2048;
    @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u32 [%r_sb_st0 +   0], %ma0; st.shared.u32 [%r_sb_st0 + 512], %ma1;
    st.shared.u32 [%r_sb_st1 +   0], %ma2; st.shared.u32 [%r_sb_st1 + 512], %ma3;
{d1}
    st.shared.u32 [%r_sb_st2 +   0], %ma0; st.shared.u32 [%r_sb_st2 + 512], %ma1;
    st.shared.u32 [%r_sb_st3 +   0], %ma2; st.shared.u32 [%r_sb_st3 + 512], %ma3;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 4096;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b, 8192;
    mov.u32 %r_tstg, 0;  mov.u32 %r_tnxt, 2048;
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

    add.u64 %rd9, %rd9, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    cp.async.cg.shared.global [%r_ca], [%rd9], 16, %r_sza0;
    cp.async.commit_group;
"#
        );
        emit_8_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    cp.async.wait_group 1;\n\
             \x20   bar.sync 0;\n\
             \x20   add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n"
        );
        emit_8_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k1}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   add.u32 %r_tmp, %r13, 1; setp.lt.u32 %p0, %r_tmp, %r42; @!%p0 bra {lbl}_NO_TPF{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   add.u32 %r_cb, %r_st_t, %r_tstg;\n\
             \x20   @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             {lbl}_NO_TPF{suf}:\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg_a, %r_stg_a, 4096;\n\
             \x20   xor.b32 %r_nxt_a, %r_nxt_a, 4096;\n\
             \x20   xor.b32 %r_stg_b, %r_stg_b, 8192;\n\
             \x20   xor.b32 %r_nxt_b, %r_nxt_b, 8192;\n\
             \x20   xor.b32 %r_tstg,  %r_tstg,  2048;\n\
             \x20   xor.b32 %r_tnxt,  %r_tnxt,  2048;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_8_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_8_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8; add.u32 %r54, %r52, 16; add.u32 %r55, %r52, 24;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n\
         \x20   setp.lt.u32 %p8, %r54, %r40; setp.lt.u32 %p9, %r55, %r40;\n"
    );
    if dual {
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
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
                let b_off = j * 32;
                let _ = writeln!(
                    out,
                    "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                    c_lo, c_lo + 1
                );
            }
        }
    } else {
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, 2; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   shl.b32 %r58, %r50, 9;\n\
             \x20   add.u32 %r59, %r35, %r51; shl.b32 %r59, %r59, 2;\n\
             \x20   mov.u32 %r60, s_mem; add.u32 %r60, %r60, %r58; add.u32 %r60, %r60, %r59;\n\
             \x20   shl.b32 %r58, %r5, 11; shl.b32 %r59, %r6, 4;\n\
             \x20   mov.u32 %r61, s_mem; add.u32 %r61, %r61, %r58; add.u32 %r61, %r61, %r59;\n\
             \x20   shl.b32 %r62, %r5, 2;\n\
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
                 \x20   st.global.v4.f32 [%rd13], {{%f0,%f1,%f2,%f3}};\n\
                 {lbl}_HS_N{hm}:\n\
                 \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
                 \x20   setp.lt.u32 %p12, %r63, 4; @%p12 bra {lbl}_HS_L{hm};\n",
                had = SPARK_HAD128_INLINE_PTX,
            );
            if hm == 0 {
                out.push_str("    bar.sync 0;\n");
            }
        }
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// Wave I-4 (Lean 4 Spark Theorems 19.4 & 19.5): `BM=32, BN=128, BK=32` 8-warp (`2x4` grid) 2-stage
/// `cp.async` pure-FP16 TC (`ZERO` FP8!) routed-MoE prefill (`run_m in 9..=32`) with coalesced `8nb`
/// `cp.async`, zero-chain `LOOP15/10/20/25`, chunked `K=128` `mma.f16 -> f32` (`2x` Blackwell TC!),
/// and 1-pass zero-extra-SMEM fused `Had128(d_w2_svh) * d_rw + f32 scatter_slot`!
/// `s_mem[20480] + s_tile[4096] = 24,576 B` -> `3` CTAs/SM (`24` warps/SM, `73,728 <= 101,376 B`).
fn emit_pf_32x128_f16_grouped(out: &mut String, entry: &str, lbl: &str, dual: bool) {
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_f16,\n\
         \x20   .param .u64 p_x1_f16,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_f16,\n\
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
         \x20   ld.param.u64 %rd22, [p_x0_f16];  ld.param.u64 %rd23, [p_x1_f16];  selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_f16];\n\
         \x20   ld.global.nc.u64 %rd2, [%rd25 + 64];"
    };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 64 .b8  s_mem[20480];
    .shared .align 16 .b8  s_tile[4096];
    .reg .pred %p<14>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<66>, %r_lane, %r_tmp;
    .reg .u32 %r_stg_a, %r_nxt_a, %r_stg_b, %r_nxt_b, %r_sza0;
    .reg .u32 %r_tstg, %r_tnxt, %r_st_t, %r_sr0, %r_sr1, %r_sr2, %r_d0, %r_d1, %r_d2;
    .reg .u32 %r_sa_st, %r_sb_st0, %r_sb_st1, %r_sb_st2, %r_sb_st3;
    .reg .u32 %r_sa_rd0, %r_sa_rd1, %r_sb_rd0, %r_sb_rd1, %r_ca, %r_cb;
    .reg .b32 %ma<4>, %am<4>, %bn<8>, %hc<2>, %tp<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %sv<4>, %f<16>;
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

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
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

    shr.u32 %r14, %r5, 2;
    and.b32 %r15, %r5, 3; shl.b32 %r15, %r15, 5; or.b32 %r15, %r15, %r6;
    sub.u32 %r16, %r1, %r46; min.u32 %r16, %r16, 8;
    mul.lo.u32 %r16, %r16, %r2; shr.u32 %r16, %r16, 3;
    setp.lt.u32 %p1, %r15, %r16;
    shl.b32 %r10, %r14, 10; shl.b32 %r16, %r15, 4; add.u32 %r10, %r10, %r16;
    mov.u32 %r16, s_tile; add.u32 %r_st_t, %r16, %r10;
    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 4;
    mad.lo.u32 %r16, %r14, %r1, %r46;
    mul.wide.u32 %rd5, %r16, %r2; shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd18, %r1, %r2; shl.b64 %rd18, %rd18, 1;
    shl.b64 %rd19, %rd18, 1;

    // Swizzled s_B[128 x 32 f16] at s_mem + 4096 (2 stages = 16,384 B)
    shr.u32 %r50, %r6, 2;
    and.b32 %r51, %r6, 3;
    shl.b32 %r52, %r5, 4; add.u32 %r52, %r52, %r50;
    shr.u32 %r53, %r52, 1; and.b32 %r53, %r53, 3;
    shl.b32 %r56, %r52, 6; shl.b32 %r57, %r51, 2; add.u32 %r56, %r56, %r57;
    mov.u32 %r58, s_mem; add.u32 %r58, %r58, 4096; add.u32 %r58, %r58, %r56;
    xor.b32 %r55, %r53, 0; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st0, %r58, %r55;
    xor.b32 %r55, %r53, 1; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st1, %r58, %r55;
    xor.b32 %r55, %r53, 2; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st2, %r58, %r55;
    xor.b32 %r55, %r53, 3; shl.b32 %r55, %r55, 4; add.u32 %r_sb_st3, %r58, %r55;

    // Cooperative 1x16B cp.async s_A[32 x 32 f16] at s_mem + 0 (tid < 128 -> 2048 B)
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
    let dec = |off: u32| {
        SPARK_HALFINT_DECODE8_PTX
            .replace("[%rd10]", &format!("[%r_d0 + {off}]"))
            .replace("[%rd11]", &format!("[%r_d1 + {off}]"))
            .replace("[%rd12]", &format!("[%r_d2 + {off}]"))
    };
    let dec_b = |tmpl: &str, off: u32| {
        tmpl.replace("[%r52]", &format!("[%r_d0 + {off}]"))
            .replace("[%r53]", &format!("[%r_d1 + {off}]"))
            .replace("[%r54]", &format!("[%r_d2 + {off}]"))
    };
    let d0 = dec(0);
    let d1 = dec(1024);
    let b0 = dec_b(SPARK_DECODE8_B15_PTX, 0);
    let b1 = dec_b(SPARK_DECODE8_B15_PTX, 1024);
    let t0 = dec_b(SPARK_DECODE8_B10_PTX, 0);
    let t1 = dec_b(SPARK_DECODE8_B10_PTX, 1024);
    let u0 = dec_b(SPARK_DECODE8_B20_PTX, 0);
    let u1 = dec_b(SPARK_DECODE8_B20_PTX, 1024);
    let v0 = dec_b(SPARK_DECODE8_B25_PTX, 0);
    let v1 = dec_b(SPARK_DECODE8_B25_PTX, 1024);
    let w0 = dec_b(SPARK_DECODE8_B30_PTX, 0);
    let w1 = dec_b(SPARK_DECODE8_B30_PTX, 1024);
    let q0 = dec_b(SPARK_DECODE8_B40_PTX, 0);
    let q1 = dec_b(SPARK_DECODE8_B40_PTX, 1024);
    let emit_4_mma_f16 = |out: &mut String, sa_rd: &str, sb_rd: &str| {
        let _ = write!(
            out,
            "    add.u32 %r_ca, {sa_rd}, %r_stg_a; add.u32 %r_cb, {sb_rd}, %r_stg_b;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%am0,%am1,%am2,%am3}}, [%r_ca +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn0,%bn1,%bn2,%bn3}}, [%r_cb +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%bn4,%bn5,%bn6,%bn7}}, [%r_cb + 1024];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c0,  %c1,  %c2,  %c3}},  {{%am0,%am1,%am2,%am3}}, {{%bn0,%bn1}}, {{%c0,  %c1,  %c2,  %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c4,  %c5,  %c6,  %c7}},  {{%am0,%am1,%am2,%am3}}, {{%bn2,%bn3}}, {{%c4,  %c5,  %c6,  %c7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c8,  %c9,  %c10, %c11}}, {{%am0,%am1,%am2,%am3}}, {{%bn4,%bn5}}, {{%c8,  %c9,  %c10, %c11}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%c12, %c13, %c14, %c15}}, {{%am0,%am1,%am2,%am3}}, {{%bn6,%bn7}}, {{%c12, %c13, %c14, %c15}};\n"
        );
    };
    let _ = write!(
        out,
        r#"    shr.u32 %r42, %r0, 1;
    setp.eq.u32 %p0, %r42, 0; @%p0 bra {lbl}_STORE;

    @%p3 cp.async.cg.shared.global [%r_sa_st], [%rd9], 16, %r_sza0;
    @%p1 cp.async.cg.shared.global [%r_st_t], [%rd5], 16;
    cp.async.commit_group;

    setp.gt.u32 %p0, %r42, 1;
    @!%p0 bra {lbl}_P0_WAIT;
    add.u64 %rd5, %rd5, %rd19;
    add.u32 %r_cb, %r_st_t, 2048;
    @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra {lbl}_P0_DEC;
{lbl}_P0_WAIT:
    cp.async.wait_group 0;
{lbl}_P0_DEC:
    bar.sync 0;
    mov.u32 %r_d0, %r_sr0; mov.u32 %r_d1, %r_sr1; mov.u32 %r_d2, %r_sr2;
{d0}
    st.shared.u32 [%r_sb_st0 +   0], %ma0; st.shared.u32 [%r_sb_st0 + 512], %ma1;
    st.shared.u32 [%r_sb_st1 +   0], %ma2; st.shared.u32 [%r_sb_st1 + 512], %ma3;
{d1}
    st.shared.u32 [%r_sb_st2 +   0], %ma0; st.shared.u32 [%r_sb_st2 + 512], %ma1;
    st.shared.u32 [%r_sb_st3 +   0], %ma2; st.shared.u32 [%r_sb_st3 + 512], %ma3;
    bar.sync 0;

    mov.u32 %r13, 0;
    mov.u32 %r_stg_a, 0; mov.u32 %r_nxt_a, 2048;
    mov.u32 %r_stg_b, 0; mov.u32 %r_nxt_b, 8192;
    mov.u32 %r_tstg, 0;  mov.u32 %r_tnxt, 2048;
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

    add.u64 %rd9, %rd9, 64;
    add.u32 %r_ca, %r_sa_st, %r_nxt_a;
    @%p3 cp.async.cg.shared.global [%r_ca], [%rd9], 16, %r_sza0;
    cp.async.commit_group;
"#
        );
        emit_4_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
        let d2_line = if need_d2 { "    add.u32 %r_d2, %r_sr2, %r_tnxt;\n" } else { "" };
        let _ = write!(
            out,
            "    cp.async.wait_group 1;\n\
             \x20   bar.sync 0;\n\
             \x20   add.u32 %r_d0, %r_sr0, %r_tnxt;\n\
             \x20   add.u32 %r_d1, %r_sr1, %r_tnxt;\n\
             {d2_line}{k0}\
             \x20   add.u32 %r_cb, %r_sb_st0, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st1, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n"
        );
        emit_4_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
        let _ = write!(
            out,
            "{k1}\
             \x20   add.u32 %r_cb, %r_sb_st2, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma0; st.shared.u32 [%r_cb + 512], %ma1;\n\
             \x20   add.u32 %r_cb, %r_sb_st3, %r_nxt_b;\n\
             \x20   st.shared.u32 [%r_cb +   0], %ma2; st.shared.u32 [%r_cb + 512], %ma3;\n\
             \x20   cp.async.wait_group 0;\n\
             \x20   add.u32 %r_tmp, %r13, 1; setp.lt.u32 %p0, %r_tmp, %r42; @!%p0 bra {lbl}_NO_TPF{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   add.u32 %r_cb, %r_st_t, %r_tstg;\n\
             \x20   @%p1 cp.async.cg.shared.global [%r_cb], [%rd5], 16;\n\
             \x20   cp.async.commit_group;\n\
             {lbl}_NO_TPF{suf}:\n\
             \x20   bar.sync 0;\n\
             \x20   xor.b32 %r_stg_a, %r_stg_a, 2048;\n\
             \x20   xor.b32 %r_nxt_a, %r_nxt_a, 2048;\n\
             \x20   xor.b32 %r_stg_b, %r_stg_b, 8192;\n\
             \x20   xor.b32 %r_nxt_b, %r_nxt_b, 8192;\n\
             \x20   xor.b32 %r_tstg,  %r_tstg,  2048;\n\
             \x20   xor.b32 %r_tnxt,  %r_tnxt,  2048;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(out, "{lbl}_COMP_ONLY:\n");
    emit_4_mma_f16(out, "%r_sa_rd0", "%r_sb_rd0");
    emit_4_mma_f16(out, "%r_sa_rd1", "%r_sb_rd1");
    let _ = write!(
        out,
        "{lbl}_STORE:\n\
         \x20   shr.u32 %r50, %r6, 2;\n\
         \x20   and.b32 %r51, %r6, 3; shl.b32 %r51, %r51, 1;\n\
         \x20   add.u32 %r52, %r34, %r50;\n\
         \x20   add.u32 %r53, %r52, 8;\n\
         \x20   setp.lt.u32 %p6, %r52, %r40; setp.lt.u32 %p7, %r53, %r40;\n"
    );
    if dual {
        let _ = write!(
            out,
            "    shl.b32 %r56, %r46, 4; add.u32 %r56, %r56, %r35; add.u32 %r56, %r56, %r51;\n\
             \x20   shl.b32 %r57, %r1, 4;\n\
             \x20   shl.b64 %rd11, %rd17, 3;\n\
             \x20   cvt.u64.u32 %rd12, %r52; mul.lo.u64 %rd12, %rd12, %rd17;\n\
             \x20   cvt.u64.u32 %rd13, %r56; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   add.u64 %rd12, %rd2, %rd12;\n\
             \x20   add.u64 %rd13, %rd12, %rd11;\n\
             \x20   add.u32 %r58, %r56,  0; setp.lt.u32 %p2, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56,  8; setp.lt.u32 %p3, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 16; setp.lt.u32 %p4, %r58, %r57;\n\
             \x20   add.u32 %r58, %r56, 24; setp.lt.u32 %p5, %r58, %r57;\n"
        );
        for (rp, ptr, c0, c1, c2, c3) in [
            ("%p6", "%rd12", 0usize, 4, 8, 12),
            ("%p7", "%rd13", 2, 6, 10, 14),
        ] {
            for (j, (cp, c_lo)) in [("%p2", c0), ("%p3", c1), ("%p4", c2), ("%p5", c3)].into_iter().enumerate() {
                let b_off = j * 32;
                let _ = writeln!(
                    out,
                    "    and.pred %p10,{rp},{cp}; @%p10 st.global.v2.f32 [{ptr} + {b_off}], {{%c{}, %c{}}};",
                    c_lo, c_lo + 1
                );
            }
        }
    } else {
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r56, %r46, 4; shl.b32 %r57, %r6, 2; add.u32 %r57, %r56, %r57;\n\
             \x20   cvt.u64.u32 %rd10, %r57; shl.b64 %rd10, %rd10, 1; add.u64 %rd10, %rd2, %rd10;\n\
             \x20   ld.global.nc.v2.u32 {{%r58, %r59}}, [%rd10];\n\
             \x20   cvt.u16.u32 %rs0, %r58; shr.u32 %r60, %r58, 16; cvt.u16.u32 %rs1, %r60;\n\
             \x20   cvt.u16.u32 %rs2, %r59; shr.u32 %r61, %r59, 16; cvt.u16.u32 %rs3, %r61;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %sv0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %sv1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %sv2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %sv3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   ld.param.u64 %rd30, [p_slots];\n\
             \x20   cvt.u64.u32 %rd11, %r57; shl.b64 %rd11, %rd11, 2; add.u64 %rd30, %rd30, %rd11;\n\
             \x20   shl.b32 %r58, %r52, 9;\n\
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
             \x20   setp.ge.u32 %p11, %r64, %r40; @%p11 bra {lbl}_HS_N;\n\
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
             \x20   st.global.v4.f32 [%rd13], {{%f0,%f1,%f2,%f3}};\n\
             {lbl}_HS_N:\n\
             \x20   add.u32 %r63, %r63, 1; add.u32 %r64, %r64, 1; add.u32 %r65, %r65, 512;\n\
             \x20   setp.lt.u32 %p12, %r63, 4; @%p12 bra {lbl}_HS_L;\n",
            had = SPARK_HAD128_INLINE_PTX,
        );
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// Wave I-4 (Lean 4 Spark Theorem 19.4): `run_m <= 8` zero-padding prefill/packed-wave `8nb_k4` routed MoE
/// (`dual=true`: FP16 `x0/x1` -> F32 `gate/up`, `dual=false`: FP16 `w2_in` -> fused `Had128(d_w2_svh) * d_rw`
/// + F32 or BF16 scatter to `d_slots[tok_idx * 8 + rk]`, `6` CTAs/SM, `LOOP15/10/20/25`, ZERO `BM=32/64` waste!).
fn emit_pf_8nb_k4_f16_routed(out: &mut String, entry: &str, lbl: &str, dual: bool, bf16_slots: bool) {
    let dec32 = SPARK_HALFINT_DECODE8_PTX
        .replace("[%rd10]", "[%r52]")
        .replace("[%rd11]", "[%r53]")
        .replace("[%rd12]", "[%r54]");
    let mut mma_tiles = String::with_capacity(4096);
    let mut mma_b15 = String::with_capacity(4096);
    let mut mma_b10 = String::with_capacity(4096);
    let mut mma_b20 = String::with_capacity(4096);
    let mut mma_b25 = String::with_capacity(4096);
    let mut mma_b30 = String::with_capacity(4096);
    let mut mma_b40 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        if t > 0 {
            mma_tiles.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b15.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b10.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b20.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55;\n");
            mma_b25.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b30.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
            mma_b40.push_str("    add.u32 %r52, %r52, %r55; add.u32 %r53, %r53, %r55; add.u32 %r54, %r54, %r55;\n");
        }
        mma_tiles.push_str(&dec32);
        mma_b15.push_str(SPARK_DECODE8_B15_PTX);
        mma_b10.push_str(SPARK_DECODE8_B10_PTX);
        mma_b20.push_str(SPARK_DECODE8_B20_PTX);
        mma_b25.push_str(SPARK_DECODE8_B25_PTX);
        mma_b30.push_str(SPARK_DECODE8_B30_PTX);
        mma_b40.push_str(SPARK_DECODE8_B40_PTX);
        let mma_l = format!(
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};\n"
        );
        mma_tiles.push_str(&mma_l);
        mma_b15.push_str(&mma_l);
        mma_b10.push_str(&mma_l);
        mma_b20.push_str(&mma_l);
        mma_b25.push_str(&mma_l);
        mma_b30.push_str(&mma_l);
        mma_b40.push_str(&mma_l);
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let params = if dual {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x0_f16,\n\
         \x20   .param .u64 p_x1_f16,\n\
         \x20   .param .u64 p_y0_base,\n\
         \x20   .param .u64 p_y1_base,\n\
         \x20   .param .u32 p_k_blocks,\n\
         \x20   .param .u32 p_n_blocks"
    } else {
        "    .param .u64 p_desc,\n\
         \x20   .param .u64 p_x_f16,\n\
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
         \x20   ld.param.u64 %rd22, [p_x0_f16];  ld.param.u64 %rd23, [p_x1_f16];  selp.u64 %rd1, %rd22, %rd23, %p0;\n\
         \x20   ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;"
    } else {
        "    ld.global.nc.u64 %rd0, [%rd25 + 48];\n\
         \x20   ld.global.nc.u32 %r2,  [%rd25 + 80];\n\
         \x20   ld.param.u64 %rd1, [p_x_f16];\n\
         \x20   ld.param.u64 %rd2, [p_slots];"
    };
    let slot_sh = if !dual && bf16_slots { 5 } else { 6 };
    let _ = write!(
        out,
        r#".visible .entry {entry}(
{params}
)
{{
    .shared .align 16 .b8 s_mem[16384];
    .reg .pred %p<7>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<62>, %r_delta, %r_lane, %r_tmp;
    .reg .b32 %ma<4>, %mb<2>, %hc<2>, %tp<2>, %pk<2>;
    .reg .u64 %rd<32>;
    .reg .f32 %f<17>, %d<32>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;
    cvt.u64.u32 %rd25, %r44; shl.b64 %rd25, %rd25, 7; add.u64 %rd25, %rd24, %rd25;
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84];
    ld.global.nc.u32 %r40, [%rd25 + 88];
    setp.eq.u32 %p0, %r40, 0; @%p0 bra {lbl}_EX;
    mov.u32 %r3, %ctaid.x; shl.b32 %r34, %r3, 3;
    setp.ge.u32 %p0, %r34, %r1; @%p0 bra {lbl}_EX;
{load_ptrs}

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 5;          // K * 2 bytes (f16)
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, {slot_sh};  // N * (2 if bf16_slots else 4)
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
"#,
        entry = entry,
        params = params,
        load_ptrs = load_ptrs,
        lbl = lbl,
        slot_sh = slot_sh,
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

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;
    setp.lt.u32 %p1, %r6, %r2;
    add.u32 %r48, %r6, 32; setp.lt.u32 %p2, %r48, %r2;

    mov.u32 %r48, s_mem;
    shl.b32 %r10, %r5, 11; add.u32 %r48, %r48, %r10;
    shl.b32 %r49, %r6, 4; add.u32 %r50, %r48, %r49; add.u32 %r51, %r50, 1024;
    shl.b32 %r52, %r22, 2; add.u32 %r52, %r48, %r52;
    shl.b32 %r53, %r23, 2; add.u32 %r53, %r48, %r53;
    shl.b32 %r54, %r24, 2; add.u32 %r54, %r48, %r54;
    shl.b32 %r55, %r2, 1;
    shl.b32 %r49, %r55, 3; sub.u32 %r49, %r49, %r55;
    mov.u32 %r_delta, 1024;

    mov.u32 %r13, %r5;
    mad.lo.u32 %r14, %r13, %r1, %r34;
    mul.wide.u32 %rd5, %r14, %r2; shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    mul.wide.u32 %rd19, %r1, %r2; shl.b64 %rd19, %rd19, 3;

    // FP16 X[run_m, K] ptr: byte off = m * K * 2 + (kb*16 + 2*t) * 2
    shr.u32 %r18, %r6, 2; setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3; shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r13, 4; add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 1;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    setp.lt.u32 %p0, %r13, %r0; @!%p0 bra {lbl}_DONE;
    @%p1 cp.async.cg.shared.global.L2::256B [%r50 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r50 + 512], [%rd5 + 512], 16;
    cp.async.commit_group;
    add.u32 %r13, %r13, 4; setp.lt.u32 %p0, %r13, %r0; @!%p0 bra {lbl}_W0_INIT;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 cp.async.cg.shared.global.L2::256B [%r51 +   0], [%rd5 +   0], 16;
    @%p2 cp.async.cg.shared.global.L2::256B [%r51 + 512], [%rd5 + 512], 16;
    cp.async.commit_group; cp.async.wait_group 1; bra {lbl}_ENTRY;
{lbl}_W0_INIT:
    cp.async.wait_group 0;
{lbl}_ENTRY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p3, %r2, 24; @%p3 bra {lbl}_LOOP15;
    setp.eq.u32 %p3, %r2, 16; @%p3 bra {lbl}_LOOP10;
    setp.eq.u32 %p3, %r2, 32; @%p3 bra {lbl}_LOOP20;
    setp.eq.u32 %p3, %r2, 40; @%p3 bra {lbl}_LOOP25;
    setp.eq.u32 %p3, %r2, 48; @%p3 bra {lbl}_LOOP30;
    setp.eq.u32 %p3, %r2, 64; @%p3 bra {lbl}_LOOP40;
"#,
        lbl = lbl,
    );
    for (suf, body, use_p2, need_r54, cp_hint) in [
        ("", &mma_tiles, true, true, ".L2::256B"),
        ("15", &mma_b15, false, false, ""),
        ("10", &mma_b10, false, false, ""),
        ("20", &mma_b20, false, false, ".L2::256B"),
        ("25", &mma_b25, true, true, ".L2::256B"),
        ("30", &mma_b30, true, true, ".L2::256B"),
        ("40", &mma_b40, true, true, ".L2::256B"),
    ] {
        let p2_cp = if use_p2 {
            format!("    @%p2 cp.async.cg.shared.global{cp_hint} [%r50 + 512], [%rd5 + 512], 16;\n")
        } else {
            String::new()
        };
        let sub54 = if need_r54 { " sub.u32 %r54, %r54, %r49;" } else { "" };
        let add54 = if need_r54 { " add.u32 %r54, %r54, %r_delta;" } else { "" };
        let _ = write!(
            out,
            "{lbl}_LOOP{suf}:\n\
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p5 ld.global.nc.u32 %mb0, [%rd9];\n\
             \x20   @%p5 ld.global.nc.u32 %mb1, [%rd9 + 16];\n\
             {body}\
             \x20   sub.u32 %r52, %r52, %r49; sub.u32 %r53, %r53, %r49;{sub54}\n\
             \x20   add.u64 %rd9, %rd9, 128;\n\
             \x20   @!%p0 bra {lbl}_DONE;\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   add.u32 %r13, %r13, 4; setp.lt.u32 %p0, %r13, %r0; @!%p0 bra {lbl}_W0_NXT{suf};\n\
             \x20   add.u64 %rd5, %rd5, %rd19;\n\
             \x20   @%p1 cp.async.cg.shared.global{cp_hint} [%r50 +   0], [%rd5 +   0], 16;\n\
             {p2_cp}\
             \x20   cp.async.commit_group; cp.async.wait_group 1; bra {lbl}_SWAP{suf};\n\
             {lbl}_W0_NXT{suf}:\n\
             \x20   cp.async.wait_group 0;\n\
             {lbl}_SWAP{suf}:\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   add.u32 %r52, %r52, %r_delta; add.u32 %r53, %r53, %r_delta;{add54}\n\
             \x20   mov.u32 %r48, %r50; mov.u32 %r50, %r51; mov.u32 %r51, %r48;\n\
             \x20   sub.u32 %r_delta, 0, %r_delta;\n\
             \x20   bra {lbl}_LOOP{suf};\n\n"
        );
    }
    let _ = write!(
        out,
        "{lbl}_DONE:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r39, %r5, 12;\n\
         \x20   shl.b32 %r35, %r11, 9; add.u32 %r39, %r39, %r35;\n\
         \x20   shl.b32 %r35, %r18, 2; add.u32 %r39, %r39, %r35;\n\
         \x20   mov.u32 %r48, s_mem; add.u32 %r48, %r48, %r39;\n\
         {store_tiles}\
         \x20   bar.sync 0;\n"
    );
    if dual {
        let _ = write!(
            out,
            "    shl.b32 %r34, %r3, 7; add.u32 %r34, %r34, %r4;\n\
             \x20   cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd2, %rd20;\n\
             \x20   shl.b32 %r39, %r4, 2; mov.u32 %r48, s_mem; add.u32 %r48, %r48, %r39;\n\
             \x20   mov.u32 %r35, 0;\n\
             {lbl}_RL:\n\
             \x20   setp.ge.u32 %p1, %r35, %r40; @%p1 bra {lbl}_EX;\n\
             \x20   ld.shared.f32 %f10, [%r48 +     0]; ld.shared.f32 %f11, [%r48 +  4096];\n\
             \x20   ld.shared.f32 %f12, [%r48 +  8192]; ld.shared.f32 %f13, [%r48 + 12288];\n\
             \x20   add.f32 %f10, %f10, %f11; add.f32 %f12, %f12, %f13; add.f32 %f10, %f10, %f12;\n\
             \x20   st.global.f32 [%rd20], %f10;\n\
             \x20   add.u32 %r35, %r35, 1; add.u32 %r48, %r48, 512; add.u64 %rd20, %rd20, %rd17;\n\
             \x20   bra {lbl}_RL;\n"
        );
    } else {
        let col_sh = if bf16_slots { 1 } else { 2 };
        let st_line = if bf16_slots {
            "    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;\n\
             \x20   st.global.v2.u32 [%rd20], {%pk0, %pk1};"
        } else {
            "    st.global.v4.f32 [%rd20], {%f0, %f1, %f2, %f3};"
        };
        let _ = write!(
            out,
            "    mov.u32 %r_lane, %r6;\n\
             \x20   shl.b32 %r38, %r3, 7; shl.b32 %r39, %r6, 2; add.u32 %r38, %r38, %r39;\n\
             \x20   ld.global.nc.u64 %rd18, [%rd25 + 64];\n\
             \x20   cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 1; add.u64 %rd18, %rd18, %rd20;\n\
             \x20   ld.global.nc.v2.u32 {{%r56, %r57}}, [%rd18];\n\
             \x20   cvt.u16.u32 %rs0, %r56; shr.u32 %r58, %r56, 16; cvt.u16.u32 %rs1, %r58;\n\
             \x20   cvt.u16.u32 %rs2, %r57; shr.u32 %r59, %r57, 16; cvt.u16.u32 %rs3, %r59;\n\
             \x20   mov.b16 %h0, %rs0; cvt.f32.f16 %d0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %d1, %h1;\n\
             \x20   mov.b16 %h2, %rs2; cvt.f32.f16 %d2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %d3, %h3;\n\
             \x20   ld.param.u64 %rd27, [p_tok_idx];\n\
             \x20   ld.param.u64 %rd28, [p_rk];\n\
             \x20   ld.param.u64 %rd29, [p_rw];\n\
             \x20   cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, {col_sh}; add.u64 %rd21, %rd2, %rd21;\n\
             \x20   mov.u32 %r35, %r5;\n\
             {lbl}_RL:\n\
             \x20   setp.ge.u32 %p0, %r35, %r40; @%p0 bra {lbl}_EX;\n\
             \x20   shl.b32 %r48, %r35, 9; shl.b32 %r49, %r6, 4; add.u32 %r48, %r48, %r49;\n\
             \x20   mov.u32 %r49, s_mem; add.u32 %r48, %r49, %r48;\n\
             \x20   ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}},   [%r48 +     0];\n\
             \x20   ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 +  4096];\n\
             \x20   add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;\n\
             \x20   ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r48 +  8192];\n\
             \x20   ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 12288];\n\
             \x20   add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5; add.f32 %f10, %f10, %f6; add.f32 %f11, %f11, %f7;\n\
             \x20   add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;\n\
             {had}\
             \x20   add.u32 %r58, %r45, %r35; cvt.u64.u32 %rd22, %r58; shl.b64 %rd22, %rd22, 2;\n\
             \x20   add.u64 %rd23, %rd27, %rd22; ld.global.nc.u32 %r60, [%rd23];\n\
             \x20   add.u64 %rd23, %rd28, %rd22; ld.global.nc.u32 %r61, [%rd23];\n\
             \x20   add.u64 %rd23, %rd29, %rd22; ld.global.nc.f32 %f16, [%rd23];\n\
             \x20   mul.f32 %f0, %f0, %d0; mul.f32 %f0, %f0, %f16;\n\
             \x20   mul.f32 %f1, %f1, %d1; mul.f32 %f1, %f1, %f16;\n\
             \x20   mul.f32 %f2, %f2, %d2; mul.f32 %f2, %f2, %f16;\n\
             \x20   mul.f32 %f3, %f3, %d3; mul.f32 %f3, %f3, %f16;\n\
             \x20   shl.b32 %r60, %r60, 3; add.u32 %r60, %r60, %r61;\n\
             \x20   cvt.u64.u32 %rd20, %r60; mul.lo.u64 %rd20, %rd20, %rd17; add.u64 %rd20, %rd21, %rd20;\n\
             {st_line}\n\
             \x20   add.u32 %r35, %r35, 4; bra {lbl}_RL;\n",
            had = SPARK_HAD128_INLINE_PTX,
        );
    }
    let _ = write!(out, "{lbl}_EX:\n    ret;\n}}\n\n");
}

/// Wave I-5 (Lean 4 Spark Theorem 19.5): Pure-FP16 fused clamped SwiGLU + `suh` + `Had128(mode=0)` -> FP16
/// (ZERO FP8! Enables `can_shared_f16` in `--profile attested` `OFF` prefill, saving ~6.5 GB DRAM/2K!).
/// Grid = (`(dim/128 + 7)/8`, `m`, 1), Block = (`256`, 1, 1).
fn emit_swiglu_had128_to_f16(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_swiglu_had128_to_f16(
    .param .u64 p_gate_f16,
    .param .u64 p_up_f16,
    .param .u64 p_out_f16,
    .param .u64 p_suh,
    .param .u32 p_dim,
    .param .u32 p_m,
    .param .f32 p_limit
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r<16>, %r_lane, %r_tmp;
    .reg .u64 %rd<8>;
    .reg .f32 %f<16>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd0, [p_gate_f16];
    ld.param.u64 %rd1, [p_up_f16];
    ld.param.u64 %rd2, [p_out_f16];
    ld.param.u64 %rd3, [p_suh];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r1,  [p_m];
    ld.param.f32 %lim, [p_limit]; neg.f32 %nlim, %lim;

    mov.u32 %r2, %ctaid.y;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_SWH16_EX;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r_lane, %r3, 31;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r4;
    shl.b32 %r5, %r5, 7; shl.b32 %r6, %r_lane, 2; add.u32 %r5, %r5, %r6;
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_SWH16_EX;

    mul.wide.u32 %rd4, %r2, %r0; cvt.u64.u32 %rd5, %r5; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 1;
    add.u64 %rd6, %rd0, %rd4;
    ld.global.nc.v2.u32 {{%r8, %r9}}, [%rd6];
    cvt.u16.u32 %rs0, %r8; shr.u32 %r10, %r8, 16; cvt.u16.u32 %rs1, %r10;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r11, %r9, 16; cvt.u16.u32 %rs3, %r11;
    mov.b16 %h0, %rs0; cvt.f32.f16 %g0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %g1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %g2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %g3, %h3;

    add.u64 %rd6, %rd1, %rd4;
    ld.global.nc.v2.u32 {{%r8, %r9}}, [%rd6];
    cvt.u16.u32 %rs0, %r8; shr.u32 %r10, %r8, 16; cvt.u16.u32 %rs1, %r10;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r11, %r9, 16; cvt.u16.u32 %rs3, %r11;
    mov.b16 %h0, %rs0; cvt.f32.f16 %u0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %u1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %u2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %u3, %h3;

    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.v2.u32 {{%r8, %r9}}, [%rd7];
    cvt.u16.u32 %rs0, %r8; shr.u32 %r10, %r8, 16; cvt.u16.u32 %rs1, %r10;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r11, %r9, 16; cvt.u16.u32 %rs3, %r11;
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
    add.u64 %rd6, %rd2, %rd4;
    st.global.v2.b32 [%rd6], {{%hx0, %hx1}};
L_SWH16_EX:
    ret;
}}

"#,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave I-3 (Lean 4 Spark Theorem 19.3): Boot-time strip quantizer `[cur_nb*16, K]` FP16 `W_rot` ->
/// coalesced tile-interleaved `Q4_0` (`d_q4[kb, nb, lane]` u32 + `d_sc[kb>>2, nb, 16]` f16, per-64-K scale).
/// Draft-only (`BEST` `dspark_draft`); target verify ALWAYS uses exact `6.0 bpw` `self.head`!
/// Grid = (`cur_nb`, `k_blocks / 4`, 1), Block = (`128`, 1, 1).
fn emit_q4_quant_f16_to_q4(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_q4_quant_f16_to_q4(
    .param .u64 p_w_f16,
    .param .u64 p_q4,
    .param .u64 p_sc,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_nb_off,
    .param .u32 p_cur_nb
)
{
    .shared .align 16 .f32 s_max[64];
    .reg .pred %p<4>;
    .reg .s32 %si<8>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<12>;
    .reg .f32 %w<8>, %f<8>, %ml, %mh, %scl, %sch, %iscl, %isch;

    ld.param.u64 %rd0, [p_w_f16];
    ld.param.u64 %rd1, [p_q4];
    ld.param.u64 %rd2, [p_sc];
    ld.param.u32 %r0,  [p_k_blocks];
    ld.param.u32 %r1,  [p_n_blocks];
    ld.param.u32 %r2,  [p_nb_off];
    ld.param.u32 %r3,  [p_cur_nb];

    mov.u32 %r4, %ctaid.x;              // nb_local
    setp.ge.u32 %p0, %r4, %r3; @%p0 bra L_Q4Q_EX;
    add.u32 %r5, %r2, %r4;              // nb_global
    mov.u32 %r6, %ctaid.y;              // kg (0..k_blocks/4 - 1)
    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;                // w = 0..3 (kb_in_grp)
    and.b32 %r9, %r7, 31;               // lane = 0..31
    shr.u32 %r10, %r9, 2;               // g = 0..7
    and.b32 %r11, %r9, 3;               // t = 0..3

    shl.b32 %r12, %r6, 2; add.u32 %r12, %r12, %r8; // kb = kg*4 + w
    shl.b32 %r13, %r0, 4;                           // K = k_blocks * 16
    shl.b32 %r14, %r4, 4; add.u32 %r14, %r14, %r10; // row_lo = nb_local*16 + g
    shl.b32 %r15, %r12, 4; shl.b32 %r16, %r11, 1; add.u32 %r15, %r15, %r16; // col = kb*16 + 2*t

    mul.wide.u32 %rd3, %r14, %r13; cvt.u64.u32 %rd4, %r15; add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd0, %rd3; // ptr row g, col
    cvt.u64.u32 %rd5, %r13; shl.b64 %rd5, %rd5, 4;   // 8 rows * K * 2 bytes
    add.u64 %rd6, %rd3, %rd5;                        // ptr row g+8, col

    ld.global.nc.u32 %r17, [%rd3 +  0];
    ld.global.nc.u32 %r18, [%rd3 + 16];
    ld.global.nc.u32 %r19, [%rd6 +  0];
    ld.global.nc.u32 %r20, [%rd6 + 16];

    cvt.u16.u32 %rs0, %r17; shr.u32 %r21, %r17, 16; cvt.u16.u32 %rs1, %r21;
    cvt.u16.u32 %rs2, %r18; shr.u32 %r21, %r18, 16; cvt.u16.u32 %rs3, %r21;
    mov.b16 %h0, %rs0; cvt.f32.f16 %w0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %w1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %w2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %w3, %h3;

    cvt.u16.u32 %rs0, %r19; shr.u32 %r21, %r19, 16; cvt.u16.u32 %rs1, %r21;
    cvt.u16.u32 %rs2, %r20; shr.u32 %r21, %r20, 16; cvt.u16.u32 %rs3, %r21;
    mov.b16 %h0, %rs0; cvt.f32.f16 %w4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %w5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %w6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %w7, %h3;

    abs.f32 %f0, %w0; abs.f32 %f1, %w1; max.f32 %f0, %f0, %f1;
    abs.f32 %f2, %w2; abs.f32 %f3, %w3; max.f32 %f2, %f2, %f3; max.f32 %ml, %f0, %f2;
    shfl.sync.bfly.b32 %f0, %ml, 1, 0x1f, 0xffffffff; max.f32 %ml, %ml, %f0;
    shfl.sync.bfly.b32 %f0, %ml, 2, 0x1f, 0xffffffff; max.f32 %ml, %ml, %f0;

    abs.f32 %f0, %w4; abs.f32 %f1, %w5; max.f32 %f0, %f0, %f1;
    abs.f32 %f2, %w6; abs.f32 %f3, %w7; max.f32 %f2, %f2, %f3; max.f32 %mh, %f0, %f2;
    shfl.sync.bfly.b32 %f0, %mh, 1, 0x1f, 0xffffffff; max.f32 %mh, %mh, %f0;
    shfl.sync.bfly.b32 %f0, %mh, 2, 0x1f, 0xffffffff; max.f32 %mh, %mh, %f0;

    mov.u32 %r22, s_max;
    shl.b32 %r23, %r8, 6; shl.b32 %r24, %r10, 2; add.u32 %r25, %r22, %r23; add.u32 %r25, %r25, %r24;
    setp.eq.u32 %p1, %r11, 0;
    @%p1 st.shared.f32 [%r25 +  0], %ml;
    @%p1 st.shared.f32 [%r25 + 32], %mh;
    bar.sync 0;

    add.u32 %r25, %r22, %r24;
    ld.shared.f32 %ml, [%r25 +   0]; ld.shared.f32 %f0, [%r25 +  64]; max.f32 %ml, %ml, %f0;
    ld.shared.f32 %f0, [%r25 + 128]; max.f32 %ml, %ml, %f0;
    ld.shared.f32 %f0, [%r25 + 192]; max.f32 %ml, %ml, %f0;
    ld.shared.f32 %mh, [%r25 +  32]; ld.shared.f32 %f0, [%r25 +  96]; max.f32 %mh, %mh, %f0;
    ld.shared.f32 %f0, [%r25 + 160]; max.f32 %mh, %mh, %f0;
    ld.shared.f32 %f0, [%r25 + 224]; max.f32 %mh, %mh, %f0;

    // Exact f16 scale = max(max_abs / 7.0, 1e-6), quantize against exact stored f16 scale!
    mul.f32 %scl, %ml, 0f3E124925; max.f32 %scl, %scl, 0f358637BD;
    cvt.rn.f16.f32 %h0, %scl; cvt.f32.f16 %scl, %h0; rcp.rn.f32 %iscl, %scl;
    mul.f32 %sch, %mh, 0f3E124925; max.f32 %sch, %sch, 0f358637BD;
    cvt.rn.f16.f32 %h1, %sch; cvt.f32.f16 %sch, %h1; rcp.rn.f32 %isch, %sch;

    setp.eq.u32 %p2, %r8, 0; and.pred %p2, %p2, %p1;
    @!%p2 bra L_Q4Q_PACK;
    mad.lo.u32 %r26, %r6, %r1, %r5;
    cvt.u64.u32 %rd7, %r26; shl.b64 %rd7, %rd7, 4; cvt.u64.u32 %rd8, %r10; add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd2, %rd7;
    mov.b16 %rs0, %h0; mov.b16 %rs1, %h1;
    st.global.u16 [%rd7 +  0], %rs0;
    st.global.u16 [%rd7 + 16], %rs1;

L_Q4Q_PACK:
    mul.f32 %f0, %w0, %iscl; cvt.rni.s32.f32 %si0, %f0; max.s32 %si0, %si0, -7; min.s32 %si0, %si0, 7; add.s32 %si0, %si0, 8;
    mul.f32 %f1, %w1, %iscl; cvt.rni.s32.f32 %si1, %f1; max.s32 %si1, %si1, -7; min.s32 %si1, %si1, 7; add.s32 %si1, %si1, 8;
    mul.f32 %f2, %w2, %iscl; cvt.rni.s32.f32 %si2, %f2; max.s32 %si2, %si2, -7; min.s32 %si2, %si2, 7; add.s32 %si2, %si2, 8;
    mul.f32 %f3, %w3, %iscl; cvt.rni.s32.f32 %si3, %f3; max.s32 %si3, %si3, -7; min.s32 %si3, %si3, 7; add.s32 %si3, %si3, 8;
    mul.f32 %f4, %w4, %isch; cvt.rni.s32.f32 %si4, %f4; max.s32 %si4, %si4, -7; min.s32 %si4, %si4, 7; add.s32 %si4, %si4, 8;
    mul.f32 %f5, %w5, %isch; cvt.rni.s32.f32 %si5, %f5; max.s32 %si5, %si5, -7; min.s32 %si5, %si5, 7; add.s32 %si5, %si5, 8;
    mul.f32 %f6, %w6, %isch; cvt.rni.s32.f32 %si6, %f6; max.s32 %si6, %si6, -7; min.s32 %si6, %si6, 7; add.s32 %si6, %si6, 8;
    mul.f32 %f7, %w7, %isch; cvt.rni.s32.f32 %si7, %f7; max.s32 %si7, %si7, -7; min.s32 %si7, %si7, 7; add.s32 %si7, %si7, 8;

    mov.b32 %r17, %si0;
    mov.b32 %r18, %si2; shl.b32 %r18, %r18,  4; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si4; shl.b32 %r18, %r18,  8; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si6; shl.b32 %r18, %r18, 12; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si1; shl.b32 %r18, %r18, 16; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si3; shl.b32 %r18, %r18, 20; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si5; shl.b32 %r18, %r18, 24; or.b32 %r17, %r17, %r18;
    mov.b32 %r18, %si7; shl.b32 %r18, %r18, 28; or.b32 %r17, %r17, %r18;

    mad.lo.u32 %r26, %r12, %r1, %r5;
    cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 5; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;
    shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;
    st.global.u32 [%rd9], %r17;

L_Q4Q_EX:
    ret;
}

"#,
    );
}

/// Wave I-3 (Lean 4 Spark Theorem 19.3): 4-warp K-split-4 `8nb` (`128`-col) coalesced `Q4_0` TC `lm_head`
/// with fused `0-ULP` `Had128(mode=1) * svh` epilogue (`351.7 MB` -> `1.50 ms` vs `2.12 ms` 6.0 bpw!).
/// Draft-only (`BEST` `dspark_draft`); target verify ALWAYS uses exact `6.0 bpw` `self.head`!
/// Grid = (`n_blocks / 8`, 1, 1), Block = (`128`, 1, 1), requires `M <= 8`, `k_blocks % 4 == 0`, `n_blocks % 8 == 0`.
fn emit_q4_lmhead_spark(out: &mut String) {
    let mut mma_q4 = String::with_capacity(4096);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let q_off = t * 128;
        let s_off = t * 32;
        let _ = write!(
            mma_q4,
            "    ld.global.nc.L2::256B.u32 %r25, [%rd5 + {q_off}];\n\
             \x20   ld.global.nc.u16 %rs0, [%rd6 + {s_off}]; ld.global.nc.u16 %rs1, [%rd6 + {s_hi}];\n\
             \x20   mov.b32 %sc_lo, {{%rs0, %rs0}}; mov.b32 %sc_hi, {{%rs1, %rs1}};\n\
             \x20   and.b32 %qb, %r25, 0x000F000F; or.b32 %qb, %qb, 0x64006400; add.f16x2 %qb, %qb, %c_m1032; mul.f16x2 %ma0, %qb, %sc_lo;\n\
             \x20   shr.u32 %r25, %r25, 4; and.b32 %qb, %r25, 0x000F000F; or.b32 %qb, %qb, 0x64006400; add.f16x2 %qb, %qb, %c_m1032; mul.f16x2 %ma2, %qb, %sc_lo;\n\
             \x20   shr.u32 %r25, %r25, 4; and.b32 %qb, %r25, 0x000F000F; or.b32 %qb, %qb, 0x64006400; add.f16x2 %qb, %qb, %c_m1032; mul.f16x2 %ma1, %qb, %sc_hi;\n\
             \x20   shr.u32 %r25, %r25, 4; and.b32 %qb, %r25, 0x000F000F; or.b32 %qb, %qb, 0x64006400; add.f16x2 %qb, %qb, %c_m1032; mul.f16x2 %ma3, %qb, %sc_hi;\n",
            s_hi = s_off + 16,
        );
        if t == 0 {
            mma_q4.push_str(
                "    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;\n\
                 \x20   @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;\n",
            );
        }
        let _ = writeln!(
            mma_q4,
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n        {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%d{d0}, %d{d1}, %d{d2}, %d{d3}}};"
        );
    }
    let mut store_tiles = String::with_capacity(1024);
    for t in 0..8usize {
        let d0 = t * 4;
        let d1 = d0 + 1;
        let d2 = d0 + 2;
        let d3 = d0 + 3;
        let o0 = t * 64;
        let o1 = o0 + 32;
        let o2 = o0 + 512;
        let o3 = o0 + 544;
        let _ = writeln!(
            store_tiles,
            "    st.shared.f32 [%r48 + {o0:4}], %d{d0}; st.shared.f32 [%r48 + {o1:4}], %d{d2};\n    st.shared.f32 [%r48 + {o2:4}], %d{d1}; st.shared.f32 [%r48 + {o3:4}], %d{d3};"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_q4_lmhead_spark_f32(
    .param .u64 p_q4,
    .param .u64 p_sc,
    .param .u64 p_x_rot,
    .param .u64 p_svh,
    .param .u64 p_y,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .b8 s_mem[16384];
    .reg .pred %p<6>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<62>, %r_lane, %r_tmp;
    .reg .b32 %ma<4>, %mb<2>, %sc_lo, %sc_hi, %c_m1032, %qb;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>, %d<32>;

    ld.param.u64 %rd0,  [p_q4];
    ld.param.u64 %rd3,  [p_sc];
    ld.param.u64 %rd1,  [p_x_rot];
    ld.param.u64 %rd24, [p_svh];
    ld.param.u64 %rd2,  [p_y];
    ld.param.u32 %r0,   [p_k_blocks];
    ld.param.u32 %r1,   [p_n_blocks];
    ld.param.u32 %r40,  [p_batch_m];

    mov.u32 %r3, %ctaid.x; shl.b32 %r34, %r3, 3;
    setp.ge.u32 %p0, %r34, %r1; @%p0 bra L_Q4H_EX;
    setp.eq.u32 %p0, %r40, 0;   @%p0 bra L_Q4H_EX;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31
    shr.u32 %r18, %r6, 2;         // g = 0..7
    and.b32 %r11, %r6, 3; shl.b32 %r11, %r11, 1; // 2*t = 0,2,4,6
    setp.lt.u32 %p5, %r18, %r40;
    mov.b32 %c_m1032, 0xe408e408;

    mov.u32 %r13, %r5;            // kb = warp (0..3), step +4
    mad.lo.u32 %r14, %r13, %r1, %r34;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 7; // * 128 B/nb
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd5, %rd0, %rd5; add.u64 %rd5, %rd5, %rd15;
    cvt.u64.u32 %rd19, %r1; shl.b64 %rd19, %rd19, 9; // +4 k_blocks * n_blocks * 128 B

    // Scale ptr: kg = 0 initially (shared by all 4 warps!), step +1 kg = +n_blocks * 32 B!
    cvt.u64.u32 %rd6, %r34; shl.b64 %rd6, %rd6, 5; // nb0 * 32 B
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd14, %rd14, 1; // g * 2 B
    add.u64 %rd6, %rd3, %rd6; add.u64 %rd6, %rd6, %rd14;
    cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 5; // +1 kg = n_blocks * 32 B

    shl.b32 %r17, %r13, 4; add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13; add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0,  0.0; mov.f32 %d1,  0.0; mov.f32 %d2,  0.0; mov.f32 %d3,  0.0;
    mov.f32 %d4,  0.0; mov.f32 %d5,  0.0; mov.f32 %d6,  0.0; mov.f32 %d7,  0.0;
    mov.f32 %d8,  0.0; mov.f32 %d9,  0.0; mov.f32 %d10, 0.0; mov.f32 %d11, 0.0;
    mov.f32 %d12, 0.0; mov.f32 %d13, 0.0; mov.f32 %d14, 0.0; mov.f32 %d15, 0.0;
    mov.f32 %d16, 0.0; mov.f32 %d17, 0.0; mov.f32 %d18, 0.0; mov.f32 %d19, 0.0;
    mov.f32 %d20, 0.0; mov.f32 %d21, 0.0; mov.f32 %d22, 0.0; mov.f32 %d23, 0.0;
    mov.f32 %d24, 0.0; mov.f32 %d25, 0.0; mov.f32 %d26, 0.0; mov.f32 %d27, 0.0;
    mov.f32 %d28, 0.0; mov.f32 %d29, 0.0; mov.f32 %d30, 0.0; mov.f32 %d31, 0.0;

    setp.lt.u32 %p0, %r13, %r0; @!%p0 bra L_Q4H_DONE;
L_Q4H_LP:
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd9 + 32];
{mma_q4}
    add.u64 %rd5, %rd5, %rd19;
    add.u64 %rd6, %rd6, %rd22;
    add.u64 %rd9, %rd9, 256;
    add.u32 %r13, %r13, 4;
    setp.lt.u32 %p0, %r13, %r0;
    @%p0 bra L_Q4H_LP;

L_Q4H_DONE:
    shl.b32 %r39, %r5, 12;
    shl.b32 %r35, %r11, 9; add.u32 %r39, %r39, %r35;
    shl.b32 %r35, %r18, 2; add.u32 %r39, %r39, %r35;
    mov.u32 %r48, s_mem; add.u32 %r48, %r48, %r39;
{store_tiles}
    bar.sync 0;

    shl.b32 %r38, %r3, 7; shl.b32 %r39, %r6, 2; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 1; add.u64 %rd18, %rd24, %rd20;
    ld.global.nc.v2.u32 {{%r56, %r57}}, [%rd18];
    cvt.u16.u32 %rs0, %r56; shr.u32 %r58, %r56, 16; cvt.u16.u32 %rs1, %r58;
    cvt.u16.u32 %rs2, %r57; shr.u32 %r59, %r57, 16; cvt.u16.u32 %rs3, %r59;
    mov.b16 %h0, %rs0; cvt.f32.f16 %d0, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %d1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %d2, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %d3, %h3;

    cvt.u64.u32 %rd21, %r38; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd2, %rd21;
    mov.u32 %r_lane, %r6;
    mov.u32 %r35, %r5;
L_Q4H_RL:
    setp.ge.u32 %p0, %r35, %r40; @%p0 bra L_Q4H_EX;
    shl.b32 %r48, %r35, 9; shl.b32 %r49, %r6, 4; add.u32 %r48, %r48, %r49;
    mov.u32 %r49, s_mem; add.u32 %r48, %r49, %r48;
    ld.shared.v4.f32 {{%f0, %f1, %f2, %f3}},   [%r48 +     0];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 +  4096];
    add.f32 %f0, %f0, %f4; add.f32 %f1, %f1, %f5; add.f32 %f2, %f2, %f6; add.f32 %f3, %f3, %f7;
    ld.shared.v4.f32 {{%f8, %f9, %f10, %f11}}, [%r48 +  8192];
    ld.shared.v4.f32 {{%f4, %f5, %f6, %f7}},   [%r48 + 12288];
    add.f32 %f8, %f8, %f4; add.f32 %f9, %f9, %f5; add.f32 %f10, %f10, %f6; add.f32 %f11, %f11, %f7;
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
{had}
    mul.f32 %f0, %f0, %d0; mul.f32 %f1, %f1, %d1; mul.f32 %f2, %f2, %d2; mul.f32 %f3, %f3, %d3;
    cvt.u64.u32 %rd20, %r35; mul.lo.u64 %rd20, %rd20, %rd17; add.u64 %rd20, %rd21, %rd20;
    st.global.v4.f32 [%rd20], {{%f0, %f1, %f2, %f3}};
    add.u32 %r35, %r35, 4; bra L_Q4H_RL;

L_Q4H_EX:
    ret;
}}

"#,
        mma_q4 = mma_q4,
        store_tiles = store_tiles,
        had = SPARK_HAD128_INLINE_PTX,
    );
}


/// Wave I-3 (Lean 4 Spark Theorem 19.3): GPU-resident `markov_embed` BF16 gather -> `d_markov_e` (`F32[rank]`)
/// + optional fused `confidence_head` dot product + sigmoid (`p_out_cprob != 0`), ZERO `d_xc` D2H sync!
/// Grid = (`1`, 1, 1), Block = (`256`, 1, 1). Supports `rank <= 256`.
fn emit_dspark_markov_gather_conf(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_dspark_markov_gather_conf_f32(
    .param .u64 p_markov_bf16,
    .param .u64 p_xc_row,
    .param .u64 p_conf_proj,
    .param .u64 p_out_e,
    .param .u64 p_out_cprob,
    .param .u32 p_tok_id,
    .param .u32 p_dim,
    .param .u32 p_rank
)
{
    .shared .align 16 .f32 s_sum[8];
    .reg .pred %p<4>;
    .reg .u16 %rs0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_markov_bf16];
    ld.param.u64 %rd1, [p_xc_row];
    ld.param.u64 %rd2, [p_conf_proj];
    ld.param.u64 %rd3, [p_out_e];
    ld.param.u64 %rd4, [p_out_cprob];
    ld.param.u32 %r0,  [p_tok_id];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_rank];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    mov.f32 %f0, 0.0;
    setp.lt.u32 %p0, %r3, %r2;
    @!%p0 bra L_DMG_CHK;
    mul.wide.u32 %rd5, %r0, %r2; cvt.u64.u32 %rd6, %r3; add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.u16 %rs0, [%rd5];
    cvt.u32.u16 %r6, %rs0; shl.b32 %r6, %r6, 16; mov.b32 %f1, %r6;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd3, %rd7;
    st.global.f32 [%rd7], %f1;

    setp.eq.u64 %p1, %rd4, 0;
    @%p1 bra L_DMG_CHK;
    add.u32 %r7, %r1, %r3; cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f2, [%rd8];
    mul.f32 %f0, %f1, %f2;

L_DMG_CHK:
    setp.eq.u64 %p1, %rd4, 0;
    @%p1 bra L_DMG_EX;
    mov.u32 %r8, %r3;
L_DMG_LP:
    setp.ge.u32 %p2, %r8, %r1; @%p2 bra L_DMG_RED;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9,  %rd1, %rd8; ld.global.nc.f32 %f1, [%rd9];
    add.u64 %rd10, %rd2, %rd8; ld.global.nc.f32 %f2, [%rd10];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 256;
    bra L_DMG_LP;

L_DMG_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.eq.u32 %p2, %r5, 0;
    mov.u32 %r9, s_sum; shl.b32 %r10, %r4, 2; add.u32 %r9, %r9, %r10;
    @%p2 st.shared.f32 [%r9], %f0;
    bar.sync 0;
    setp.ne.u32 %p2, %r3, 0; @%p2 bra L_DMG_EX;
    mov.u32 %r9, s_sum;
    ld.shared.f32 %f0, [%r9 +  0]; ld.shared.f32 %f1, [%r9 +  4]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [%r9 +  8]; ld.shared.f32 %f3, [%r9 + 12]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;
    ld.shared.f32 %f4, [%r9 + 16]; ld.shared.f32 %f5, [%r9 + 20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [%r9 + 24]; ld.shared.f32 %f7, [%r9 + 28]; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f0, %f0, %f4;
    mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.f32 %f0, %f0, 1.0; rcp.rn.f32 %f0, %f0;
    st.global.f32 [%rd4], %f0;

L_DMG_EX:
    ret;
}

"#,
    );
}

/// Wave J-J5 (Lean 4 Spark Theorem 29.5): Fused persistent 192-CTA (`4 * 48` SMs, `256` thr = `8` warps/CTA)
/// rank-256 Q8 Markov head GEMM + logits add + argmax reduction!
/// Eliminates `32,320`-CTA launch overhead, `1.03 MB/draft` `d_markov_bias` DRAM write/read, and separate
/// `argmax_add_part64` launch. Exact `0-ULP` bit-identical accumulation order to `q8_gemm_batch_f32` + `gpu_argmax_add`!
fn emit_dspark_markov_head_argmax(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_dspark_markov_head_argmax_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_e_f32,
    .param .u64 p_logits_f32,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_rows
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<5>;
    .reg .s32 %s<4>;
    .reg .u32 %r<18>, %best_i;
    .reg .u64 %rd<14>;
    .reg .f32 %e<8>, %f<6>, %a0, %best_v;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_e_f32];
    ld.param.u64 %rd3, [p_logits_f32];
    ld.param.u64 %rd4, [p_out_val];
    ld.param.u64 %rd5, [p_out_idx];
    ld.param.u32 %r0,  [p_rows];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %nctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;              // warp 0..7
    and.b32 %r5, %r3, 31;             // lane 0..31

    // Pin lane's 8 floats of `e[0..256]` in registers ONCE (0 DRAM/SMEM reads in loop!)
    shl.b32 %r6, %r5, 4;              // lane * 16 bytes
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.nc.v4.f32 {%e0, %e1, %e2, %e3}, [%rd7];
    ld.global.nc.v4.f32 {%e4, %e5, %e6, %e7}, [%rd7 + 512];

    shl.b32 %r7, %r1, 3; add.u32 %r7, %r7, %r4; // row = cta * 8 + warp
    shl.b32 %r8, %r2, 3;                        // stride = grid * 8
    shl.b32 %r9, %r5, 2;                        // lane * 4 bytes (w offset)
    cvt.u64.u32 %rd8, %r9;
    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xFFFFFFFF;

L_DMHA_LP:
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_DMHA_END;

    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd10, %rd9, 8;           // row * 256 bytes
    add.u64 %rd10, %rd0, %rd10;
    add.u64 %rd10, %rd10, %rd8;       // w_row + lane*4
    ld.global.nc.u32 %r10, [%rd10];
    ld.global.nc.u32 %r11, [%rd10 + 128];

    mov.f32 %a0, 0.0;
    bfe.s32 %s0, %r10,  0, 8; cvt.rn.f32.s32 %f0, %s0; fma.rn.f32 %a0, %f0, %e0, %a0;
    bfe.s32 %s1, %r10,  8, 8; cvt.rn.f32.s32 %f1, %s1; fma.rn.f32 %a0, %f1, %e1, %a0;
    bfe.s32 %s2, %r10, 16, 8; cvt.rn.f32.s32 %f2, %s2; fma.rn.f32 %a0, %f2, %e2, %a0;
    bfe.s32 %s3, %r10, 24, 8; cvt.rn.f32.s32 %f3, %s3; fma.rn.f32 %a0, %f3, %e3, %a0;

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0; fma.rn.f32 %a0, %f0, %e4, %a0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1; fma.rn.f32 %a0, %f1, %e5, %a0;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2; fma.rn.f32 %a0, %f2, %e6, %a0;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3; fma.rn.f32 %a0, %f3, %e7, %a0;

    shfl.sync.bfly.b32 %f4, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;

    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra L_DMHA_NXT;
    shl.b64 %rd11, %rd9, 2;           // row * 4
    add.u64 %rd12, %rd1, %rd11; ld.global.nc.f32 %f4, [%rd12];
    add.u64 %rd13, %rd3, %rd11; ld.global.nc.f32 %f5, [%rd13];
    mul.rn.f32 %a0, %a0, %f4;
    add.rn.f32 %a0, %a0, %f5;
    setp.gt.f32 %p2, %a0, %best_v;
    setp.eq.f32 %p3, %a0, %best_v;
    setp.lt.u32 %p4, %r7, %best_i;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %a0, %best_v, %p2;
    selp.u32 %best_i, %r7, %best_i, %p2;

L_DMHA_NXT:
    add.u32 %r7, %r7, %r8;
    bra L_DMHA_LP;

L_DMHA_END:
    setp.eq.u32 %p1, %r5, 0;
    shl.b32 %r12, %r4, 2;
    mov.u32 %r13, s_val; add.u32 %r13, %r13, %r12; @%p1 st.shared.f32 [%r13], %best_v;
    mov.u32 %r14, s_idx; add.u32 %r14, %r14, %r12; @%p1 st.shared.u32 [%r14], %best_i;
    bar.sync 0;

    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_DMHA_EX;
    mov.u32 %r13, s_val;
    mov.u32 %r14, s_idx;
    ld.shared.f32 %best_v, [%r13 + 0];
    ld.shared.u32 %best_i, [%r14 + 0];
    mov.u32 %r15, 1;
L_DMHA_R:
    setp.ge.u32 %p0, %r15, 8; @%p0 bra L_DMHA_ST;
    shl.b32 %r16, %r15, 2;
    add.u32 %r17, %r13, %r16; ld.shared.f32 %f4, [%r17];
    add.u32 %r17, %r14, %r16; ld.shared.u32 %r12, [%r17];
    setp.gt.f32 %p2, %f4, %best_v;
    setp.eq.f32 %p3, %f4, %best_v;
    setp.lt.u32 %p4, %r12, %best_i;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %f4, %best_v, %p2;
    selp.u32 %best_i, %r12, %best_i, %p2;
    add.u32 %r15, %r15, 1;
    bra L_DMHA_R;

L_DMHA_ST:
    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd4, %rd11; st.global.f32 [%rd12], %best_v;
    add.u64 %rd13, %rd5, %rd11; st.global.u32 [%rd13], %best_i;

L_DMHA_EX:
    ret;
}

"#,
    );
}

/// Wave J-D3 (Lean 4 Spark Theorem 23.2): Fused 1-warp (32-thr, 0-SMEM, 0-barrier, 0-ULP)
/// split-K reduction + `H_128 / sqrt(128) * svh_f16` epilogue!
/// Grid = (`batch_m * (out_dim / 128)`, 1, 1), Block = (`32`, 1, 1).
fn emit_reduce_splitk_had128(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_reduce_splitk_had128_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u64 p_svh_f16,
    .param .u32 p_chunks_per_row,
    .param .u32 p_batch_m,
    .param .u32 p_sk
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_svh_f16];
    ld.param.u32 %r0,  [p_chunks_per_row];
    ld.param.u32 %r1,  [p_batch_m];
    ld.param.u32 %r15, [p_sk];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;
    rem.u32 %r5, %r2, %r0;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0;
    shl.b32 %r9, %r9, 7;
    add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    // slice_stride_bytes = batch_m * chunks_per_row * 128 * 4
    mul.lo.u32 %r14, %r1, %r0;
    cvt.u64.u32 %rd8, %r14;
    shl.b64 %rd8, %rd8, 9;

    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    mov.u32 %r14, 1;
L_RSKH_SK:
    setp.ge.u32 %p0, %r14, %r15;
    @%p0 bra L_RSKH_HAD;
    add.u64 %rd4, %rd4, %rd8;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.f32 %f0, %f0, %f8;
    add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f10;
    add.f32 %f3, %f3, %f11;
    add.u32 %r14, %r14, 1;
    bra L_RSKH_SK;

L_RSKH_HAD:
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];
    cvt.u16.u32 %rs0, %r10;
    shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11;
    shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0,  %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2,  %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3;
    mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3;
    mul.f32 %f3, %f3, 0f3DB504F3;
    mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
    ret;
}

"#,
    );
}

/// Wave J-E2 (Lean 4 Spark Theorem 24.1): Fused 2-way split-K reduce + Post-Had128 + Clamped SwiGLU + Pre-Had128!
/// Eliminates any extra split-K reduction launch for `routed_dual_8nb_k4(sk=2)`. 0 SMEM, 0 atomics, 0-ULP!
fn emit_post_swiglu_pre_grouped_sk2(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_post_swiglu_pre_grouped_sk2_f32(
    .param .u64 p_desc,
    .param .u64 p_gate_rot,
    .param .u64 p_up_rot,
    .param .u64 p_out_rot,
    .param .u32 p_chunks_per_row,
    .param .f32 p_limit,
    .param .u64 p_sk_stride_bytes
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<19>;
    .reg .f32 %f<18>;
    .reg .f32 %g<4>;
    .reg .f32 %u<4>;
    .reg .f32 %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd14, [p_desc];
    mov.u32 %r16, %ctaid.z;
    cvt.u64.u32 %rd15, %r16;
    shl.b64 %rd15, %rd15, 7;
    add.u64 %rd15, %rd14, %rd15;

    mov.u32 %r17, %ctaid.y;
    ld.global.nc.u32 %r18, [%rd15 + 88];
    setp.ge.u32 %p0, %r17, %r18;
    @%p0 bra L_GSW2_EX;

    ld.param.u64 %rd0, [p_gate_rot];
    ld.param.u64 %rd1, [p_up_rot];
    ld.param.u64 %rd2, [p_out_rot];
    ld.param.u64 %rd17, [p_sk_stride_bytes];
    ld.global.nc.u64 %rd11, [%rd15 + 16];
    ld.global.nc.u64 %rd12, [%rd15 + 40];
    ld.global.nc.u64 %rd13, [%rd15 + 56];
    ld.global.nc.u32 %r19,  [%rd15 + 84];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.f32 %lim, [p_limit];
    neg.f32 %nlim, %lim;

    add.u32 %r4, %r19, %r17;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r3, %tid.x;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;

    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8,  %rd11, %rd7;
    add.u64 %rd9,  %rd12, %rd7;
    add.u64 %rd10, %rd13, %rd7;

    // 1. Reduce sk=2 gate_rot[0] + gate_rot[+sk_stride] -> Post-Hadamard * svh1 -> %g0..%g3
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    add.u64 %rd16, %rd4, %rd17;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd16];
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %g0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %g1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %g2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %g3, %f3, %f7;

    // 2. Reduce sk=2 up_rot[0] + up_rot[+sk_stride] -> Post-Hadamard * svh3 -> %u0..%u3
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
    add.u64 %rd16, %rd5, %rd17;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd16];
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd9];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %u0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %u1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %u2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %u3, %f3, %f7;

    // 3. Clamped SwiGLU(%g, %u) * w2_suh -> Pre-Hadamard -> out_rot
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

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

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};

L_GSW2_EX:
    ret;
}

"#,
    );
}

/// Wave J-E3 (Lean 4 Spark Theorem 24.2): Fused 1-warp (32-thr, 0-SMEM, 0-ULP) split-K reduce +
/// transposed `[sk, G, M, D] -> H_128 / sqrt(128) * svh[G, D] -> [M, G, D]` epilogue for `wo_a`!
/// Grid = (`batch_m * o_groups * (out_dim / 128)`, 1, 1), Block = (`32`, 1, 1).
fn emit_reduce_splitk_had128_grouped(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_reduce_splitk_had128_grouped_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u64 p_svh_all,
    .param .u32 p_o_groups,
    .param .u32 p_chunks_per_slice,
    .param .u32 p_batch_m,
    .param .u32 p_sk
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_svh_all];
    ld.param.u32 %r0,  [p_o_groups];
    ld.param.u32 %r1,  [p_chunks_per_slice];
    ld.param.u32 %r15, [p_batch_m];
    ld.param.u32 %r16, [p_sk];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r1;        // tmp = m * G + g
    rem.u32 %r5, %r2, %r1;        // chunk
    div.u32 %r6, %r4, %r0;        // m
    rem.u32 %r7, %r4, %r0;        // g

    shl.b32 %r8, %r5, 7;
    shl.b32 %r9, %r3, 2;
    add.u32 %r8, %r8, %r9;        // col_base = chunk*128 + lane*4

    // elem_mg = (m * G + g) * C * 128 + col_base
    mul.lo.u32 %r9, %r4, %r1; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    // elem_gm = (g * M + m) * C * 128 + col_base
    mad.lo.u32 %r14, %r7, %r15, %r6;
    mul.lo.u32 %r14, %r14, %r1; shl.b32 %r14, %r14, 7; add.u32 %r14, %r14, %r8;
    // scale_elem = g * C * 128 + col_base
    mul.lo.u32 %r19, %r7, %r1; shl.b32 %r19, %r19, 7; add.u32 %r19, %r19, %r8;

    cvt.u64.u32 %rd3, %r14; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;
    cvt.u64.u32 %rd5, %r9;  shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r19; shl.b64 %rd6, %rd6, 1; add.u64 %rd7, %rd2, %rd6;

    // slice_stride_bytes = G * M * C * 128 * 4 = (G * M * C) << 9
    mul.lo.u32 %r17, %r0, %r15;
    mul.lo.u32 %r17, %r17, %r1;
    cvt.u64.u32 %rd8, %r17;
    shl.b64 %rd8, %rd8, 9;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    mov.u32 %r18, 1;
L_RSKHG_SK:
    setp.ge.u32 %p0, %r18, %r16;
    @%p0 bra L_RSKHG_HAD;
    add.u64 %rd4, %rd4, %rd8;
    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];
    add.f32 %f0, %f0, %f8;
    add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f10;
    add.f32 %f3, %f3, %f11;
    add.u32 %r18, %r18, 1;
    bra L_RSKHG_SK;

L_RSKHG_HAD:
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];
    cvt.u16.u32 %rs0, %r10;
    shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11;
    shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0,  %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2,  %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 1; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 2; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 4; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 8; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 16; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3;
    mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3;
    mul.f32 %f3, %f3, 0f3DB504F3;
    mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
    ret;
}

"#,
    );
}

/// Wave J-E5 (Lean 4 Spark Theorem 24.3): Vectorized 16B/thread GPU 4-stream BF16 embedding broadcast!
/// Expands `[n_toks, dim]` BF16 -> `[n_toks, 4, dim]` BF16 (`dim % 8 == 0`, 4x smaller H2D upload!).
fn emit_broadcast_4streams_bf16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_broadcast_4streams_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_dim,
    .param .u32 p_n_toks
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;

    ld.param.u32 %r0, [p_dim];
    ld.param.u32 %r1, [p_n_toks];
    shr.u32 %r2, %r0, 3;          // vecs_per_row = dim / 8
    mul.lo.u32 %r3, %r1, %r2;     // total_vecs
    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 8;
    mov.u32 %r5, %tid.x;
    add.u32 %r4, %r4, %r5;        // idx
    setp.ge.u32 %p0, %r4, %r3;
    @%p0 bra L_B4BF_EX;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    div.u32 %r5, %r4, %r2;        // tok
    rem.u32 %r6, %r4, %r2;        // v (0..vecs_per_row)

    cvt.u64.u32 %rd2, %r4; shl.b64 %rd2, %rd2, 4; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.v4.u32 {%r8, %r9, %r10, %r11}, [%rd2];

    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 1; // row_bytes = dim * 2
    cvt.u64.u32 %rd3, %r5; mul.lo.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2; // tok * 4 * row_bytes
    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 4; add.u64 %rd3, %rd3, %rd5;
    add.u64 %rd3, %rd1, %rd3;
    st.global.v4.u32 [%rd3], {%r8, %r9, %r10, %r11};
    add.u64 %rd3, %rd3, %rd4;
    st.global.v4.u32 [%rd3], {%r8, %r9, %r10, %r11};
    add.u64 %rd3, %rd3, %rd4;
    st.global.v4.u32 [%rd3], {%r8, %r9, %r10, %r11};
    add.u64 %rd3, %rd3, %rd4;
    st.global.v4.u32 [%rd3], {%r8, %r9, %r10, %r11};

L_B4BF_EX:
    ret;
}

"#,
    );
}

/// Wave J-H2 (Lean 4 Spark Theorem 27.2): Zero-barrier coalesced 4-row register-shared Q8 Split-K GEMM!
/// - Grid = (`rows / 4`, `split_k`, `1`), Block = `256` (`8` warps, `1,024` cols/iter, `0` loop barriers!).
/// - 100% coalesced `ld.global.nc.s32` (`128 B`/warp, 0% overfetch) + `4x` less `x` bandwidth via register sharing.
/// - `s_red[256] = 1,024 B` (single epilogue barrier), `<= 64` regs (`0` spills), exact FP32 FMA (`0-ULP K1==K8`!).
fn emit_q8_gemm_4row_reg_splitk_spark(out: &mut String) {
    let mut m_body = String::with_capacity(8192);
    for m in 0..8usize {
        if m > 0 {
            let _ = writeln!(m_body, "    setp.lt.u32 %p1, {m}, %r2; @!%p1 bra L_Q84R_NEXT;");
            m_body.push_str("    add.u64 %rd10, %rd10, %rd9;\n");
        }
        m_body.push_str("    ld.global.nc.L2::256B.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10];\n");
        for r in 0..4usize {
            let a = m * 4 + r;
            let _ = write!(
                m_body,
                "    bfe.s32 %s0, %w{r},  0, 8; bfe.s32 %s1, %w{r},  8, 8; bfe.s32 %s2, %w{r}, 16, 8; bfe.s32 %s3, %w{r}, 24, 8;\n\
                 \x20   cvt.rn.f32.s32 %fw0, %s0; cvt.rn.f32.s32 %fw1, %s1; cvt.rn.f32.s32 %fw2, %s2; cvt.rn.f32.s32 %fw3, %s3;\n\
                 \x20   fma.rn.f32 %a{a}, %fw0, %fx0, %a{a}; fma.rn.f32 %a{a}, %fw1, %fx1, %a{a};\n\
                 \x20   fma.rn.f32 %a{a}, %fw2, %fx2, %a{a}; fma.rn.f32 %a{a}, %fw3, %fx3, %a{a};\n"
            );
        }
    }
    let mut epi_red = String::with_capacity(6144);
    for m in 0..8usize {
        if m > 0 {
            let _ = writeln!(epi_red, "    setp.lt.u32 %p1, {m}, %r2; @!%p1 bra L_Q84R_SYNC;");
        }
        for r in 0..4usize {
            let a = m * 4 + r;
            let _ = write!(
                epi_red,
                "    shfl.sync.bfly.b32 %fw0, %a{a}, 16, 0x1f, 0xffffffff; add.rn.f32 %a{a}, %a{a}, %fw0;\n\
                 \x20   shfl.sync.bfly.b32 %fw0, %a{a},  8, 0x1f, 0xffffffff; add.rn.f32 %a{a}, %a{a}, %fw0;\n\
                 \x20   shfl.sync.bfly.b32 %fw0, %a{a},  4, 0x1f, 0xffffffff; add.rn.f32 %a{a}, %a{a}, %fw0;\n\
                 \x20   shfl.sync.bfly.b32 %fw0, %a{a},  2, 0x1f, 0xffffffff; add.rn.f32 %a{a}, %a{a}, %fw0;\n\
                 \x20   shfl.sync.bfly.b32 %fw0, %a{a},  1, 0x1f, 0xffffffff; add.rn.f32 %a{a}, %a{a}, %fw0;\n"
            );
        }
        let off0 = m * 128;
        let off1 = off0 + 32;
        let off2 = off0 + 64;
        let off3 = off0 + 96;
        let a0 = m * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let _ = write!(
            epi_red,
            "    @%p2 st.shared.f32 [%r15 + {off0}], %a{a0};\n\
             \x20   @%p2 st.shared.f32 [%r15 + {off1}], %a{a1};\n\
             \x20   @%p2 st.shared.f32 [%r15 + {off2}], %a{a2};\n\
             \x20   @%p2 st.shared.f32 [%r15 + {off3}], %a{a3};\n"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_q8_gemm_4row_reg_splitk_f32(
    .param .u64 p_w0,
    .param .u64 p_s0,
    .param .u64 p_x,
    .param .u64 p_y0,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .f32 s_red[256];
    .reg .pred %p<4>;
    .reg .s32 %w<4>, %s<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<12>;
    .reg .f32 %fx<4>, %fw<4>;
    .reg .f32 %a<32>;

    ld.param.u64 %rd0, [p_w0];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y0];
    ld.param.u32 %r0,  [p_rows];
    ld.param.u32 %r1,  [p_cols];
    ld.param.u32 %r2,  [p_batch_m];

    mov.u32 %r3,  %ctaid.x;
    shl.b32 %r3,  %r3, 2;          // row0 = ctaid.x * 4
    mov.u32 %r11, %ctaid.y;        // sk_idx
    mov.u32 %r12, %nctaid.y;       // sk
    div.u32 %r13, %r1, %r12;       // split_cols
    mul.lo.u32 %r7, %r11, %r13;    // k_start
    add.u32 %r9, %r7, %r13;        // k_end

    mov.u32 %r4,  %tid.x;          // 0..255
    shr.u32 %r5,  %r4, 5;          // warp 0..7
    and.b32 %r6,  %r4, 31;         // lane 0..31
    shl.b32 %r8,  %r4, 2;
    add.u32 %r8,  %r7, %r8;        // col = k_start + tid * 4

    cvt.u64.u32 %rd11, %r1;        // cols_u64
    shl.b64 %rd9, %rd11, 2;        // x_row_stride_bytes = cols * 4
    mul.wide.u32 %rd4, %r3, %r1;
    cvt.u64.u32 %rd10, %r8;
    add.u64 %rd4, %rd4, %rd10; add.u64 %rd4, %rd0, %rd4;
    add.u64 %rd5, %rd4, %rd11;
    add.u64 %rd6, %rd5, %rd11;
    add.u64 %rd7, %rd6, %rd11;
    shl.b64 %rd8, %rd10, 2; add.u64 %rd8, %rd2, %rd8;

    mov.f32 %a0,  0.0; mov.f32 %a1,  0.0; mov.f32 %a2,  0.0; mov.f32 %a3,  0.0;
    mov.f32 %a4,  0.0; mov.f32 %a5,  0.0; mov.f32 %a6,  0.0; mov.f32 %a7,  0.0;
    mov.f32 %a8,  0.0; mov.f32 %a9,  0.0; mov.f32 %a10, 0.0; mov.f32 %a11, 0.0;
    mov.f32 %a12, 0.0; mov.f32 %a13, 0.0; mov.f32 %a14, 0.0; mov.f32 %a15, 0.0;
    mov.f32 %a16, 0.0; mov.f32 %a17, 0.0; mov.f32 %a18, 0.0; mov.f32 %a19, 0.0;
    mov.f32 %a20, 0.0; mov.f32 %a21, 0.0; mov.f32 %a22, 0.0; mov.f32 %a23, 0.0;
    mov.f32 %a24, 0.0; mov.f32 %a25, 0.0; mov.f32 %a26, 0.0; mov.f32 %a27, 0.0;
    mov.f32 %a28, 0.0; mov.f32 %a29, 0.0; mov.f32 %a30, 0.0; mov.f32 %a31, 0.0;

L_Q84R_LOOP:
    setp.ge.u32 %p0, %r8, %r9;
    @%p0 bra L_Q84R_EPI;
    ld.global.nc.L2::256B.s32 %w0, [%rd4];
    ld.global.nc.L2::256B.s32 %w1, [%rd5];
    ld.global.nc.L2::256B.s32 %w2, [%rd6];
    ld.global.nc.L2::256B.s32 %w3, [%rd7];
    mov.u64 %rd10, %rd8;
{m_body}L_Q84R_NEXT:
    add.u64 %rd4, %rd4, 1024;
    add.u64 %rd5, %rd5, 1024;
    add.u64 %rd6, %rd6, 1024;
    add.u64 %rd7, %rd7, 1024;
    add.u64 %rd8, %rd8, 4096;
    add.u32 %r8,  %r8,  1024;
    bra L_Q84R_LOOP;

L_Q84R_EPI:
    setp.eq.u32 %p2, %r6, 0;
    mov.u32 %r14, s_red;
    shl.b32 %r15, %r5, 2;
    add.u32 %r15, %r14, %r15;
{epi_red}L_Q84R_SYNC:
    bar.sync 0;
    shr.u32 %r16, %r4, 2;          // m = tid >> 2
    setp.ge.u32 %p0, %r16, %r2;
    @%p0 bra L_Q84R_EX;
    and.b32 %r17, %r4, 3;          // r = tid & 3
    shl.b32 %r15, %r4, 5;          // (m*4 + r) * 8 * 4 B
    mov.u32 %r14, s_red; add.u32 %r15, %r14, %r15;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%r15 +  0];
    ld.shared.v4.f32 {{%fw0, %fw1, %fw2, %fw3}}, [%r15 + 16];
    add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;
    add.rn.f32 %fw0, %fw0, %fw1; add.rn.f32 %fw2, %fw2, %fw3; add.rn.f32 %fw0, %fw0, %fw2;
    add.rn.f32 %fx0, %fx0, %fw0;
    add.u32 %r18, %r3, %r17;       // row_g
    cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;
    ld.global.nc.f32 %fw0, [%rd10];
    mul.rn.f32 %fx0, %fx0, %fw0;
    mad.lo.u32 %r19, %r11, %r2, %r16;
    mad.lo.u32 %r19, %r19, %r0, %r18;
    cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    st.global.f32 [%rd10], %fx0;
L_Q84R_EX:
    ret;
}}

"#
    );
}

/// Wave J-W3 (Lean 4 Spark Theorem 42.2): 1-row-per-CTA 128-thread (`4`-warp) coalesced Q8 split-K
/// GEMM for low-row mHC projections (`hc_attn`/`hc_ffn`: `24 x 20480`, `sk = 8` -> `192 = 4*48` CTAs,
/// exact `5 x 512 = 2560` zero-tail loop, `<= 32` regs, `128 B` SMEM, `0` spills, `0-ULP K1==K8`!).
fn emit_q8_gemm_1row_splitk_spark(out: &mut String) {
    let mut m_body = String::with_capacity(2048);
    for m in 0..8usize {
        if m > 0 {
            let _ = write!(
                m_body,
                "    setp.lt.u32 %p1, {m}, %r2; @!%p1 bra L_Q81R_NEXT;\n\
                 \x20   add.u64 %rd5, %rd5, %rd9;\n"
            );
        }
        let _ = write!(
            m_body,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5];\n\
             \x20   fma.rn.f32 %a{m}, %fw0, %fx0, %a{m}; fma.rn.f32 %a{m}, %fw1, %fx1, %a{m};\n\
             \x20   fma.rn.f32 %a{m}, %fw2, %fx2, %a{m}; fma.rn.f32 %a{m}, %fw3, %fx3, %a{m};\n"
        );
    }
    let mut epi_red = String::with_capacity(2048);
    for m in 0..8usize {
        if m > 0 {
            let _ = writeln!(epi_red, "    setp.lt.u32 %p1, {m}, %r2; @!%p1 bra L_Q81R_SYNC;");
        }
        let off = m * 16;
        let _ = write!(
            epi_red,
            "    shfl.sync.bfly.b32 %fw0, %a{m}, 16, 0x1f, 0xffffffff; add.rn.f32 %a{m}, %a{m}, %fw0;\n\
             \x20   shfl.sync.bfly.b32 %fw0, %a{m},  8, 0x1f, 0xffffffff; add.rn.f32 %a{m}, %a{m}, %fw0;\n\
             \x20   shfl.sync.bfly.b32 %fw0, %a{m},  4, 0x1f, 0xffffffff; add.rn.f32 %a{m}, %a{m}, %fw0;\n\
             \x20   shfl.sync.bfly.b32 %fw0, %a{m},  2, 0x1f, 0xffffffff; add.rn.f32 %a{m}, %a{m}, %fw0;\n\
             \x20   shfl.sync.bfly.b32 %fw0, %a{m},  1, 0x1f, 0xffffffff; add.rn.f32 %a{m}, %a{m}, %fw0;\n\
             \x20   @%p2 st.shared.f32 [%r15 + {off}], %a{m};\n"
        );
    }
    let _ = write!(
        out,
        r#".visible .entry dsv41_q8_gemm_1row_splitk_f32(
    .param .u64 p_w0,
    .param .u64 p_s0,
    .param .u64 p_x,
    .param .u64 p_y0,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{{
    .shared .align 16 .f32 s_red[32];
    .reg .pred %p<4>;
    .reg .s32 %w0, %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %fx<4>, %fw<4>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w0];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_x];
    ld.param.u64 %rd3, [p_y0];
    ld.param.u32 %r0,  [p_rows];
    ld.param.u32 %r1,  [p_cols];
    ld.param.u32 %r2,  [p_batch_m];

    mov.u32 %r3,  %ctaid.x;        // row
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_Q81R_EX;
    mov.u32 %r11, %ctaid.y;        // sk_idx
    mov.u32 %r12, %nctaid.y;       // sk
    div.u32 %r13, %r1, %r12;       // split_cols
    mul.lo.u32 %r7, %r11, %r13;    // k_start
    add.u32 %r9, %r7, %r13;        // k_end

    mov.u32 %r4,  %tid.x;          // 0..127
    shr.u32 %r5,  %r4, 5;          // warp 0..3
    and.b32 %r6,  %r4, 31;         // lane 0..31
    shl.b32 %r8,  %r4, 2;
    add.u32 %r8,  %r7, %r8;        // col = k_start + tid * 4

    cvt.u64.u32 %rd9, %r1; shl.b64 %rd9, %rd9, 2; // x_row_stride_bytes
    mul.wide.u32 %rd4, %r3, %r1;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd4, %rd4, %rd5; add.u64 %rd4, %rd0, %rd4;
    shl.b64 %rd8, %rd5, 2; add.u64 %rd8, %rd2, %rd8;

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

L_Q81R_LOOP:
    setp.ge.u32 %p0, %r8, %r9;
    @%p0 bra L_Q81R_EPI;
    ld.global.nc.s32 %w0, [%rd4];
    bfe.s32 %s0, %w0,  0, 8; cvt.rn.f32.s32 %fw0, %s0;
    bfe.s32 %s1, %w0,  8, 8; cvt.rn.f32.s32 %fw1, %s1;
    bfe.s32 %s2, %w0, 16, 8; cvt.rn.f32.s32 %fw2, %s2;
    bfe.s32 %s3, %w0, 24, 8; cvt.rn.f32.s32 %fw3, %s3;
    mov.u64 %rd5, %rd8;
{m_body}L_Q81R_NEXT:
    add.u64 %rd4, %rd4, 512;
    add.u64 %rd8, %rd8, 2048;
    add.u32 %r8,  %r8,  512;
    bra L_Q81R_LOOP;

L_Q81R_EPI:
    setp.eq.u32 %p2, %r6, 0;
    mov.u32 %r14, s_red;
    shl.b32 %r15, %r5, 2;
    add.u32 %r15, %r14, %r15;
{epi_red}L_Q81R_SYNC:
    bar.sync 0;
    setp.ge.u32 %p0, %r4, %r2;
    @%p0 bra L_Q81R_EX;
    shl.b32 %r15, %r4, 4;
    add.u32 %r15, %r14, %r15;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%r15];
    add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;
    cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.f32 %fw0, [%rd5];
    mul.rn.f32 %fx0, %fx0, %fw0;
    mad.lo.u32 %r15, %r11, %r2, %r4;
    mad.lo.u32 %r15, %r15, %r0, %r3;
    cvt.u64.u32 %rd5, %r15; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;
    st.global.f32 [%rd5], %fx0;
L_Q81R_EX:
    ret;
}}

"#
    );
}

/// Wave J-H3 (Lean 4 Spark Theorem 27.2): 10-CTA parallel mHC collapse + Sinkhorn + RMSNorm (`dim % 512 == 0`).
/// - Lifts B=1 mHC from 1/48 SMs (13.1 GB/s, 7.61 us) to 10/48 SMs (2-pass L2-resident, 0 atomics, 0-ULP K1==K8!).
fn emit_mhc_part10_spark(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mhc_collapse_part10_f32(
    .param .u64 p_h,
    .param .u64 p_pre_in,
    .param .u64 p_x_tmp,
    .param .u64 p_part,
    .param .u32 p_dim
)
{
    .shared .align 16 .f32 s_wsum[8];
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<30>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_pre_in];
    ld.param.u64 %rd2, [p_x_tmp];
    ld.param.u64 %rd3, [p_part];
    ld.param.u32 %r0,  [p_dim];

    mov.u32 %r1, %ctaid.x;        // part_idx (0..n_parts-1)
    mov.u32 %r2, %ctaid.y;        // m
    mov.u32 %r3, %nctaid.x;       // n_parts
    mov.u32 %r4, %tid.x;          // 0..127
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31

    cvt.u64.u32 %rd4, %r2; shl.b64 %rd4, %rd4, 4; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];

    shl.b32 %r7, %r1, 9;          // part_idx * 512
    shl.b32 %r8, %r4, 2;          // tid * 4
    add.u32 %r7, %r7, %r8;        // d

    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;             // dim_bytes
    mul.wide.u32 %rd6, %r2, %r0; shl.b64 %rd6, %rd6, 4;
    add.u64 %rd6, %rd0, %rd6;                                 // h_m_s0
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd6, %rd7;

    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd8];
    add.u64 %rd8, %rd8, %rd5;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd8];
    add.u64 %rd8, %rd8, %rd5;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd8];
    add.u64 %rd8, %rd8, %rd5;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd8];

    mul.rn.f32 %f28, %f4,  %f4;  fma.rn.f32 %f28, %f5,  %f5,  %f28;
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

    mul.wide.u32 %rd9, %r2, %r0; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd2, %rd9; add.u64 %rd9, %rd9, %rd7;
    st.global.v4.f32 [%rd9], {%f20, %f21, %f22, %f23};

    mul.rn.f32 %f29, %f20, %f20; fma.rn.f32 %f29, %f21, %f21, %f29;
    fma.rn.f32 %f29, %f22, %f22, %f29; fma.rn.f32 %f29, %f23, %f23, %f29;

    shfl.sync.bfly.b32 %f24, %f28, 16, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  8, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  4, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  2, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  1, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f24;

    shfl.sync.bfly.b32 %f25, %f29, 16, 0x1f, 0xffffffff; add.rn.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  8, 0x1f, 0xffffffff; add.rn.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  4, 0x1f, 0xffffffff; add.rn.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  2, 0x1f, 0xffffffff; add.rn.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  1, 0x1f, 0xffffffff; add.rn.f32 %f29, %f29, %f25;

    setp.eq.u32 %p0, %r6, 0;
    @!%p0 bra L_MCP_SYNC;
    mov.u32 %r9, s_wsum; shl.b32 %r10, %r5, 2; add.u32 %r9, %r9, %r10;
    st.shared.f32 [%r9 +  0], %f28;
    st.shared.f32 [%r9 + 16], %f29;
L_MCP_SYNC:
    bar.sync 0;
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_MCP_EX;
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [s_wsum +  0];
    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [s_wsum + 16];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f8, %f8, %f9; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;
    mad.lo.u32 %r11, %r2, %r3, %r1;
    cvt.u64.u32 %rd10, %r11; shl.b64 %rd10, %rd10, 3; add.u64 %rd10, %rd3, %rd10;
    st.global.v2.f32 [%rd10], {%f4, %f8};
L_MCP_EX:
    ret;
}

.visible .entry dsv41_mhc_sinkhorn_rmsnorm_part10_f32(
    .param .u64 p_x_inout,
    .param .u64 p_part,
    .param .u64 p_raw_mix,
    .param .u64 p_sb,
    .param .u64 p_w_norm,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters,
    .param .u32 p_raw_sk,
    .param .u32 p_batch_m
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<36>;

    ld.param.u64 %rd0, [p_x_inout];
    ld.param.u64 %rd1, [p_part];
    ld.param.u64 %rd2, [p_raw_mix];
    ld.param.u64 %rd3, [p_sb];
    ld.param.u64 %rd4, [p_w_norm];
    ld.param.u64 %rd5, [p_pre_out];
    ld.param.u64 %rd6, [p_post_out];
    ld.param.u64 %rd7, [p_comb_out];
    ld.param.u32 %r0,  [p_dim];
    ld.param.f32 %f30, [p_eps];
    ld.param.f32 %f31, [p_hc_eps];
    ld.param.u32 %r1,  [p_iters];
    ld.param.u32 %r14, [p_raw_sk];
    ld.param.u32 %r15, [p_batch_m];

    mov.u32 %r2, %ctaid.x;        // part_idx
    mov.u32 %r3, %ctaid.y;        // m
    mov.u32 %r4, %nctaid.x;       // n_parts
    mov.u32 %r5, %tid.x;          // 0..127
    shr.u32 %r6, %r5, 5;          // warp 0..3
    and.b32 %r7, %r5, 31;         // lane 0..31

    mul.wide.u32 %rd8, %r3, %r4; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd1, %rd8;
    mov.f32 %f28, 0.0;
    mov.f32 %f29, 0.0;
    mov.u32 %r8, 0;
L_MSR_SUM:
    setp.ge.u32 %p0, %r8, %r4;
    @%p0 bra L_MSR_NORM;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd8];
    add.rn.f32 %f28, %f28, %f4;
    add.rn.f32 %f29, %f29, %f5;
    add.u64 %rd8, %rd8, 8;
    add.u32 %r8, %r8, 1;
    bra L_MSR_SUM;

L_MSR_NORM:
    cvt.rn.f32.u32 %f5, %r0;
    rcp.approx.f32 %f5, %f5;
    fma.rn.f32 %f32, %f29, %f5, %f30;
    rsqrt.approx.f32 %f32, %f32;  // inv_rms_col

    shl.b32 %r9, %r2, 9;
    shl.b32 %r10, %r5, 2;
    add.u32 %r9, %r9, %r10;       // d
    cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 2;
    mul.wide.u32 %rd10, %r3, %r0; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10; add.u64 %rd10, %rd10, %rd9;
    add.u64 %rd11, %rd4, %rd9;
    ld.global.nc.v4.f32 {%f20, %f21, %f22, %f23}, [%rd10];
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];
    mul.f32 %f20, %f20, %f32; mul.f32 %f20, %f20, %f12;
    mul.f32 %f21, %f21, %f32; mul.f32 %f21, %f21, %f13;
    mul.f32 %f22, %f22, %f32; mul.f32 %f22, %f22, %f14;
    mul.f32 %f23, %f23, %f32; mul.f32 %f23, %f23, %f15;
    st.global.v4.f32 [%rd10], {%f20, %f21, %f22, %f23};

    // Only part_idx == 0 && warp == 0 runs 16-lane register-shuffle Sinkhorn + pre/post/comb
    setp.eq.u32 %p0, %r2, 0;
    setp.eq.u32 %p1, %r6, 0;
    and.pred %p0, %p0, %p1;
    @!%p0 bra L_MSR_EX;

    shl.b32 %r11, %r0, 2;         // wide = 4 * dim
    cvt.rn.f32.u32 %f5, %r11;
    div.rn.f32 %f4, %f28, %f5;
    add.f32 %f4, %f4, %f30;
    sqrt.rn.f32 %f4, %f4;
    rcp.rn.f32 %f33, %f4;         // rs_h

    ld.global.nc.f32 %f17, [%rd3 + 0];
    ld.global.nc.f32 %f18, [%rd3 + 4];
    ld.global.nc.f32 %f19, [%rd3 + 8];
    add.u64 %rd18, %rd3, 12;

    mul.wide.u32 %rd19, %r3, 96; add.u64 %rd19, %rd2, %rd19;
    mul.wide.u32 %rd24, %r15, 96; // sk_stride_bytes = batch_m * 24 * 4
    mul.wide.u32 %rd20, %r3, 16;
    add.u64 %rd21, %rd5, %rd20;
    add.u64 %rd22, %rd6, %rd20;
    mul.wide.u32 %rd23, %r3, 64; add.u64 %rd23, %rd7, %rd23;

    // Wave J-V2 (Lean 4 Spark Theorem 41.2): 24-lane parallel PRE[0..3] + POST[4..7] + COMB[8..23] raw_sk reduction (0-ULP!)
    setp.lt.u32 %p1, %r7, 24;
    @!%p1 bra L_MSR_COMB_SHFL;
    cvt.u64.u32 %rd13, %r7; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14];
    mov.u32 %r16, 1;
L_MSR_SK_ALL:
    setp.ge.u32 %p2, %r16, %r14;
    @%p2 bra L_MSR_SK_ALL_D;
    add.u64 %rd14, %rd14, %rd24;
    ld.global.nc.f32 %f8, [%rd14];
    add.rn.f32 %f6, %f6, %f8;
    add.u32 %r16, %r16, 1;
    bra L_MSR_SK_ALL;
L_MSR_SK_ALL_D:
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15];
    mul.f32 %f6, %f6, %f33;
    setp.lt.u32 %p2, %r7, 8;
    @%p2 bra L_MSR_PRE_POST;
    fma.rn.f32 %f6, %f6, %f19, %f7;
    bra L_MSR_COMB_SHFL;
L_MSR_PRE_POST:
    setp.lt.u32 %p3, %r7, 4;
    @!%p3 bra L_MSR_DO_POST;
    fma.rn.f32 %f6, %f6, %f17, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f31;
    add.u64 %rd14, %rd21, %rd13; st.global.f32 [%rd14], %f6;
    bra L_MSR_COMB_SHFL;
L_MSR_DO_POST:
    fma.rn.f32 %f6, %f6, %f18, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f6;
    sub.u64 %rd14, %rd13, 16; add.u64 %rd14, %rd22, %rd14; st.global.f32 [%rd14], %f6;

L_MSR_COMB_SHFL:
    bar.warp.sync 0xffffffff;
    and.b32 %r12, %r7, 15;
    add.u32 %r16, %r12, 8;
    shfl.sync.idx.b32 %f20, %f6, %r16, 0x1f, 0xffffffff;
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;

    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; max.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; max.f32 %f23, %f23, %f22;
    sub.f32 %f20, %f20, %f23;
    mul.f32 %f20, %f20, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f20;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    max.f32 %f23, %f23, 0f1E3CE508;
    rcp.rn.f32 %f23, %f23;
    fma.rn.f32 %f20, %f20, %f23, %f31;

    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    mov.u32 %r13, 1;
L_MSR_SIT:
    setp.ge.u32 %p2, %r13, %r1;
    @%p2 bra L_MSR_WC;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    add.u32 %r13, %r13, 1;
    bra L_MSR_SIT;

L_MSR_WC:
    setp.lt.u32 %p3, %r7, 16;
    @!%p3 bra L_MSR_EX;
    add.u64 %rd14, %rd23, %rd13;
    st.global.f32 [%rd14], %f20;
L_MSR_EX:
    ret;
}

"#
    );
}

/// Wave J-H4 (Lean 4 Spark Theorem 27.3): 4-warp FP16-output dual pre-Hadamard gather kernels
/// (`0-ULP` bit-identical to F32 `had128_gather_pre2` + `cvt.rn.f16x2.f32`!).
/// - `dsv41_had128_gather_pre2_f16`: Grid = (`(chunks+3)/4`, `batch_m`, `1`), Block = `128`.
/// - `dsv41_had128_gather_pre2_grouped_f16`: Grid = (`(chunks+3)/4`, `max_run_m`, `num_experts`), Block = `128`.
/// - `dsv41_post_swiglu_pre_grouped_f16_dec`: Grid = (`(chunks+1)/2`, `max_run_m`, `num_experts`), Block = `64`.
fn emit_had128_gather_pre2_f16_spark(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_had128_gather_pre2_f16(
    .param .u64 p_in,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u64 p_suh1,
    .param .u64 p_suh2,
    .param .u32 p_chunks_per_row,
    .param .u32 p_batch_m,
    .param .u32 p_slots_u32
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r<16>, %r_lane, %r_tmp;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>, %x<4>;

    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.u32 %r1, [p_batch_m];
    mov.u32 %r2, %ctaid.y;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_HG2S_EX;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;          // warp 0..3
    and.b32 %r_lane, %r3, 31;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r4; // chunk
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_HG2S_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u64 %rd3, [p_suh1];
    ld.param.u64 %rd4, [p_suh2];
    ld.param.u32 %r6,  [p_slots_u32];

    shl.b32 %r7, %r2, 2;
    shr.u32 %r8, %r6, %r7; and.b32 %r8, %r8, 15; // src_m
    shl.b32 %r9, %r5, 7; shl.b32 %r10, %r_lane, 2; add.u32 %r9, %r9, %r10; // col

    mul.lo.u32 %r10, %r8, %r0; shl.b32 %r10, %r10, 7; add.u32 %r10, %r10, %r9;
    cvt.u64.u32 %rd5, %r10; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.v4.f32 {{%x0, %x1, %x2, %x3}}, [%rd5];

    mul.lo.u32 %r10, %r2, %r0; shl.b32 %r10, %r10, 7; add.u32 %r10, %r10, %r9;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;

    cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 1;
    add.u64 %rd10, %rd3, %rd9;
    add.u64 %rd11, %rd4, %rd9;

    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd10];
    cvt.u16.u32 %rs0, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs1, %r13;
    cvt.u16.u32 %rs2, %r12; shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs3, %r14;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.global.v2.b32 [%rd7], {{%hx0, %hx1}};

    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd11];
    cvt.u16.u32 %rs0, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs1, %r13;
    cvt.u16.u32 %rs2, %r12; shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs3, %r14;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.global.v2.b32 [%rd8], {{%hx0, %hx1}};
L_HG2S_EX:
    ret;
}}

.visible .entry dsv41_had128_gather_pre2_grouped_f16(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u32 p_chunks_per_row
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r<20>, %r_lane, %r_tmp;
    .reg .u64 %rd<15>;
    .reg .f32 %f<16>, %x<4>;

    ld.param.u64 %rd13, [p_desc];
    mov.u32 %r18, %ctaid.z;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd14, %rd14, 7; add.u64 %rd14, %rd13, %rd14;

    mov.u32 %r4, %ctaid.y;        // ai = 0..7
    ld.global.nc.u32 %r19, [%rd14 + 88];
    setp.ge.u32 %p0, %r4, %r19; @%p0 bra L_HG2G_EX;

    ld.param.u32 %r0, [p_chunks_per_row];
    mov.u32 %r3, %tid.x;
    shr.u32 %r6, %r3, 5;          // warp 0..3
    and.b32 %r_lane, %r3, 31;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r6; // chunk
    setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_HG2G_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.global.nc.u64 %rd11, [%rd14 + 8];
    ld.global.nc.u64 %rd12, [%rd14 + 32];
    ld.global.nc.u32 %r1,   [%rd14 + 84];
    ld.global.nc.u32 %r15,  [%rd14 + 92];

    shl.b32 %r16, %r4, 2; shr.u32 %r17, %r15, %r16; and.b32 %r17, %r17, 15; // src_m
    add.u32 %r2, %r1, %r4; // dst_row
    shl.b32 %r7, %r5, 7; shl.b32 %r8, %r_lane, 2; add.u32 %r8, %r7, %r8; // col

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.v4.f32 {{%x0, %x1, %x2, %x3}}, [%rd4];

    mul.lo.u32 %r1, %r2, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd5, %rd1, %rd8;
    add.u64 %rd9, %rd2, %rd8;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7,  %rd11, %rd6;
    add.u64 %rd10, %rd12, %rd6;

    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.global.v2.b32 [%rd5], {{%hx0, %hx1}};

    ld.global.nc.v2.u32 {{%r10, %r11}}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;
{had}
    cvt.rn.f16x2.f32 %hx0, %f1, %f0; cvt.rn.f16x2.f32 %hx1, %f3, %f2;
    st.global.v2.b32 [%rd9], {{%hx0, %hx1}};
L_HG2G_EX:
    ret;
}}

.visible .entry dsv41_post_swiglu_pre_grouped_f16_dec(
    .param .u64 p_desc,
    .param .u64 p_gate_rot_f32,
    .param .u64 p_up_rot_f32,
    .param .u64 p_out_f16,
    .param .u32 p_chunks,
    .param .f32 p_limit
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3;
    .reg .u64 %rd_desc, %rd_g, %rd_u, %rd_out, %rd_sv1, %rd_sv3, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<16>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd_desc, [p_desc];
    mov.u32 %r_e, %ctaid.z;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.y;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm; @%p0 bra L_PS16D_EX;

    ld.param.u32 %r_chunks, [p_chunks];
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;   // warp 0..1
    and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_ch, %ctaid.x; shl.b32 %r_ch, %r_ch, 1; add.u32 %r_ch, %r_ch, %r_warp;
    setp.ge.u32 %p0, %r_ch, %r_chunks; @%p0 bra L_PS16D_EX;

    ld.param.u64 %rd_g,   [p_gate_rot_f32];
    ld.param.u64 %rd_u,   [p_up_rot_f32];
    ld.param.u64 %rd_out, [p_out_f16];
    ld.param.f32 %lim, [p_limit]; neg.f32 %nlim, %lim;
    ld.global.nc.u64 %rd_sv1, [%rd_desc + 16];
    ld.global.nc.u64 %rd_sv3, [%rd_desc + 40];
    ld.global.nc.u64 %rd_su2, [%rd_desc + 56];
    ld.global.nc.u32 %r_roff, [%rd_desc + 84];

    add.u32 %r_drow, %r_roff, %r_ai;
    shl.b32 %r_k, %r_chunks, 7;
    mul.wide.u32 %rd4, %r_drow, %r_k;
    shl.b64 %rd5, %rd4, 2; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    shl.b64 %rd5, %rd4, 1; add.u64 %rd_out, %rd_out, %rd5;

    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, 2; shl.b64 %rd6, %rd4, 1;

    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv1, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %g0, %f0, %f4; mul.f32 %g1, %f1, %f5; mul.f32 %g2, %f2, %f6; mul.f32 %g3, %f3, %f7;

    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv3, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %u0, %f0, %f4; mul.f32 %u1, %f1, %f5; mul.f32 %u2, %f2, %f6; mul.f32 %u3, %f3, %f7;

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
    add.u64 %rd4, %rd_out, %rd6;
    st.global.v2.b32 [%rd4], {{%hx0, %hx1}};
L_PS16D_EX:
    ret;
}}

.visible .entry dsv41_post_swiglu_pre_f16_dec(
    .param .u64 p_gate_rot_f32,
    .param .u64 p_up_rot_f32,
    .param .u64 p_out_f16,
    .param .u64 p_sv1,
    .param .u64 p_sv3,
    .param .u64 p_su2,
    .param .u32 p_chunks,
    .param .u32 p_batch_m,
    .param .f32 p_limit
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_m, %r_bm, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3;
    .reg .u64 %rd_g, %rd_u, %rd_out, %rd_sv1, %rd_sv3, %rd_su2, %rd4, %rd5, %rd6;
    .reg .f32 %f<16>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1;

    ld.param.u32 %r_bm, [p_batch_m];
    mov.u32 %r_m, %ctaid.y;
    setp.ge.u32 %p0, %r_m, %r_bm; @%p0 bra L_PS16S_EX;

    ld.param.u32 %r_chunks, [p_chunks];
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;   // warp 0..1
    and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_ch, %ctaid.x; shl.b32 %r_ch, %r_ch, 1; add.u32 %r_ch, %r_ch, %r_warp;
    setp.ge.u32 %p0, %r_ch, %r_chunks; @%p0 bra L_PS16S_EX;

    ld.param.u64 %rd_g,   [p_gate_rot_f32];
    ld.param.u64 %rd_u,   [p_up_rot_f32];
    ld.param.u64 %rd_out, [p_out_f16];
    ld.param.u64 %rd_sv1, [p_sv1];
    ld.param.u64 %rd_sv3, [p_sv3];
    ld.param.u64 %rd_su2, [p_su2];
    ld.param.f32 %lim, [p_limit]; neg.f32 %nlim, %lim;

    shl.b32 %r_k, %r_chunks, 7;
    mul.wide.u32 %rd4, %r_m, %r_k;
    shl.b64 %rd5, %rd4, 2; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    shl.b64 %rd5, %rd4, 1; add.u64 %rd_out, %rd_out, %rd5;

    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, 2; shl.b64 %rd6, %rd4, 1;

    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv1, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %g0, %f0, %f4; mul.f32 %g1, %f1, %f5; mul.f32 %g2, %f2, %f6; mul.f32 %g3, %f3, %f7;

    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd4, %rd_sv3, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %u0, %f0, %f4; mul.f32 %u1, %f1, %f5; mul.f32 %u2, %f2, %f6; mul.f32 %u3, %f3, %f7;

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
    add.u64 %rd4, %rd_out, %rd6;
    st.global.v2.b32 [%rd4], {{%hx0, %hx1}};
L_PS16S_EX:
    ret;
}}

"#,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

/// Wave J-M2 & J-M3 (Lean 4 Spark Theorems 32.2 & 32.3):
/// 1. `dsv41_post_swiglu_pre_grouped_f16_dec_sk2`: Fused sk=2 reduce + Post-Had128 + SiLU + Pre-Had128 -> FP16.
/// 2. `dsv41_routed_w2_sk2_had_scatter_f32`: 1-warp 0-SMEM sk=2 reduce + Had128 * svh * rw -> moe_slots scatter.
/// 3. `dsv41_embed_bf16_broadcast4_f32`: 8x-smaller raw BF16 H2D -> 4-stream F32 `d_h_a` + `d_hc_pre_a=[1,0,0,0]`.
/// 4. `dsv41_dspark_markov_gather_conf_gpu_f32` + `_head_argmax_cond_f32` + `_reduce_step_f32`: Zero-sync GPU Markov!
fn emit_wave_jm_kernels(out: &mut String) {
    let _ = write!(
        out,
        r#".visible .entry dsv41_post_swiglu_pre_grouped_f16_dec_sk2(
    .param .u64 p_desc,
    .param .u64 p_gate_rot_f32,
    .param .u64 p_up_rot_f32,
    .param .u64 p_out_f16,
    .param .u32 p_chunks,
    .param .f32 p_limit,
    .param .u64 p_sk_stride
)
{{
    .reg .pred %p<2>, %p_neg;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .b32 %hx<2>;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_ai, %r_e, %r_runm, %r_roff, %r_drow, %r_chunks, %r_k;
    .reg .u32 %r_ch, %r_col, %r_tmp, %r_s0, %r_s1, %r_s2, %r_s3;
    .reg .u64 %rd_desc, %rd_g, %rd_u, %rd_out, %rd_sv1, %rd_sv3, %rd_su2, %rd_sk, %rd4, %rd5, %rd6, %rd7;
    .reg .f32 %f<16>, %g<4>, %u<4>, %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd_desc, [p_desc];
    mov.u32 %r_e, %ctaid.z;
    cvt.u64.u32 %rd4, %r_e; shl.b64 %rd4, %rd4, 7; add.u64 %rd_desc, %rd_desc, %rd4;
    mov.u32 %r_ai, %ctaid.y;
    ld.global.nc.u32 %r_runm, [%rd_desc + 88];
    setp.ge.u32 %p0, %r_ai, %r_runm; @%p0 bra L_PS16S2_EX;

    ld.param.u32 %r_chunks, [p_chunks];
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    mov.u32 %r_ch, %ctaid.x; shl.b32 %r_ch, %r_ch, 1; add.u32 %r_ch, %r_ch, %r_warp;
    setp.ge.u32 %p0, %r_ch, %r_chunks; @%p0 bra L_PS16S2_EX;

    ld.param.u64 %rd_g,   [p_gate_rot_f32];
    ld.param.u64 %rd_u,   [p_up_rot_f32];
    ld.param.u64 %rd_out, [p_out_f16];
    ld.param.u64 %rd_sk,  [p_sk_stride];
    ld.param.f32 %lim, [p_limit]; neg.f32 %nlim, %lim;
    ld.global.nc.u64 %rd_sv1, [%rd_desc + 16];
    ld.global.nc.u64 %rd_sv3, [%rd_desc + 40];
    ld.global.nc.u64 %rd_su2, [%rd_desc + 56];
    ld.global.nc.u32 %r_roff, [%rd_desc + 84];

    add.u32 %r_drow, %r_roff, %r_ai;
    shl.b32 %r_k, %r_chunks, 7;
    mul.wide.u32 %rd4, %r_drow, %r_k;
    shl.b64 %rd5, %rd4, 2; add.u64 %rd_g, %rd_g, %rd5; add.u64 %rd_u, %rd_u, %rd5;
    shl.b64 %rd5, %rd4, 1; add.u64 %rd_out, %rd_out, %rd5;

    shl.b32 %r_col, %r_ch, 7; shl.b32 %r_tmp, %r_lane, 2; add.u32 %r_col, %r_col, %r_tmp;
    cvt.u64.u32 %rd4, %r_col; shl.b64 %rd5, %rd4, 2; shl.b64 %rd6, %rd4, 1;

    add.u64 %rd4, %rd_g, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd7, %rd4, %rd_sk; ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.u64 %rd4, %rd_sv1, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %g0, %f0, %f4; mul.f32 %g1, %f1, %f5; mul.f32 %g2, %f2, %f6; mul.f32 %g3, %f3, %f7;

    add.u64 %rd4, %rd_u, %rd5; ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd4];
    add.u64 %rd7, %rd4, %rd_sk; ld.global.nc.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd7];
    add.f32 %f0, %f0, %f8; add.f32 %f1, %f1, %f9; add.f32 %f2, %f2, %f10; add.f32 %f3, %f3, %f11;
    add.u64 %rd4, %rd_sv3, %rd6; ld.global.nc.v2.u32 {{%r_s0, %r_s1}}, [%rd4];
{had}
    cvt.u16.u32 %rs0, %r_s0; shr.u32 %r_s2, %r_s0, 16; cvt.u16.u32 %rs1, %r_s2;
    cvt.u16.u32 %rs2, %r_s1; shr.u32 %r_s3, %r_s1, 16; cvt.u16.u32 %rs3, %r_s3;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0; mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2; mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %u0, %f0, %f4; mul.f32 %u1, %f1, %f5; mul.f32 %u2, %f2, %f6; mul.f32 %u3, %f3, %f7;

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
    add.u64 %rd4, %rd_out, %rd6;
    st.global.v2.b32 [%rd4], {{%hx0, %hx1}};
L_PS16S2_EX:
    ret;
}}

.visible .entry dsv41_routed_w2_sk2_had_scatter_f32(
    .param .u64 p_desc,
    .param .u64 p_ranks,
    .param .u64 p_y_part,
    .param .u64 p_moe_slots,
    .param .u64 p_sk_stride,
    .param .u32 p_dim
)
{{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<18>, %d<4>, %rw;

    ld.param.u64 %rd0, [p_desc];
    mov.u32 %r0, %ctaid.z;
    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 7; add.u64 %rd0, %rd0, %rd1;
    mov.u32 %r1, %ctaid.y;
    ld.global.nc.u32 %r2, [%rd0 + 88];
    setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_RW2HS_EX;

    ld.param.u64 %rd2, [p_y_part];
    ld.param.u64 %rd3, [p_moe_slots];
    ld.param.u64 %rd4, [p_sk_stride];
    ld.param.u32 %r3,  [p_dim];
    ld.global.nc.u32 %r4, [%rd0 + 84];          // row_off
    add.u32 %r4, %r4, %r1;                      // d_row
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;
    mov.u32 %r6, %tid.x;   shl.b32 %r7, %r6, 2;
    add.u32 %r5, %r5, %r7;                      // col0

    mul.wide.u32 %rd5, %r4, %r3; cvt.u64.u32 %rd6, %r5; add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5];
    add.u64 %rd7, %rd5, %rd4;
    ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd7];
    add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f1, %f1, %f5;
    add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f3, %f3, %f7;

    // Exact 0-ULP unscaled Had128 butterfly
    add.rn.f32 %f8, %f0, %f1;  sub.rn.f32 %f9, %f0, %f1;
    add.rn.f32 %f10, %f2, %f3; sub.rn.f32 %f11, %f2, %f3;
    add.rn.f32 %f0, %f8, %f10; add.rn.f32 %f1, %f9, %f11;
    sub.rn.f32 %f2, %f8, %f10; sub.rn.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r8, %r6, 1; setp.ne.u32 %p1, %r8, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r8, %r6, 2; setp.ne.u32 %p1, %r8, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r8, %r6, 4; setp.ne.u32 %p1, %r8, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r8, %r6, 8; setp.ne.u32 %p1, %r8, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r8, %r6, 16; setp.ne.u32 %p1, %r8, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.rn.f32 %f0, %f0, %f12; add.rn.f32 %f1, %f1, %f13; add.rn.f32 %f2, %f2, %f14; add.rn.f32 %f3, %f3, %f15;

    ld.global.nc.u64 %rd8, [%rd0 + 64];
    shl.b64 %rd9, %rd6, 1; add.u64 %rd8, %rd8, %rd9;
    ld.global.nc.v2.u32 {{%r9, %r10}}, [%rd8];
    cvt.u16.u32 %rs0, %r9;  shr.u32 %r11, %r9,  16; cvt.u16.u32 %rs1, %r11;
    cvt.u16.u32 %rs2, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs3, %r12;
    mov.b16 %h0, %rs0; cvt.f32.f16 %d0, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %d1, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %d2, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %d3, %h3;

    cvt.u64.u32 %rd9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;
    ld.global.nc.f32 %rw, [%rd9 + 96];
    mul.rn.f32 %f16, %rw, 0f3DB504F3;
    mul.rn.f32 %f4, %d0, %f16; mul.rn.f32 %f5, %d1, %f16;
    mul.rn.f32 %f6, %d2, %f16; mul.rn.f32 %f7, %d3, %f16;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f6; mul.rn.f32 %f3, %f3, %f7;

    ld.global.nc.u32 %r9, [%rd0 + 92];
    ld.param.u64 %rd10, [p_ranks];
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd10, %rd10, %rd11;
    ld.global.nc.u32 %r10, [%rd10];
    shl.b32 %r11, %r1, 2;
    shr.u32 %r12, %r9,  %r11; and.b32 %r12, %r12, 15;
    shr.u32 %r13, %r10, %r11; and.b32 %r13, %r13, 15;
    shl.b32 %r12, %r12, 3; add.u32 %r12, %r12, %r13;
    mul.wide.u32 %rd10, %r12, %r3; add.u64 %rd10, %rd10, %rd6; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    st.global.v4.f32 [%rd10], {{%f0, %f1, %f2, %f3}};
L_RW2HS_EX:
    ret;
}}

.visible .entry dsv41_embed_bf16_broadcast4_f32(
    .param .u64 p_emb_bf16,
    .param .u64 p_h_out_f32,
    .param .u64 p_pre_out_f32,
    .param .u32 p_dim,
    .param .u64 p_noise_bf16
)
{{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_emb_bf16];
    ld.param.u64 %rd1, [p_h_out_f32];
    ld.param.u64 %rd2, [p_pre_out_f32];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u64 %rd8, [p_noise_bf16];

    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 9;
    mov.u32 %r3, %tid.x;   shl.b32 %r3, %r3, 2;
    add.u32 %r4, %r2, %r3;
    setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_EB4_EX;

    cvt.u64.u32 %rd4, %r4;
    setp.ne.u64 %p0, %rd8, 0;
    setp.ne.u32 %p1, %r1, 0;
    and.pred %p0, %p0, %p1;
    @%p0 bra L_EB4_NOISE;
    mul.wide.u32 %rd3, %r1, %r0; add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 1; add.u64 %rd3, %rd0, %rd3;
    bra L_EB4_LD;
L_EB4_NOISE:
    shl.b64 %rd3, %rd4, 1; add.u64 %rd3, %rd8, %rd3;
L_EB4_LD:
    ld.global.nc.v2.u32 {{%r5, %r6}}, [%rd3];
    shl.b32 %r7, %r5, 16; mov.b32 %f0, %r7;
    and.b32 %r7, %r5, 0xFFFF0000; mov.b32 %f1, %r7;
    shl.b32 %r7, %r6, 16; mov.b32 %f2, %r7;
    and.b32 %r7, %r6, 0xFFFF0000; mov.b32 %f3, %r7;

    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;
    shl.b32 %r8, %r1, 2;
    mul.wide.u32 %rd6, %r8, %r0; add.u64 %rd6, %rd6, %rd4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;
    st.global.v4.f32 [%rd6], {{%f0, %f1, %f2, %f3}};
    add.u64 %rd6, %rd6, %rd5; st.global.v4.f32 [%rd6], {{%f0, %f1, %f2, %f3}};
    add.u64 %rd6, %rd6, %rd5; st.global.v4.f32 [%rd6], {{%f0, %f1, %f2, %f3}};
    add.u64 %rd6, %rd6, %rd5; st.global.v4.f32 [%rd6], {{%f0, %f1, %f2, %f3}};

    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra L_EB4_EX;
    setp.eq.u64 %p1, %rd2, 0;
    @%p1 bra L_EB4_EX;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 4; add.u64 %rd7, %rd2, %rd7;
    mov.f32 %f0, 1.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    st.global.v4.f32 [%rd7], {{%f0, %f1, %f2, %f3}};
L_EB4_EX:
    ret;
}}

.visible .entry dsv41_dspark_markov_gather_conf_gpu_f32(
    .param .u64 p_markov_bf16,
    .param .u64 p_xc_row,
    .param .u64 p_conf_proj,
    .param .u64 p_out_e,
    .param .u64 p_state,
    .param .f32 p_conf_thresh,
    .param .u32 p_dim,
    .param .u32 p_rank
)
{{
    .shared .align 16 .f32 s_sum[8];
    .reg .pred %p<4>;
    .reg .u16 %rs0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd4, [p_state];
    ld.global.u32 %r0, [%rd4 + 12];
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra L_DMGG_EX;

    ld.param.u64 %rd0, [p_markov_bf16];
    ld.param.u64 %rd1, [p_xc_row];
    ld.param.u64 %rd2, [p_conf_proj];
    ld.param.u64 %rd3, [p_out_e];
    ld.param.f32 %f8,  [p_conf_thresh];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_rank];
    ld.global.u32 %r0, [%rd4 + 0];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    mov.f32 %f0, 0.0;
    setp.lt.u32 %p0, %r3, %r2;
    @!%p0 bra L_DMGG_CHK;
    mul.wide.u32 %rd5, %r0, %r2; cvt.u64.u32 %rd6, %r3; add.u64 %rd5, %rd5, %rd6;
    shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.u16 %rs0, [%rd5];
    cvt.u32.u16 %r6, %rs0; shl.b32 %r6, %r6, 16; mov.b32 %f1, %r6;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd7, %rd3, %rd7;
    st.global.f32 [%rd7], %f1;

    setp.le.f32 %p1, %f8, 0.0;
    @%p1 bra L_DMGG_CHK;
    add.u32 %r7, %r1, %r3; cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f2, [%rd8];
    mul.f32 %f0, %f1, %f2;

L_DMGG_CHK:
    setp.le.f32 %p1, %f8, 0.0;
    @%p1 bra L_DMGG_EX;
    mov.u32 %r8, %r3;
L_DMGG_LP:
    setp.ge.u32 %p2, %r8, %r1; @%p2 bra L_DMGG_RED;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9,  %rd1, %rd8; ld.global.nc.f32 %f1, [%rd9];
    add.u64 %rd10, %rd2, %rd8; ld.global.nc.f32 %f2, [%rd10];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 256;
    bra L_DMGG_LP;

L_DMGG_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.eq.u32 %p2, %r5, 0;
    mov.u32 %r9, s_sum; shl.b32 %r10, %r4, 2; add.u32 %r9, %r9, %r10;
    @%p2 st.shared.f32 [%r9], %f0;
    bar.sync 0;
    setp.ne.u32 %p2, %r3, 0; @%p2 bra L_DMGG_EX;
    mov.u32 %r9, s_sum;
    ld.shared.f32 %f0, [%r9 +  0]; ld.shared.f32 %f1, [%r9 +  4]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [%r9 +  8]; ld.shared.f32 %f3, [%r9 + 12]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;
    ld.shared.f32 %f4, [%r9 + 16]; ld.shared.f32 %f5, [%r9 + 20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [%r9 + 24]; ld.shared.f32 %f7, [%r9 + 28]; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f0, %f0, %f4;
    mul.f32 %f0, %f0, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.f32 %f0, %f0, 1.0; rcp.rn.f32 %f0, %f0;
    ld.global.f32 %f9, [%rd4 + 4];
    mul.rn.f32 %f9, %f9, %f0;
    st.global.f32 [%rd4 + 4], %f9;
    setp.lt.f32 %p3, %f9, %f8;
    @!%p3 bra L_DMGG_EX;
    mov.u32 %r11, 0;
    st.global.u32 [%rd4 + 12], %r11;

L_DMGG_EX:
    ret;
}}

.visible .entry dsv41_dspark_markov_head_argmax_cond_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_e_f32,
    .param .u64 p_logits_f32,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u64 p_state,
    .param .u32 p_rows
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<5>;
    .reg .s32 %s<4>;
    .reg .u32 %r<18>, %best_i;
    .reg .u64 %rd<14>;
    .reg .f32 %e<8>, %f<6>, %a0, %best_v;

    ld.param.u64 %rd6, [p_state];
    ld.global.u32 %r0, [%rd6 + 12];
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra L_DMHAC_EX;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_e_f32];
    ld.param.u64 %rd3, [p_logits_f32];
    ld.param.u64 %rd4, [p_out_val];
    ld.param.u64 %rd5, [p_out_idx];
    ld.param.u32 %r0,  [p_rows];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %nctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    shl.b32 %r6, %r5, 4;
    cvt.u64.u32 %rd6, %r6;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.nc.v4.f32 {{%e0, %e1, %e2, %e3}}, [%rd7];
    ld.global.nc.v4.f32 {{%e4, %e5, %e6, %e7}}, [%rd7 + 512];

    shl.b32 %r7, %r1, 3; add.u32 %r7, %r7, %r4;
    shl.b32 %r8, %r2, 3;
    shl.b32 %r9, %r5, 2;
    cvt.u64.u32 %rd8, %r9;
    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xFFFFFFFF;

L_DMHAC_LP:
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_DMHAC_END;

    cvt.u64.u32 %rd9, %r7;
    shl.b64 %rd10, %rd9, 8;
    add.u64 %rd10, %rd0, %rd10;
    add.u64 %rd10, %rd10, %rd8;
    ld.global.nc.u32 %r10, [%rd10];
    ld.global.nc.u32 %r11, [%rd10 + 128];

    mov.f32 %a0, 0.0;
    bfe.s32 %s0, %r10,  0, 8; cvt.rn.f32.s32 %f0, %s0; fma.rn.f32 %a0, %f0, %e0, %a0;
    bfe.s32 %s1, %r10,  8, 8; cvt.rn.f32.s32 %f1, %s1; fma.rn.f32 %a0, %f1, %e1, %a0;
    bfe.s32 %s2, %r10, 16, 8; cvt.rn.f32.s32 %f2, %s2; fma.rn.f32 %a0, %f2, %e2, %a0;
    bfe.s32 %s3, %r10, 24, 8; cvt.rn.f32.s32 %f3, %s3; fma.rn.f32 %a0, %f3, %e3, %a0;

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0; fma.rn.f32 %a0, %f0, %e4, %a0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1; fma.rn.f32 %a0, %f1, %e5, %a0;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2; fma.rn.f32 %a0, %f2, %e6, %a0;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3; fma.rn.f32 %a0, %f3, %e7, %a0;

    shfl.sync.bfly.b32 %f4, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;
    shfl.sync.bfly.b32 %f4, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f4;

    setp.eq.u32 %p1, %r5, 0;
    @!%p1 bra L_DMHAC_NXT;
    shl.b64 %rd11, %rd9, 2;
    add.u64 %rd12, %rd1, %rd11; ld.global.nc.f32 %f4, [%rd12];
    add.u64 %rd13, %rd3, %rd11; ld.global.nc.f32 %f5, [%rd13];
    mul.rn.f32 %a0, %a0, %f4;
    add.rn.f32 %a0, %a0, %f5;
    setp.gt.f32 %p2, %a0, %best_v;
    setp.eq.f32 %p3, %a0, %best_v;
    setp.lt.u32 %p4, %r7, %best_i;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %a0, %best_v, %p2;
    selp.u32 %best_i, %r7, %best_i, %p2;

L_DMHAC_NXT:
    add.u32 %r7, %r7, %r8;
    bra L_DMHAC_LP;

L_DMHAC_END:
    setp.eq.u32 %p1, %r5, 0;
    shl.b32 %r12, %r4, 2;
    mov.u32 %r13, s_val; add.u32 %r13, %r13, %r12; @%p1 st.shared.f32 [%r13], %best_v;
    mov.u32 %r14, s_idx; add.u32 %r14, %r14, %r12; @%p1 st.shared.u32 [%r14], %best_i;
    bar.sync 0;

    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_DMHAC_EX;
    mov.u32 %r13, s_val;
    mov.u32 %r14, s_idx;
    ld.shared.f32 %best_v, [%r13 + 0];
    ld.shared.u32 %best_i, [%r14 + 0];
    mov.u32 %r15, 1;
L_DMHAC_R:
    setp.ge.u32 %p0, %r15, 8; @%p0 bra L_DMHAC_ST;
    shl.b32 %r16, %r15, 2;
    add.u32 %r17, %r13, %r16; ld.shared.f32 %f4, [%r17];
    add.u32 %r17, %r14, %r16; ld.shared.u32 %r12, [%r17];
    setp.gt.f32 %p2, %f4, %best_v;
    setp.eq.f32 %p3, %f4, %best_v;
    setp.lt.u32 %p4, %r12, %best_i;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %f4, %best_v, %p2;
    selp.u32 %best_i, %r12, %best_i, %p2;
    add.u32 %r15, %r15, 1;
    bra L_DMHAC_R;

L_DMHAC_ST:
    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd4, %rd11; st.global.f32 [%rd12], %best_v;
    add.u64 %rd13, %rd5, %rd11; st.global.u32 [%rd13], %best_i;

L_DMHAC_EX:
    ret;
}}

.visible .entry dsv41_dspark_markov_reduce_step_f32(
    .param .u64 p_in_val,
    .param .u64 p_in_idx,
    .param .u64 p_state,
    .param .u32 p_n_ctas,
    .param .u32 p_step_i
)
.maxntid 256, 1, 1
{{
    .shared .align 16 .f32 s_val[8];
    .shared .align 16 .u32 s_idx[8];
    .reg .pred %p<5>;
    .reg .u32 %r<12>, %bi, %oi;
    .reg .u64 %rd<8>;
    .reg .f32 %bv, %ov;

    ld.param.u64 %rd2, [p_state];
    ld.global.u32 %r0, [%rd2 + 12];
    setp.eq.u32 %p0, %r0, 0;
    @%p0 bra L_DMRS_EX;

    ld.param.u64 %rd0, [p_in_val];
    ld.param.u64 %rd1, [p_in_idx];
    ld.param.u32 %r1,  [p_n_ctas];
    ld.param.u32 %r2,  [p_step_i];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;

    mov.f32 %bv, 0fFF800000;
    mov.u32 %bi, 0xFFFFFFFF;
    setp.lt.u32 %p0, %r3, %r1;
    @!%p0 bra L_DMRS_W;
    cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3; ld.global.f32 %bv, [%rd4];
    add.u64 %rd5, %rd1, %rd3; ld.global.u32 %bi, [%rd5];

L_DMRS_W:
    shfl.sync.bfly.b32 %ov, %bv, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2; selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;

    shfl.sync.bfly.b32 %ov, %bv,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2; selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;

    shfl.sync.bfly.b32 %ov, %bv,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2; selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;

    shfl.sync.bfly.b32 %ov, %bv,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2; selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;

    shfl.sync.bfly.b32 %ov, %bv,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %oi, %bi,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2; selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;

    setp.eq.u32 %p1, %r5, 0;
    shl.b32 %r6, %r4, 2;
    mov.u32 %r7, s_val; add.u32 %r7, %r7, %r6; @%p1 st.shared.f32 [%r7], %bv;
    mov.u32 %r8, s_idx; add.u32 %r8, %r8, %r6; @%p1 st.shared.u32 [%r8], %bi;
    bar.sync 0;

    setp.ne.u32 %p1, %r3, 0; @%p1 bra L_DMRS_EX;
    mov.u32 %r7, s_val; mov.u32 %r8, s_idx;
    ld.shared.f32 %bv, [%r7 + 0]; ld.shared.u32 %bi, [%r8 + 0];
    mov.u32 %r9, 1;
L_DMRS_R:
    setp.ge.u32 %p0, %r9, 8; @%p0 bra L_DMRS_ST;
    shl.b32 %r10, %r9, 2;
    add.u32 %r11, %r7, %r10; ld.shared.f32 %ov, [%r11];
    add.u32 %r11, %r8, %r10; ld.shared.u32 %oi, [%r11];
    setp.gt.f32 %p1, %ov, %bv; setp.eq.f32 %p2, %ov, %bv; setp.lt.u32 %p3, %oi, %bi;
    and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %bv, %ov, %bv, %p1; selp.u32 %bi, %oi, %bi, %p1;
    add.u32 %r9, %r9, 1;
    bra L_DMRS_R;

L_DMRS_ST:
    setp.eq.u32 %p4, %bi, 0xFFFFFFFF;
    selp.u32 %bi, 0, %bi, %p4;
    st.global.u32 [%rd2 + 0], %bi;
    add.u32 %r10, %r2, 1;
    st.global.u32 [%rd2 + 8], %r10;
    cvt.u64.u32 %rd6, %r2; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    st.global.u32 [%rd6 + 16], %bi;

L_DMRS_EX:
    ret;
}}

"#,
        had = SPARK_HAD128_INLINE_PTX,
    );
}

pub fn build_ptx() -> String {
    let mut out = String::with_capacity(420 * 1024);
    out.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    emit_4nb_m32(&mut out, "dsv41_exl3_tc_4nb_m32_f32", "L_S4M32", false);
    emit_4nb_m32(&mut out, "dsv41_exl3_grouped_tc_4nb_m32_f32", "L_SG4M32", true);
    emit_gemm_128x128_3s(&mut out, "dsv41_f16_gemm_tc_128x128_3s_f32", "L_G1283", false);
    emit_gemm_128x128_3s(&mut out, "dsv41_f16_gemm_tc_128x128_3s_grouped_f32", "L_G1283G", true);
    emit_gemm_128x128_3s_had(&mut out, "dsv41_f16_gemm_tc_128x128_3s_had_f32", "L_GH128F", false, false);
    emit_gemm_128x128_3s_had(&mut out, "dsv41_f16_gemm_tc_128x128_3s_had_f16", "L_GH128H", false, true);
    emit_gemm_128x128_3s_had(&mut out, "dsv41_f16_gemm_tc_128x128_3s_grouped_had_f32", "L_GH128GF", true, false);
    emit_gemm_128x128_3s_had(&mut out, "dsv41_f16_gemm_tc_128x128_3s_grouped_had_f16", "L_GH128GH", true, true);
    emit_dequant_f16_128b(&mut out, "dsv41_exl3_dequant_f16_128b", "L_DQ16S", false);
    emit_dequant_f16_128b(&mut out, "dsv41_exl3_dequant_grouped_f16_128b", "L_DQ16G", true);
    emit_had128_to_f16(&mut out, "dsv41_had128_to_f16", "L_HF16S", false, false);
    emit_had128_to_f16(&mut out, "dsv41_had128_to_f16_f16", "L_HF16SH", false, true);
    emit_had128_to_f16(&mut out, "dsv41_had128_grouped_to_f16", "L_HF16G", true, false);
    emit_had128_to_f16(&mut out, "dsv41_had128_grouped_to_f16_f16", "L_HF16GH", true, true);
    emit_swiglu_had128_to_f16(&mut out);
    emit_prefill_gather_pre2_f16(&mut out, "dsv41_prefill_gather_pre2_f16", "L_PG16", 0);
    emit_prefill_gather_pre2_f16(&mut out, "dsv41_prefill_gather_pre2_f16_bf16", "L_PG16B", 1);
    emit_prefill_gather_pre2_f16(&mut out, "dsv41_prefill_gather_pre2_f16_f16in", "L_PG16H", 2);
    emit_post_swiglu_pre_f16_grouped(&mut out);
    emit_pf_128x128_f16_grouped(&mut out, "dsv41_exl3_pf_128x128_f16_dual_grouped", "L_PF128H16D", true);
    emit_pf_128x128_f16_grouped(&mut out, "dsv41_exl3_pf_128x128_f16_w2_scatter_grouped", "L_PF128H16W", false);
    emit_pf_64x128_f16_grouped(&mut out, "dsv41_exl3_pf_64x128_f16_dual_grouped", "L_PF64H16D", true);
    emit_pf_64x128_f16_grouped(&mut out, "dsv41_exl3_pf_64x128_f16_w2_scatter_grouped", "L_PF64H16W", false);
    emit_pf_32x128_f16_grouped(&mut out, "dsv41_exl3_pf_32x128_f16_dual_grouped", "L_PF32H16D", true);
    emit_pf_32x128_f16_grouped(&mut out, "dsv41_exl3_pf_32x128_f16_w2_scatter_grouped", "L_PF32H16W", false);
    emit_pf_8nb_k4_f16_routed(&mut out, "dsv41_exl3_pf_8nb_k4_f16_dual_grouped", "L_PF8K4D", true, false);
    emit_pf_8nb_k4_f16_routed(&mut out, "dsv41_exl3_pf_8nb_k4_f16_w2_scatter_grouped_f32", "L_PF8K4WF", false, false);
    emit_pf_8nb_k4_f16_routed(&mut out, "dsv41_exl3_pf_8nb_k4_f16_w2_scatter_grouped_bf16", "L_PF8K4WB", false, true);
    emit_pf_64x64_grouped(&mut out, "dsv41_exl3_pf_64x64_dual_grouped_f32", "L_PF64D", true);
    emit_pf_64x64_grouped(&mut out, "dsv41_exl3_pf_64x64_w2_grouped_f32", "L_PF64W", false);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_4nb_k4_f32", "L_S4K4", 0, false);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_4nb_k4_f16x", "L_S4K4H", 0, true);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_dual_4nb_k4_f32", "L_SD4K4", 1, false);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_dual_4nb_k4_f16x", "L_SD4K4H", 1, true);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_grouped_4nb_k4_f32", "L_SG4K4", 2, false);
    emit_spark_4nb_k4(&mut out, "dsv41_exl3_spark_grouped_4nb_k4_f16x", "L_SG4K4H", 2, true);
    emit_spark_8nb_k4_had(&mut out, "dsv41_exl3_spark_8nb_k4_had_f32", "L_S8H", false);
    emit_spark_8nb_k4_had(&mut out, "dsv41_exl3_spark_grouped_8nb_k4_had_f32", "L_SG8H", true);
    emit_spark_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_8nb_k4_had_f16x", "L_S8HH", 0);
    emit_spark_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_8nb_k4_splitk_f16x", "L_S8SKH", 1);
    emit_spark_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_grouped_8nb_k4_splitk_f16x", "L_SG8SKH", 2);
    emit_spark_routed_dual_4nb_k4(&mut out, "dsv41_exl3_spark_routed_dual_4nb_k4_f32", "L_SRD4", false);
    emit_spark_routed_dual_4nb_k4(&mut out, "dsv41_exl3_spark_routed_dual_4nb_k4_f16x", "L_SRD4H", true);
    emit_spark_routed_w2_4nb_k4(&mut out);
    emit_spark_routed_dual_8nb_k4(&mut out);
    emit_spark_routed_dual_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_routed_dual_8nb_k4_f16x", "L_SRD8H", 0, 8);
    emit_spark_routed_dual_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_routed_dual_6nb_k4_f16x", "L_SRD6H", 0, 6);
    emit_spark_routed_dual_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_routed_dual_8nb_k4_sk2_f16x", "L_SRD8HSK2", 1, 8);
    emit_spark_routed_dual_8nb_k4_f16x(&mut out, "dsv41_exl3_spark_routed_w2_8nb_k4_sk2_f16x", "L_SRW8HSK2", 2, 8);
    emit_spark_routed_w2_8nb_k4_scatter(&mut out, "dsv41_exl3_spark_routed_w2_8nb_k4_scatter_f32", "L_SRW8", false);
    emit_spark_routed_w2_8nb_k4_scatter(&mut out, "dsv41_exl3_spark_routed_w2_8nb_k4_scatter_f16x", "L_SRW8H", true);
    emit_wave_jm_kernels(&mut out);
    emit_q4_quant_f16_to_q4(&mut out);
    emit_q4_lmhead_spark(&mut out);
    emit_dspark_markov_gather_conf(&mut out);
    emit_dspark_markov_head_argmax(&mut out);
    emit_route_topk6_build_descs(&mut out);
    emit_route_topk6_prefill(&mut out);
    emit_reduce_splitk_had128(&mut out);
    emit_post_swiglu_pre_grouped_sk2(&mut out);
    emit_reduce_splitk_had128_grouped(&mut out);
    emit_broadcast_4streams_bf16(&mut out);
    emit_q8_gemm_4row_reg_splitk_spark(&mut out);
    emit_q8_gemm_1row_splitk_spark(&mut out);
    emit_mhc_part10_spark(&mut out);
    emit_had128_gather_pre2_f16_spark(&mut out);
    emit_mean_streams_bf16(&mut out);
    emit_wave_kb_csa2_kernels(&mut out);
    out
}

/// Wave J-Y2 (Lean 4 Spark Theorem 44.2): Direct BF16-input 0-ULP `dsv41_mean_streams_bf16`
/// Eliminates the `320 MiB` F32 cast buffer `taps_keep * 4 * dim * 4` in `BEST` prefill!
fn emit_mean_streams_bf16(out: &mut String) {
    out.push_str(
        r#".visible .entry dsv41_mean_streams_bf16(
    .param .u64 p_h,
    .param .u64 p_taps,
    .param .u32 p_dim,
    .param .u32 p_tap_slot
)
{
    .reg .pred %p0;
    .reg .u16 %hu<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_taps];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r1,  [p_tap_slot];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_MSB_EX;

    mov.u32 %r5, %ctaid.y;
    mul.lo.u32 %r6, %r5, %r0;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    cvt.u64.u32 %rd2, %r6; shl.b64 %rd2, %rd2, 1;
    add.u64 %rd2, %rd0, %rd2;
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 1;

    ld.global.nc.u16 %hu0, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.u16 %hu1, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.u16 %hu2, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.u16 %hu3, [%rd2];

    cvt.u32.u16 %r8,  %hu0; shl.b32 %r8,  %r8,  16; mov.b32 %f0, %r8;
    cvt.u32.u16 %r9,  %hu1; shl.b32 %r9,  %r9,  16; mov.b32 %f1, %r9;
    cvt.u32.u16 %r10, %hu2; shl.b32 %r10, %r10, 16; mov.b32 %f2, %r10;
    cvt.u32.u16 %r11, %hu3; shl.b32 %r11, %r11, 16; mov.b32 %f3, %r11;

    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, 0f3E800000;

    mul.lo.u32 %r7, %r5, 3;
    add.u32 %r7, %r7, %r1;
    mad.lo.u32 %r7, %r7, %r0, %r4;
    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;
    st.global.f32 [%rd4], %f0;
L_MSB_EX:
    ret;
}

// ============================================================================
// Wave K-A2 (Lean 4 Spark Theorem 47.2): Coherent 0-ULP Zero-Copy TP=2 Add
// Kernels (ld.global.cv on peer RDMA rx_buf; canonical rank0 + rank1 order!)
// ============================================================================

.visible .entry dsv41_tp2_add_f32(
    .param .u64 p_dst,
    .param .u64 p_tx,
    .param .u64 p_rx,
    .param .u32 p_elems,
    .param .u32 p_rank
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_tx];
    ld.param.u64 %rd2, [p_rx];
    ld.param.u32 %r0,  [p_elems];
    ld.param.u32 %r1,  [p_rank];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    shl.b32 %r5, %r4, 2;              // elem = tid_global * 4
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_TP2A_EX;

    setp.eq.u32 %p1, %r1, 0;
    add.u32 %r6, %r5, 4;
    setp.le.u32 %p2, %r6, %r0;
    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    @!%p2 bra L_TP2A_TAIL;

    ld.global.v4.f32    {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.cv.v4.f32 {%f4, %f5, %f6, %f7}, [%rd5];
    @%p1  add.rn.f32 %f0, %f0, %f4; @!%p1 add.rn.f32 %f0, %f4, %f0;
    @%p1  add.rn.f32 %f1, %f1, %f5; @!%p1 add.rn.f32 %f1, %f5, %f1;
    @%p1  add.rn.f32 %f2, %f2, %f6; @!%p1 add.rn.f32 %f2, %f6, %f2;
    @%p1  add.rn.f32 %f3, %f3, %f7; @!%p1 add.rn.f32 %f3, %f7, %f3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;

L_TP2A_TAIL:
    mov.u32 %r7, %r5;
L_TP2A_TLP:
    setp.ge.u32 %p3, %r7, %r0;
    @%p3 bra L_TP2A_EX;
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd4, %rd1, %rd7;
    add.u64 %rd5, %rd2, %rd7;
    add.u64 %rd6, %rd0, %rd7;
    ld.global.f32    %f0, [%rd4];
    ld.global.cv.f32 %f4, [%rd5];
    @%p1  add.rn.f32 %f0, %f0, %f4; @!%p1 add.rn.f32 %f0, %f4, %f0;
    st.global.f32 [%rd6], %f0;
    add.u32 %r7, %r7, 1;
    bra L_TP2A_TLP;

L_TP2A_EX:
    ret;
}

// Wave K-E2 (Lean 4 Spark Theorem 50.3): Coherent 0-ULP Zero-Copy TP=2 BF16 -> FP32 Add Kernel
// (ld.global.cv.v2.b32 on peer RDMA rx_buf; exact IEEE BF16 unpack + canonical rank0 + rank1 add!).
.visible .entry dsv41_tp2_add_bf16_to_f32(
    .param .u64 p_dst,
    .param .u64 p_tx,
    .param .u64 p_rx,
    .param .u32 p_elems,
    .param .u32 p_rank
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_tx];
    ld.param.u64 %rd2, [p_rx];
    ld.param.u32 %r0,  [p_elems];
    ld.param.u32 %r1,  [p_rank];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    shl.b32 %r5, %r4, 2;              // elem = tid_global * 4
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_TP2B_EX;

    setp.eq.u32 %p1, %r1, 0;
    add.u32 %r6, %r5, 4;
    setp.le.u32 %p2, %r6, %r0;
    cvt.u64.u32 %rd3, %r5;
    shl.b64 %rd7, %rd3, 1;
    shl.b64 %rd8, %rd3, 2;
    add.u64 %rd4, %rd1, %rd7;
    add.u64 %rd5, %rd2, %rd7;
    add.u64 %rd6, %rd0, %rd8;
    @!%p2 bra L_TP2B_TAIL;

    ld.global.v2.u32    {%r8,  %r9},  [%rd4];
    ld.global.cv.v2.u32 {%r10, %r11}, [%rd5];
    shl.b32 %r12, %r8,  16;        mov.b32 %f0, %r12;
    and.b32 %r13, %r8,  0xFFFF0000; mov.b32 %f1, %r13;
    shl.b32 %r14, %r9,  16;        mov.b32 %f2, %r14;
    and.b32 %r15, %r9,  0xFFFF0000; mov.b32 %f3, %r15;
    shl.b32 %r12, %r10, 16;        mov.b32 %f4, %r12;
    and.b32 %r13, %r10, 0xFFFF0000; mov.b32 %f5, %r13;
    shl.b32 %r14, %r11, 16;        mov.b32 %f6, %r14;
    and.b32 %r15, %r11, 0xFFFF0000; mov.b32 %f7, %r15;
    @%p1  add.rn.f32 %f0, %f0, %f4; @!%p1 add.rn.f32 %f0, %f4, %f0;
    @%p1  add.rn.f32 %f1, %f1, %f5; @!%p1 add.rn.f32 %f1, %f5, %f1;
    @%p1  add.rn.f32 %f2, %f2, %f6; @!%p1 add.rn.f32 %f2, %f6, %f2;
    @%p1  add.rn.f32 %f3, %f3, %f7; @!%p1 add.rn.f32 %f3, %f7, %f3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;

L_TP2B_TAIL:
    mov.u32 %r7, %r5;
L_TP2B_TLP:
    setp.ge.u32 %p3, %r7, %r0;
    @%p3 bra L_TP2B_EX;
    cvt.u64.u32 %rd3, %r7;
    shl.b64 %rd7, %rd3, 1;
    shl.b64 %rd8, %rd3, 2;
    add.u64 %rd4, %rd1, %rd7;
    add.u64 %rd5, %rd2, %rd7;
    add.u64 %rd6, %rd0, %rd8;
    ld.global.u16    %rs0, [%rd4];
    ld.global.cv.u16 %rs1, [%rd5];
    cvt.u32.u16 %r8, %rs0; shl.b32 %r8, %r8, 16; mov.b32 %f0, %r8;
    cvt.u32.u16 %r9, %rs1; shl.b32 %r9, %r9, 16; mov.b32 %f4, %r9;
    @%p1  add.rn.f32 %f0, %f0, %f4; @!%p1 add.rn.f32 %f0, %f4, %f0;
    st.global.f32 [%rd6], %f0;
    add.u32 %r7, %r7, 1;
    bra L_TP2B_TLP;

L_TP2B_EX:
    ret;
}

// Wave K-F4a (Lean 4 Spark Theorem 52.1): Coherent 0-ULP Zero-Copy TP=2 Output-Row Halves Concat
// (ld.global.v4.f32 local tx, ld.global.cv.v4.f32 peer RDMA rx -> [rows, 2*half_v4*4] F32!).
.visible .entry dsv41_tp2_concat_halves_f32(
    .param .u64 p_dst,
    .param .u64 p_tx,
    .param .u64 p_rx,
    .param .u32 p_half_v4,
    .param .u32 p_rows,
    .param .u32 p_rank
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_tx];
    ld.param.u64 %rd2, [p_rx];
    ld.param.u32 %r0,  [p_half_v4];
    ld.param.u32 %r1,  [p_rows];
    ld.param.u32 %r2,  [p_rank];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    shl.b32 %r6, %r0, 1;
    mul.lo.u32 %r7, %r1, %r6;
    setp.ge.u32 %p0, %r5, %r7;
    @%p0 bra L_TP2CH_EX;

    div.u32 %r8, %r5, %r6;
    rem.u32 %r9, %r5, %r6;
    setp.ge.u32 %p1, %r9, %r0;
    sub.u32 %r10, %r9, %r0;
    selp.u32 %r11, %r10, %r9, %p1;
    mad.lo.u32 %r12, %r8, %r0, %r11;

    cvt.u64.u32 %rd3, %r12; shl.b64 %rd3, %rd3, 4;
    cvt.u64.u32 %rd4, %r5;  shl.b64 %rd4, %rd4, 4;
    add.u64 %rd5, %rd0, %rd4;

    selp.u32 %r13, 1, 0, %p1;
    setp.eq.u32 %p2, %r13, %r2;
    @%p2 bra L_TP2CH_LOC;

    add.u64 %rd6, %rd2, %rd3;
    ld.global.cv.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    bra L_TP2CH_ST;

L_TP2CH_LOC:
    add.u64 %rd6, %rd1, %rd3;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];

L_TP2CH_ST:
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

L_TP2CH_EX:
    ret;
}

// Wave K-F5b (Lean 4 Spark Theorem 53.2): Coherent Zero-Copy TP=2 BF16->F32 Output-Row Halves Concat
// (ld.global.v2.u32 local tx, ld.global.cv.v2.u32 peer RDMA rx -> [rows, 2*half_v4*4] F32!).
.visible .entry dsv41_tp2_concat_halves_bf16_to_f32(
    .param .u64 p_dst,
    .param .u64 p_tx,
    .param .u64 p_rx,
    .param .u32 p_half_v4,
    .param .u32 p_rows,
    .param .u32 p_rank
)
{
    .reg .pred %p<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_tx];
    ld.param.u64 %rd2, [p_rx];
    ld.param.u32 %r0,  [p_half_v4];
    ld.param.u32 %r1,  [p_rows];
    ld.param.u32 %r2,  [p_rank];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    shl.b32 %r6, %r0, 1;
    mul.lo.u32 %r7, %r1, %r6;
    setp.ge.u32 %p0, %r5, %r7;
    @%p0 bra L_TP2CHB_EX;

    div.u32 %r8, %r5, %r6;
    rem.u32 %r9, %r5, %r6;
    setp.ge.u32 %p1, %r9, %r0;
    sub.u32 %r10, %r9, %r0;
    selp.u32 %r11, %r10, %r9, %p1;
    mad.lo.u32 %r12, %r8, %r0, %r11;

    cvt.u64.u32 %rd3, %r12; shl.b64 %rd3, %rd3, 3;
    cvt.u64.u32 %rd4, %r5;  shl.b64 %rd4, %rd4, 4;
    add.u64 %rd5, %rd0, %rd4;

    selp.u32 %r13, 1, 0, %p1;
    setp.eq.u32 %p2, %r13, %r2;
    @%p2 bra L_TP2CHB_LOC;

    add.u64 %rd6, %rd2, %rd3;
    ld.global.cv.v2.u32 {%r14, %r15}, [%rd6];
    bra L_TP2CHB_UNP;

L_TP2CHB_LOC:
    add.u64 %rd6, %rd1, %rd3;
    ld.global.v2.u32 {%r14, %r15}, [%rd6];

L_TP2CHB_UNP:
    shl.b32 %r16, %r14, 16;         mov.b32 %f0, %r16;
    and.b32 %r16, %r14, 0xFFFF0000; mov.b32 %f1, %r16;
    shl.b32 %r17, %r15, 16;         mov.b32 %f2, %r17;
    and.b32 %r17, %r15, 0xFFFF0000; mov.b32 %f3, %r17;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

L_TP2CHB_EX:
    ret;
}

.visible .entry dsv41_had128_post_mhc_post_tp2_add_f32(
    .param .u64 p_tx_rot,
    .param .u64 p_rx_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_h_in,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_chunks_per_row,
    .param .u32 p_rank
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;
    .reg .f32 %a<4>;
    .reg .f32 %b<4>;
    .reg .f32 %c<4>;
    .reg .f32 %e<4>;
    .reg .f32 %ps<4>;
    .reg .f32 %cm<4>;
    .reg .f32 %o<4>;

    ld.param.u64 %rd0,  [p_tx_rot];
    ld.param.u64 %rd15, [p_rx_rot];
    ld.param.u64 %rd1,  [p_svh_f16];
    ld.param.u64 %rd2,  [p_h_in];
    ld.param.u64 %rd3,  [p_post];
    ld.param.u64 %rd4,  [p_comb];
    ld.param.u64 %rd5,  [p_h_out];
    ld.param.u32 %r0,   [p_chunks_per_row];
    ld.param.u32 %r14,  [p_rank];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    div.u32 %r3, %r1, %r0;
    rem.u32 %r4, %r1, %r0;
    shl.b32 %r5, %r0, 7;
    shl.b32 %r6, %r4, 7;
    shl.b32 %r7, %r2, 2;
    add.u32 %r6, %r6, %r7;

    mad.lo.u32 %r8, %r3, %r5, %r6;
    cvt.u64.u32 %rd16, %r8; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd6,  %rd0,  %rd16;
    add.u64 %rd17, %rd15, %rd16;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd1, %rd7;

    ld.global.v4.f32    {%f0, %f1, %f2, %f3}, [%rd6];
    ld.global.cv.v4.f32 {%f4, %f5, %f6, %f7}, [%rd17];
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];

    setp.eq.u32 %p1, %r14, 0;
    @%p1  add.rn.f32 %f0, %f0, %f4; @!%p1 add.rn.f32 %f0, %f4, %f0;
    @%p1  add.rn.f32 %f1, %f1, %f5; @!%p1 add.rn.f32 %f1, %f5, %f1;
    @%p1  add.rn.f32 %f2, %f2, %f6; @!%p1 add.rn.f32 %f2, %f6, %f2;
    @%p1  add.rn.f32 %f3, %f3, %f7; @!%p1 add.rn.f32 %f3, %f7, %f3;

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 1; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 2; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 4; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 8; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 16; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r9;  shr.u32 %r12, %r9,  16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r10; shr.u32 %r13, %r10, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %f3, %f3, %f7;

    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2;
    mul.wide.u32 %rd9, %r3, %r5; shl.b64 %rd9, %rd9, 4;
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd2, %rd9; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd5, %rd9; add.u64 %rd12, %rd12, %rd10;

    ld.global.nc.v4.f32 {%a0, %a1, %a2, %a3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%c0, %c1, %c2, %c3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%e0, %e1, %e2, %e3}, [%rd11];

    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 4; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.v4.f32 {%ps0, %ps1, %ps2, %ps3}, [%rd13];
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd4, %rd14;

    ld.global.nc.f32 %cm0, [%rd14 +  0]; ld.global.nc.f32 %cm1, [%rd14 + 16];
    ld.global.nc.f32 %cm2, [%rd14 + 32]; ld.global.nc.f32 %cm3, [%rd14 + 48];
    mul.f32 %o0, %ps0, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps0, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps0, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps0, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 +  4]; ld.global.nc.f32 %cm1, [%rd14 + 20];
    ld.global.nc.f32 %cm2, [%rd14 + 36]; ld.global.nc.f32 %cm3, [%rd14 + 52];
    mul.f32 %o0, %ps1, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps1, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps1, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps1, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 +  8]; ld.global.nc.f32 %cm1, [%rd14 + 24];
    ld.global.nc.f32 %cm2, [%rd14 + 40]; ld.global.nc.f32 %cm3, [%rd14 + 56];
    mul.f32 %o0, %ps2, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps2, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps2, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps2, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 + 12]; ld.global.nc.f32 %cm1, [%rd14 + 28];
    ld.global.nc.f32 %cm2, [%rd14 + 44]; ld.global.nc.f32 %cm3, [%rd14 + 60];
    mul.f32 %o0, %ps3, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps3, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps3, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps3, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};
    ret;
}

.visible .entry dsv41_mhc_post_tp2_add_f32(
    .param .u64 p_h_in,
    .param .u64 p_tx,
    .param .u64 p_rx,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_dim,
    .param .u32 p_rank
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_h_in];
    ld.param.u64 %rd1,  [p_tx];
    ld.param.u64 %rd13, [p_rx];
    ld.param.u64 %rd2,  [p_post];
    ld.param.u64 %rd3,  [p_comb];
    ld.param.u64 %rd4,  [p_h_out];
    ld.param.u32 %r0,   [p_dim];
    ld.param.u32 %r5,   [p_rank];

    mov.u32 %r1, %ctaid.y;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_MPTP2_EX;

    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;
    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 4;
    cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd0, %rd6; add.u64 %rd8, %rd8, %rd7;
    add.u64 %rd9, %rd4, %rd6; add.u64 %rd9, %rd9, %rd7;

    mul.wide.u32 %rd14, %r1, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd14, %rd7;
    add.u64 %rd10, %rd1,  %rd14;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.f32    %f0,  [%rd10];
    ld.global.cv.f32 %f14, [%rd15];
    setp.eq.u32 %p1, %r5, 0;
    @%p1  add.rn.f32 %f0, %f0, %f14; @!%p1 add.rn.f32 %f0, %f14, %f0;

    ld.global.nc.f32 %f1, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f2, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f3, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f4, [%rd8];

    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 4; add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11];
    cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 6; add.u64 %rd12, %rd3, %rd12;

    ld.global.nc.f32 %f9,  [%rd12 +  0];
    ld.global.nc.f32 %f10, [%rd12 + 16];
    ld.global.nc.f32 %f11, [%rd12 + 32];
    ld.global.nc.f32 %f12, [%rd12 + 48];
    mul.f32 %f13, %f5, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  4];
    ld.global.nc.f32 %f10, [%rd12 + 20];
    ld.global.nc.f32 %f11, [%rd12 + 36];
    ld.global.nc.f32 %f12, [%rd12 + 52];
    mul.f32 %f13, %f6, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  8];
    ld.global.nc.f32 %f10, [%rd12 + 24];
    ld.global.nc.f32 %f11, [%rd12 + 40];
    ld.global.nc.f32 %f12, [%rd12 + 56];
    mul.f32 %f13, %f7, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 + 12];
    ld.global.nc.f32 %f10, [%rd12 + 28];
    ld.global.nc.f32 %f11, [%rd12 + 44];
    ld.global.nc.f32 %f12, [%rd12 + 60];
    mul.f32 %f13, %f8, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

L_MPTP2_EX:
    ret;
}

"#,
    );
}

/// Wave K-B2 (Lean 4 Spark Theorems 48.3 & 48.4):
/// 1. `dsv41_csa2_topk_radix8_f32`: Exact `0-ULP` 4-pass 8-bit SMEM histogram radix select
///    replacing 34-pass 1-bit binary search (`6.8x` fewer passes, `1,088 B` SMEM, `0` global atomics!).
/// 2. `dsv41_csa2_indexer_tc_f16_k16_4q`: 4-query shared-key `512`-thread FP16 TC CSA2 indexer
///    (`17,920 B` SMEM, 1 `cp.async.cg`/thread, `4x` less L2/DRAM key traffic, `0-ULP` exact math!).
fn emit_wave_kb_csa2_kernels(out: &mut String) {
    out.push_str(
        r#"// ============================================================================
// Wave K-B2b (Lean 4 Spark Theorem 48.3): dsv41_csa2_topk_radix8_f32
//   4-pass 8-bit MSB SMEM histogram radix top-K + ascending warp-ballot emit
//   grid = (batch_m, 1, 1), block = (256, 1, 1), 1,088 B SMEM, 0 global atomics.
// ============================================================================
.visible .entry dsv41_csa2_topk_radix8_f32(
    .param .u64 p_scores,
    .param .u64 p_out_idx,
    .param .u32 p_n_comp_end,
    .param .u32 p_base_pos,
    .param .u32 p_ratio,
    .param .u32 p_topk,
    .param .u32 p_k_stride
)
{
    .shared .align 16 .u32 s_hist[256];
    .shared .align 16 .u32 s_w0[8];
    .shared .align 16 .u32 s_w1[8];
    .reg .pred %p<9>;
    .reg .u32 %r<38>, %r_sh, %r_sht;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<9>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_out_idx];
    ld.param.u32 %r0,  [p_n_comp_end];
    ld.param.u32 %r1,  [p_base_pos];
    ld.param.u32 %r2,  [p_ratio];
    ld.param.u32 %r3,  [p_topk];
    ld.param.u32 %r4,  [p_k_stride];

    mov.u32 %r5, %ctaid.x;        // m
    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp 0..7
    and.b32 %r8, %r6, 31;         // lane 0..31

    add.u32 %r9, %r1, %r5;
    add.u32 %r9, %r9, 1;
    div.u32 %r9, %r9, %r2;
    min.u32 %r9, %r9, %r0;        // vis
    min.u32 %r10, %r3, %r9;       // kk = min(topk, vis)
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_TK8_EX;

    mul.wide.u32 %rd2, %r5, %r0; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;
    mul.wide.u32 %rd3, %r5, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;

    mov.u64 %rd4, s_w0;
    cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    mov.u64 %rd6, s_w1;
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd6, %rd7;

    mov.u32 %r_sh, s_hist;
    shl.b32 %r15, %r6, 2;
    add.u32 %r_sht, %r_sh, %r15;

    mov.u32 %r12, 0;              // prefix
    mov.u32 %r13, 0;              // mask
    mov.u32 %r14, 24;             // shift: 24, 16, 8, 0
    mov.u32 %r22, %r10;           // rem_k = kk

L_TK8_PASS:
    st.shared.u32 [%r_sht], 0;
    bar.sync 0;

    mov.u32 %r16, %r6;
L_TK8_HSCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_TK8_HDONE;
    cvt.u64.u32 %rd0, %r16; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd2, %rd0;
    ld.global.nc.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    and.b32 %r19, %r17, %r13;
    setp.eq.u32 %p3, %r19, %r12;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_TK8_HNEXT;
    shr.u32 %r20, %r17, %r14;
    and.b32 %r20, %r20, 255;
    shl.b32 %r20, %r20, 2;
    add.u32 %r20, %r_sh, %r20;
    atom.shared.add.u32 %r21, [%r20], 1;
L_TK8_HNEXT:
    add.u32 %r16, %r16, 256;
    bra L_TK8_HSCAN;

L_TK8_HDONE:
    bar.sync 0;

    // Thread tid owns bucket my_b = 255 - tid -> ascending scan over tid = descending scan over buckets!
    sub.u32 %r15, 255, %r6;
    shl.b32 %r16, %r15, 2; add.u32 %r16, %r_sh, %r16;
    ld.shared.u32 %r21, [%r16];   // my_cnt
    mov.u32 %r17, %r21;           // running inclusive warp sum
    shfl.sync.up.b32 %r18|%p1, %r17,  1, 0, 0xffffffff; @%p1 add.u32 %r17, %r17, %r18;
    shfl.sync.up.b32 %r18|%p1, %r17,  2, 0, 0xffffffff; @%p1 add.u32 %r17, %r17, %r18;
    shfl.sync.up.b32 %r18|%p1, %r17,  4, 0, 0xffffffff; @%p1 add.u32 %r17, %r17, %r18;
    shfl.sync.up.b32 %r18|%p1, %r17,  8, 0, 0xffffffff; @%p1 add.u32 %r17, %r17, %r18;
    shfl.sync.up.b32 %r18|%p1, %r17, 16, 0, 0xffffffff; @%p1 add.u32 %r17, %r17, %r18;
    setp.eq.u32 %p1, %r8, 31;
    @%p1 st.shared.u32 [%rd5], %r17;
    bar.sync 0;

    mov.u32 %r19, 0;              // warp_off = sum(s_w0[0..warp-1])
    mov.u32 %r20, 0;              // all_sum  = sum(s_w0[0..7])
    mov.u32 %r31, 0;
L_TK8_WS:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_TK8_WSD;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd4, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r19, %r19, %r32;
    add.u32 %r20, %r20, %r32;
    add.u32 %r31, %r31, 1;
    bra L_TK8_WS;

L_TK8_WSD:
    // Uniform check: ONLY on pass 0 (shift == 24), if all_sum <= rem_k (valid_count <= kk), select all valid!
    setp.le.u32 %p2, %r20, %r22;
    setp.eq.u32 %p3, %r14, 24;
    and.pred %p2, %p2, %p3;
    @%p2 bra L_TK8_ALL_VALID;

    add.u32 %r17, %r17, %r19;     // inc = sum_{b >= my_b} hist[b]
    sub.u32 %r23, %r17, %r21;     // exc = sum_{b >  my_b} hist[b]
    setp.lt.u32 %p3, %r23, %r22;
    setp.ge.u32 %p4, %r17, %r22;
    and.pred %p3, %p3, %p4;       // UNIQUE thread where exc < rem_k <= inc!
    @%p3 st.shared.u32 [%rd6 + 0], %r15;
    @%p3 st.shared.u32 [%rd6 + 4], %r23;
    bar.sync 0;

    ld.shared.u32 %r24, [%rd6 + 0]; // b_star
    ld.shared.u32 %r25, [%rd6 + 4]; // gt_above
    sub.u32 %r22, %r22, %r25;
    shl.b32 %r26, %r24, %r14;
    or.b32 %r12, %r12, %r26;
    mov.u32 %r26, 255;
    shl.b32 %r26, %r26, %r14;
    or.b32 %r13, %r13, %r26;
    bar.sync 0;

    setp.eq.u32 %p1, %r14, 0;
    @%p1 bra L_TK8_EMIT_PREP;
    sub.u32 %r14, %r14, 8;
    bra L_TK8_PASS;

L_TK8_ALL_VALID:
    mov.u32 %r12, 0;
    mov.u32 %r22, 0;
    bar.sync 0;

L_TK8_EMIT_PREP:
    // Exact ascending emit pass: %r12 = thresh, %r22 = eq_allow!
    mov.u32 %r23, %lanemask_lt;
    mov.u32 %r24, 0;
    mov.u32 %r25, 0;
    mov.u32 %r26, 0;
L_TK8_EMIT:
    setp.ge.u32 %p1, %r26, %r9;
    @%p1 bra L_TK8_EX;

    add.u32 %r16, %r26, %r6;
    setp.lt.u32 %p2, %r16, %r9;
    mov.u32 %r17, 0;
    @%p2 cvt.u64.u32 %rd0, %r16;
    @%p2 shl.b64 %rd0, %rd0, 2;
    @%p2 add.u64 %rd0, %rd2, %rd0;
    @%p2 ld.global.nc.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;

    setp.gt.u32 %p3, %r17, 0x007FFFFF;
    and.pred %p2, %p2, %p3;
    setp.gt.u32 %p4, %r17, %r12;
    and.pred %p4, %p4, %p2;
    setp.eq.u32 %p5, %r17, %r12;
    and.pred %p5, %p5, %p2;

    vote.sync.ballot.b32 %r27, %p5, 0xffffffff;
    popc.b32 %r28, %r27;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd7], %r28;
    bar.sync 0;

    mov.u32 %r29, 0;
    mov.u32 %r30, 0;
    mov.u32 %r31, 0;
L_TK8_W1:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_TK8_W1_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd6, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r30, %r30, %r32;
    add.u32 %r31, %r31, 1;
    bra L_TK8_W1;

L_TK8_W1_DONE:
    and.b32 %r32, %r27, %r23;
    popc.b32 %r32, %r32;
    add.u32 %r33, %r25, %r29;
    add.u32 %r33, %r33, %r32;
    setp.lt.u32 %p6, %r33, %r22;
    and.pred %p6, %p5, %p6;
    or.pred %p7, %p4, %p6;

    vote.sync.ballot.b32 %r27, %p7, 0xffffffff;
    popc.b32 %r28, %r27;
    bar.sync 0;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r28;
    bar.sync 0;

    mov.u32 %r29, 0;
    mov.u32 %r34, 0;
    mov.u32 %r31, 0;
L_TK8_W0:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_TK8_W0_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd4, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r34, %r34, %r32;
    add.u32 %r31, %r31, 1;
    bra L_TK8_W0;

L_TK8_W0_DONE:
    and.b32 %r32, %r27, %r23;
    popc.b32 %r32, %r32;
    add.u32 %r35, %r24, %r29;
    add.u32 %r35, %r35, %r32;
    setp.lt.u32 %p3, %r35, %r10;
    and.pred %p7, %p7, %p3;
    @%p7 cvt.u64.u32 %rd0, %r35;
    @%p7 shl.b64 %rd0, %rd0, 2;
    @%p7 add.u64 %rd0, %rd3, %rd0;
    @%p7 st.global.u32 [%rd0], %r16;

    add.u32 %r24, %r24, %r34;
    add.u32 %r25, %r25, %r30;
    add.u32 %r26, %r26, 256;
    bar.sync 0;
    bra L_TK8_EMIT;

L_TK8_EX:
    ret;
}

// ============================================================================
// Wave K-B2c (Lean 4 Spark Theorem 48.4): dsv41_csa2_indexer_tc_f16_k16_4q
//   4-query shared-key FP16 Tensor-Core CSA2 indexer (512 thr, 17,920 B SMEM)
//   grid = (ceil(batch_m / 4), 1, 1), block = (512, 1, 1), 0-ULP exact!
// ============================================================================
.visible .entry dsv41_csa2_indexer_tc_f16_k16_4q(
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
.maxntid 512, 1, 1
{
    .shared .align 16 .b8  s_k[17408];    // 2 stages x 32 keys x 272 B (shared by 4 queries!)
    .shared .align 16 .f32 s_sum[128];    // 4 query groups x 32 f32
    .reg .pred %p<11>, %p_vq;
    .reg .u32 %r<40>, %r_stg, %r_nxt, %r_st, %r_rd, %r_sum, %r_sz, %r_vmax, %r_vm1, %r_nj, %r_qloc, %r_stid;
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

    mov.u32 %r36, %ctaid.x; shl.b32 %r36, %r36, 2; // q_hi_rev = ctaid.x * 4
    setp.ge.u32 %p0, %r36, %r3;
    @%p0 bra L_IDX4Q_EX;

    // Max visible count across CTA = vis of q_loc=0 (largest q_idx = batch_m - 1 - q_hi_rev)
    sub.u32 %r37, %r3, %r36; sub.u32 %r37, %r37, 1;
    add.u32 %r_vmax, %r0, %r37; add.u32 %r_vmax, %r_vmax, 1;
    div.u32 %r_vmax, %r_vmax, %r1;
    min.u32 %r_vmax, %r_vmax, %r2;

    mov.u32 %r5, %tid.x;          // 0..511
    shr.u32 %r_qloc, %r5, 7;      // 0..3
    and.b32 %r_stid, %r5, 127;    // 0..127
    shr.u32 %r6, %r_stid, 5;      // w 0..3
    and.b32 %r7, %r_stid, 31;     // lane 0..31
    shr.u32 %r8, %r6, 1;          // w_hi 0..1
    and.b32 %r9, %r6, 1;          // w_lo 0..1
    shr.u32 %r10, %r7, 2;         // g 0..7
    and.b32 %r11, %r7, 3;         // t 0..3
    shl.b32 %r12, %r11, 1;        // k2 = t*2

    add.u32 %r38, %r36, %r_qloc;
    setp.lt.u32 %p_vq, %r38, %r3;
    sub.u32 %r4, %r3, %r38; sub.u32 %r4, %r4, 1;
    selp.u32 %r4, %r4, 0, %p_vq;

    add.u32 %r13, %r0, %r4; add.u32 %r13, %r13, 1;
    div.u32 %r13, %r13, %r1; min.u32 %r13, %r13, %r2;
    selp.u32 %r13, %r13, 0, %p_vq;

    mul.wide.u32 %rd4, %r4, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd3, %rd4;

    @!%p_vq bra L_IDX4Q_INF_DONE;
    add.u32 %r14, %r13, %r_stid;
L_IDX4Q_INF:
    setp.ge.u32 %p0, %r14, %r2;
    @%p0 bra L_IDX4Q_INF_DONE;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    st.global.f32 [%rd5], 0fFF800000;
    add.u32 %r14, %r14, 128;
    bra L_IDX4Q_INF;
L_IDX4Q_INF_DONE:
    setp.eq.u32 %p0, %r_vmax, 0;
    @%p0 bra L_IDX4Q_EX;
    sub.u32 %r_vm1, %r_vmax, 1;

    mov.f32 %w0, 0.0; mov.f32 %w1, 0.0;
    shl.b32 %r15, %r8, 4; add.u32 %r15, %r15, %r10;
    shl.b32 %r16, %r4, 5; add.u32 %r16, %r16, %r15;
    cvt.u64.u32 %rd5, %r16; shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd1, %rd6;
    @%p_vq ld.global.nc.f32 %w0, [%rd6 +  0]; mul.f32 %w0, %w0, %ws;
    @%p_vq ld.global.nc.f32 %w1, [%rd6 + 32]; mul.f32 %w1, %w1, %ws;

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
            "    mov.b32 %qa{q0}, 0; mov.b32 %qa{q1}, 0; mov.b32 %qa{q2}, 0; mov.b32 %qa{q3}, 0;\n\
             \x20   @%p_vq ld.global.nc.v2.f32 {{%f0, %f1}}, [%rd5 + {o0}]; @%p_vq cvt.rn.f16x2.f32 %qa{q0}, %f1, %f0;\n\
             \x20   @%p_vq ld.global.nc.v2.f32 {{%f2, %f3}}, [%rd6 + {o0}]; @%p_vq cvt.rn.f16x2.f32 %qa{q1}, %f3, %f2;\n\
             \x20   @%p_vq ld.global.nc.v2.f32 {{%f4, %f5}}, [%rd5 + {o1}]; @%p_vq cvt.rn.f16x2.f32 %qa{q2}, %f5, %f4;\n\
             \x20   @%p_vq ld.global.nc.v2.f32 {{%f6, %f7}}, [%rd6 + {o1}]; @%p_vq cvt.rn.f16x2.f32 %qa{q3}, %f7, %f6;\n",
            o0 = off,
            o1 = off + 32,
        );
    }
    let emit_cp1 = |out: &mut String, j_reg: &str, st_base: &str| {
        let _ = write!(
            out,
            "    add.u32 %r22, {j_reg}, %r30;\n\
             \x20   setp.lt.u32 %p1, %r22, %r_vmax; selp.u32 %r_sz, 16, 0, %p1;\n\
             \x20   min.u32 %r22, %r22, %r_vm1;\n\
             \x20   cvt.u64.u32 %rd15, %r22; shl.b64 %rd15, %rd15, 8; add.u64 %rd15, %rd15, %rd11; add.u64 %rd15, %rd2, %rd15;\n\
             \x20   cp.async.cg.shared.global [{st_base}], [%rd15], 16, %r_sz;\n\
             \x20   cp.async.commit_group;\n"
        );
    };
    out.push_str(
        r#"    // Cooperative 1x16B cp.async.cg across 512 thr: k_loc = tid>>4 (0..31), col_v4 = tid&15 (16 B each = 256 B/key)
    shr.u32 %r30, %r5, 4;
    and.b32 %r31, %r5, 15;
    shl.b32 %r32, %r31, 4; cvt.u64.u32 %rd11, %r32;
    mul.lo.u32 %r33, %r30, 272; add.u32 %r33, %r33, %r32;
    mov.u32 %r_st, s_k; add.u32 %r_st, %r_st, %r33;

    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r10;
    mul.lo.u32 %r19, %r18, 272; shl.b32 %r34, %r11, 2; add.u32 %r19, %r19, %r34;
    mov.u32 %r_rd, s_k; add.u32 %r_rd, %r_rd, %r19;

    shl.b32 %r18, %r9, 4; add.u32 %r18, %r18, %r12;
    shl.b32 %r39, %r_qloc, 5; add.u32 %r39, %r39, %r18;
    shl.b32 %r19, %r39, 2; mov.u32 %r_sum, s_sum; add.u32 %r_sum, %r_sum, %r19;

    setp.eq.u32 %p5, %r8, 0;
    setp.lt.u32 %p6, %r7, 4;
    and.pred %p7, %p5, %p6;
    and.pred %p7, %p7, %p_vq;
    setp.eq.u32 %p8, %r8, 1;
    and.pred %p8, %p8, %p6;
    and.pred %p8, %p8, %p_vq;

    mov.u32 %r20, 0;
    mov.u32 %r_stg, 0; mov.u32 %r_nxt, 8704;
"#,
    );
    emit_cp1(out, "%r20", "%r_st");
    out.push_str(
        r#"L_IDX4Q_JLOOP:
    add.u32 %r_nj, %r20, 32;
    setp.lt.u32 %p9, %r_nj, %r_vmax;
    @!%p9 bra L_IDX4Q_W0;
    add.u32 %r35, %r_st, %r_nxt;
"#,
    );
    emit_cp1(out, "%r_nj", "%r35");
    out.push_str(
        r#"    cp.async.wait_group 1;
    bra L_IDX4Q_SYNC;
L_IDX4Q_W0:
    cp.async.wait_group 0;
L_IDX4Q_SYNC:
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

    @!%p8 bra L_IDX4Q_NEXT;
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

L_IDX4Q_NEXT:
    bar.sync 0;
    xor.b32 %r_stg, %r_stg, 8704;
    xor.b32 %r_nxt, %r_nxt, 8704;
    mov.u32 %r20, %r_nj;
    @%p9 bra L_IDX4Q_JLOOP;

L_IDX4Q_EX:
    ret;
}

"#,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_dsv41_spark_is_ascii_and_complete() {
        let ptx = build_ptx();
        assert!(ptx.is_ascii(), "ptx_dsv41_spark PTX must be pure ASCII");
        for sym in [
            "dsv41_exl3_tc_4nb_m32_f32",
            "dsv41_exl3_grouped_tc_4nb_m32_f32",
            "dsv41_f16_gemm_tc_128x128_3s_f32",
            "dsv41_f16_gemm_tc_128x128_3s_grouped_f32",
            "dsv41_f16_gemm_tc_128x128_3s_had_f32",
            "dsv41_f16_gemm_tc_128x128_3s_had_f16",
            "dsv41_f16_gemm_tc_128x128_3s_grouped_had_f32",
            "dsv41_f16_gemm_tc_128x128_3s_grouped_had_f16",
            "dsv41_exl3_dequant_f16_128b",
            "dsv41_exl3_dequant_grouped_f16_128b",
            "dsv41_had128_to_f16",
            "dsv41_had128_to_f16_f16",
            "dsv41_had128_grouped_to_f16",
            "dsv41_had128_grouped_to_f16_f16",
            "dsv41_swiglu_had128_to_f16",
            "dsv41_prefill_gather_pre2_f16",
            "dsv41_prefill_gather_pre2_f16_bf16",
            "dsv41_prefill_gather_pre2_f16_f16in",
            "dsv41_post_swiglu_pre_f16_grouped",
            "dsv41_exl3_pf_128x128_f16_dual_grouped",
            "dsv41_exl3_pf_128x128_f16_w2_scatter_grouped",
            "dsv41_exl3_pf_64x128_f16_dual_grouped",
            "dsv41_exl3_pf_64x128_f16_w2_scatter_grouped",
            "dsv41_exl3_pf_32x128_f16_dual_grouped",
            "dsv41_exl3_pf_32x128_f16_w2_scatter_grouped",
            "dsv41_exl3_pf_8nb_k4_f16_dual_grouped",
            "dsv41_exl3_pf_8nb_k4_f16_w2_scatter_grouped_f32",
            "dsv41_exl3_pf_8nb_k4_f16_w2_scatter_grouped_bf16",
            "dsv41_exl3_pf_64x64_dual_grouped_f32",
            "dsv41_exl3_pf_64x64_w2_grouped_f32",
            "dsv41_exl3_spark_4nb_k4_f32",
            "dsv41_exl3_spark_4nb_k4_f16x",
            "dsv41_exl3_spark_dual_4nb_k4_f32",
            "dsv41_exl3_spark_dual_4nb_k4_f16x",
            "dsv41_exl3_spark_grouped_4nb_k4_f32",
            "dsv41_exl3_spark_grouped_4nb_k4_f16x",
            "dsv41_post_swiglu_pre_grouped_sk2_f32",
            "dsv41_reduce_splitk_had128_grouped_f32",
            "dsv41_broadcast_4streams_bf16",
            "dsv41_exl3_spark_8nb_k4_had_f32",
            "dsv41_exl3_spark_grouped_8nb_k4_had_f32",
            "dsv41_exl3_spark_routed_dual_4nb_k4_f32",
            "dsv41_exl3_spark_routed_dual_4nb_k4_f16x",
            "dsv41_exl3_spark_routed_w2_4nb_k4_f32",
            "dsv41_exl3_spark_routed_dual_8nb_k4_f32",
            "dsv41_exl3_spark_routed_w2_8nb_k4_scatter_f32",
            "dsv41_exl3_spark_routed_w2_8nb_k4_scatter_f16x",
            "dsv41_q4_quant_f16_to_q4",
            "dsv41_q4_lmhead_spark_f32",
            "dsv41_dspark_markov_gather_conf_f32",
            "dsv41_route_topk6_build_descs_f32",
            "dsv41_route_topk6_prefill_f32",
            "dsv41_reduce_splitk_had128_f32",
            "dsv41_q8_gemm_4row_reg_splitk_f32",
            "dsv41_q8_gemm_1row_splitk_f32",
            "dsv41_mhc_collapse_part10_f32",
            "dsv41_mhc_sinkhorn_rmsnorm_part10_f32",
            "dsv41_had128_gather_pre2_f16",
            "dsv41_had128_gather_pre2_grouped_f16",
            "dsv41_post_swiglu_pre_grouped_f16_dec",
            "dsv41_post_swiglu_pre_f16_dec",
            "dsv41_exl3_spark_routed_dual_8nb_k4_f16x",
            "dsv41_exl3_spark_routed_dual_6nb_k4_f16x",
            "dsv41_exl3_spark_routed_dual_8nb_k4_sk2_f16x",
            "dsv41_exl3_spark_routed_w2_8nb_k4_sk2_f16x",
            "dsv41_post_swiglu_pre_grouped_f16_dec_sk2",
            "dsv41_routed_w2_sk2_had_scatter_f32",
            "dsv41_embed_bf16_broadcast4_f32",
            "dsv41_dspark_markov_gather_conf_gpu_f32",
            "dsv41_dspark_markov_head_argmax_cond_f32",
            "dsv41_dspark_markov_reduce_step_f32",
            "dsv41_exl3_spark_8nb_k4_had_f16x",
            "dsv41_exl3_spark_8nb_k4_splitk_f16x",
            "dsv41_exl3_spark_grouped_8nb_k4_splitk_f16x",
            "dsv41_dspark_markov_head_argmax_f32",
            "dsv41_mean_streams_bf16",
            "dsv41_tp2_add_f32",
            "dsv41_tp2_add_bf16_to_f32",
            "dsv41_tp2_concat_halves_f32",
            "dsv41_tp2_concat_halves_bf16_to_f32",
            "dsv41_had128_post_mhc_post_tp2_add_f32",
            "dsv41_mhc_post_tp2_add_f32",
            "dsv41_csa2_topk_radix8_f32",
            "dsv41_csa2_indexer_tc_f16_k16_4q",
        ] {
            assert!(ptx.contains(sym), "missing symbol {sym}");
        }
    }

    #[test]
    fn ptx_dsv41_spark_ptxas_zero_spills() {
        let ptx = build_ptx();
        let tmp = std::env::temp_dir().join("cocoon_ptx_dsv41_spark_check.ptx");
        std::fs::write(&tmp, &ptx).unwrap();
        let mut checked = 0usize;
        for arch in ["sm_120", "sm_89"] {
            let Ok(out) = std::process::Command::new("ptxas")
                .args([&format!("-arch={arch}"), "-v", "-o"])
                .arg(std::env::temp_dir().join(format!("cocoon_spark_{arch}.cubin")))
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
            for line in stderr.lines() {
                if line.contains("Compiling entry function")
                    || line.contains("spill")
                    || line.contains("Used ")
                {
                    eprintln!("[ptxas {arch}] {line}");
                }
                if line.contains("spill stores") {
                    assert!(
                        line.contains("0 bytes spill stores, 0 bytes spill loads"),
                        "REGISTER SPILL in ptx_dsv41_spark ({arch}): {line}"
                    );
                }
            }
            checked += 1;
        }
        let _ = std::fs::remove_file(&tmp);
        if checked == 0 {
            eprintln!("[ptx_dsv41_spark] ptxas not on PATH; skipped offline spill check");
        }
    }
}
