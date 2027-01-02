//! Wave-3 Native Blackwell `sm_120a` Coalesced 128-bit `v4.u32` Hardware Block-Scaled
//! Tensor Core Suite (`ptx_dsv41_sm120.rs`) for `DeepSeek-V4.1-Flash-1214` on
//! `RTX PRO 6000 Blackwell` / `RTX 50-series` (`cc == 12.0`).
//!
//! Hardware formats verified directly on `sm_120` silicon (formalized in `proofs/Dsv41PcieRoofline.lean`
//! Theorems 18 & 19):
//! - **FP8 `32x32 UE8M0` x FP8 `1x32 UE8M0`**:
//!   `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
//!   with 128-bit `v4.u32` coalesced `K=64` loads (`64 B` cache lines, 100% DRAM sector efficiency),
//!   4x4 in-register warp-quad transpose, and 16-bit paired UE8M0 scale loads (`{0,0}`, `{1,0}`).
//! - **MXFP4 `E2M1 1x32 UE8M0` x FP8 `E4M3 1x32 UE8M0`**:
//!   `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`
//!   with 128-bit `v4.u32` coalesced `K=128` loads (`64 B` = 128 MXFP4 nibbles = 4 `k32` MMAs in ONE load!),
//!   32-bit 4x-packed UE8M0 scale loads (`{0,0}`, `{1,0}`, `{2,0}`, `{3,0}`), fused Gate+Up (`w1+w3`)
//!   single-pass `K=128` MoE kernel (1x activation read, 0 SMEM pointer reloads), and 4-warp parallel reduction!
//! - `.e2m1` nibbles occupy bits `[5:2]` of each 8-bit container (`nibble << 2`), unpacked in 6 ALU ops.
//! - Strictly `sm_120a` ONLY (`cc_major == 12 && cc_minor == 0`); Hopper `sm_90` never loads this module.
//! - Guaranteed `0-ULP` bit-identity across `BM = 8 / 32 / 64` and `EP = 1 / 2 / 4 / 8`.

use std::fmt::Write;

pub fn build_dsv41_sm120_ptx() -> String {
    let mut s = String::with_capacity(220 * 1024);
    s.push_str(".version 8.7\n.target sm_120a\n.address_size 64\n\n");

    for bm in [8usize, 32, 64] {
        emit_sm120_fp8_gemm(&mut s, bm);
    }
    emit_sm120_fp8_gemm_bm128_8w(&mut s);
    for bm in [64usize, 128] {
        emit_sm120_fp8_gemm_bn32(&mut s, bm);
    }
    for bm in [8usize, 32] {
        emit_sm120_fp8_dual_gemm(&mut s, bm);
    }
    for bm in [8usize, 32, 64] {
        emit_sm120_fp8_wo_a(&mut s, bm, false);
    }
    for bm in [8usize, 32] {
        emit_sm120_fp8_wo_a(&mut s, bm, true);
    }
    emit_sm120_mxfp4_gemm(&mut s);
    for bm in [8usize, 32] {
        emit_sm120_mxfp4_moe_gu(&mut s, bm);
        emit_sm120_mxfp4_moe_down(&mut s, bm);
    }
    emit_sm120_mxfp4_moe_gu_bm8_8w(&mut s);
    emit_sm120_mxfp4_moe_gu_bm32_8w(&mut s);
    emit_sm120_mxfp4_moe_gu_bm32_8w_fused(&mut s);
    emit_sm120_mxfp4_moe_gu_bm64_8w(&mut s);
    emit_sm120_mxfp4_moe_down_bm32_8w(&mut s);
    for bm in [32usize, 64] {
        emit_sm120_mxfp4_moe_down_bn32_8w(&mut s, bm);
    }
    s
}

/// In-register 4x4 warp-quad transpose across lanes `t = lane & 3 in 0..3`:
/// Input: lane `t` holds `v0..3 = u[4*t .. 4*t+3]` (`64` contiguous bytes).
/// Output: lane `t` holds `m0_lo = u[t]`, `m0_hi = u[4+t]`, `m1_lo = u[8+t]`, `m1_hi = u[12+t]`.
fn emit_quad_transpose_4x4(
    s: &mut String,
    v0: &str,
    v1: &str,
    v2: &str,
    v3: &str,
    m0_lo: &str,
    m0_hi: &str,
    m1_lo: &str,
    m1_hi: &str,
) {
    let _ = writeln!(
        s,
        "    selp.b32 %qt0, {v0}, {v1}, %p_odd;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa0, %qt1, {v0}, %p_odd;\n\
         \x20   selp.b32 %qa1, {v1}, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, {v2}, {v3}, %p_odd;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 1, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 %qa2, %qt1, {v2}, %p_odd;\n\
         \x20   selp.b32 %qa3, {v3}, %qt1, %p_odd;\n\
         \x20   selp.b32 %qt0, %qa0, %qa2, %p_hi;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 {m0_lo}, %qt1, %qa0, %p_hi;\n\
         \x20   selp.b32 {m1_lo}, %qa2, %qt1, %p_hi;\n\
         \x20   selp.b32 %qt0, %qa1, %qa3, %p_hi;\n\
         \x20   shfl.sync.bfly.b32 %qt1, %qt0, 2, 0x1f, 0xffffffff;\n\
         \x20   selp.b32 {m0_hi}, %qt1, %qa1, %p_hi;\n\
         \x20   selp.b32 {m1_hi}, %qa3, %qt1, %p_hi;"
    );
}

/// Extract one `k32` MXFP4 fragment `(dst_a0, dst_a2)` (8 nibbles in bits `[5:2]`) from a
/// transposed quad register `m_reg` where lane `s in 0..3` holds `u[4*q + s]`.
fn emit_mxfp4_unpack_from_quad(
    s: &mut String,
    m_reg: &str,
    dst_a0: &str,
    dst_a2: &str,
) {
    let _ = writeln!(
        s,
        "    shfl.sync.idx.b32 %wlo, {m_reg}, %r_llo, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %whi, {m_reg}, %r_lhi, 0x1f, 0xffffffff;\n\
         \x20   prmt.b32 %raw, %wlo, %whi, %r_psel;\n\
         \x20   shl.b32 %lo, %raw, 2; and.b32 %lo, %lo, 0x3C3C3C3C;\n\
         \x20   shr.u32 %hi, %raw, 2; and.b32 %hi, %hi, 0x3C3C3C3C;\n\
         \x20   prmt.b32 {dst_a0}, %lo, %hi, 0x5140;\n\
         \x20   prmt.b32 {dst_a2}, %lo, %hi, 0x7362;"
    );
}

/// Coalesced 128-bit `v4.u32` `K=64` Native `sm_120a` FP8 `32x32 UE8M0` GEMM (`BM in {8, 32, 64}`).
/// `K % 64 == 0`. `0-ULP` bit-identical across `BM = 8, 32, 64`!
/// grid = (ceil(N/16), ceil(M/BM), 1), block = (128, 1, 1).
fn emit_sm120_fp8_gemm(s: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        32 => 5,
        _ => 6,
    };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let lbl = format!("S120F8_{bm}");
    let mut extra_regs = String::new();
    if bm == 8 {
        extra_regs.push_str(
            "    .reg .u16  %nhsa, %nhsb;\n\
             \x20   .reg .b32  %u<4>, %ab<4>, %nv<4>, %nu<4>, %nab<4>;\n",
        );
    } else {
        extra_regs.push_str("    .reg .b32  %u<4>, %sfb_c;\n");
    }
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_fp8_b32_gemm_sk4_bm{bm}_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_red[{s_red_bytes}];
    .reg .pred %p<14>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;
    .reg .u16  %hsa, %hsb;
{extra_regs}    .reg .u32  %r<36>;
    .reg .b32  %v<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<24>, %rd_a8, %rd_as8;
    .reg .f32  %fa<{acc_n}>, %fx<8>;"#
    );
    let _ = writeln!(
        s,
        r#"
    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3
    and.b32 %r30, %r7, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r7, 2; setp.ne.u32 %p_hi,  %r30, 0;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;        // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, {m_shift}; // m_base
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_{lbl}_RET;

    sub.u32 %r19, %r0, %r9; min.u32 %r19, %r19, {bm};   // m_rem in 1..BM
    shr.u32 %r10, %r2, 6;                                // k64_total = K / 64
    shr.u32 %r11, %r2, 5;                                // kb32_total = K / 32

    add.u32 %r14, %r8, %r6;                              // row0
    add.u32 %r15, %r14, 8;                               // row1
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;        // 16*t (v4.u32 coalesced!)
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    // 32x32 FP8 weight scale: row0 & row1 share same [n_base/32, kb] entry; t==0 -> row0, t==1 -> row1
    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r11; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p10, %r7, 0;
    setp.eq.u32 %p11, %r7, 1;
    and.pred %p12, %p10, %p2;
    and.pred %p13, %p11, %p3;
    or.pred %p4, %p12, %p13;

    // Activation base for tile 0 (row m_base + g) and stride for +8 rows
    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9,  %r20, %r2;  add.u64 %rd9,  %rd9, %rd5; add.u64 %rd9,  %rd0, %rd9;
    mul.wide.u32 %rd10, %r20, %r11; add.u64 %rd10, %rd1, %rd10;
    shl.b32 %r21, %r2,  3; cvt.u64.u32 %rd_a8,  %r21;    // 8 * K
    shl.b32 %r22, %r11, 3; cvt.u64.u32 %rd_as8, %r22;    // 8 * (K/32)"#
    );
    for st in 0..tiles {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r6, %r19; and.pred %psb0, %p10, %pr0;\n");
        } else {
            let _ = writeln!(
                s,
                "    add.u32 %r23, %r6, {off}; setp.lt.u32 %pr{st}, %r23, %r19; and.pred %psb{st}, %p10, %pr{st};"
            );
        }
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    if bm == 8 {
        // Wave-6 True 2-Stage A/B Ping-Pong Software-Pipelined K-Loop (Lean 4 Theorem 34 `0-ULP` exact!)
        // Keeps 2 full K=64 weight+act+scale tiles simultaneously in flight from GDDR7 with 0 stall bubbles!
        let _ = writeln!(
            s,
            "    mov.u32 %r26, %r4;\n\
             \x20   setp.ge.u32 %p7, %r26, %r10;\n\
             \x20   @%p7 bra L_{lbl}_RED;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBA:\n\
             \x20   add.u32 %r26, %r26, 4;\n\
             \x20   setp.lt.u32 %p7, %r26, %r10;\n\
             \x20   @!%p7 bra L_{lbl}_KBA_C;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %nv0, 0; mov.b32 %nv1, 0; mov.b32 %nv2, 0; mov.b32 %nv3, 0;\n\
             \x20   mov.b32 %nu0, 0; mov.b32 %nu1, 0; mov.b32 %nu2, 0; mov.b32 %nu3, 0;\n\
             \x20   mov.b32 %nab0, 0; mov.b32 %nab1, 0; mov.b32 %nab2, 0; mov.b32 %nab3, 0;\n\
             \x20   mov.u16 %nhsa, 0; mov.u16 %nhsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%nv0, %nv1, %nv2, %nv3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%nu0, %nu1, %nu2, %nu3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %nhsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%nab0, %nab1, %nab2, %nab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %nhsb, [%rd17];\n\
             L_{lbl}_KBA_C:"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%ab0", "%ab1", "%ab2", "%ab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %hsa; cvt.u32.u16 %sfb, %hsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   @!%p7 bra L_{lbl}_RED;\n\
             \x20   add.u32 %r26, %r26, 4;\n\
             \x20   setp.lt.u32 %p7, %r26, %r10;\n\
             \x20   @!%p7 bra L_{lbl}_KBB_C;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBB_C:"
        );
        emit_quad_transpose_4x4(s, "%nv0", "%nv1", "%nv2", "%nv3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%nu0", "%nu1", "%nu2", "%nu3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%nab0", "%nab1", "%nab2", "%nab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %nhsa; cvt.u32.u16 %sfb, %nhsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   @%p7 bra L_{lbl}_KBA;\n\
             L_{lbl}_RED:"
        );
    } else {
        // Wave-6 Hoisted Concurrent Loads + Next-M-Tile Activation Preload behind Tensor Core MMAs (`0-ULP` exact!)
        let _ = writeln!(
            s,
            "    mov.u32 %r26, %r4;\n\
             L_{lbl}_KB:\n\
             \x20   setp.ge.u32 %p7, %r26, %r10;\n\
             \x20   @%p7 bra L_{lbl}_RED;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.u16 %hsa, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12; @%p2 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12; @%p3 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13; @%p4 ld.global.nc.u16 %hsa, [%rd15];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        s.push_str(
            "    add.u64 %rd16, %rd9,  %rd12;\n\
             \x20   add.u64 %rd17, %rd10, %rd13;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.u16 %hsb, 0;\n\
             \x20   @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd16];\n\
             \x20   @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n",
        );
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        s.push_str("    cvt.u32.u16 %sfa, %hsa;\n");
        for st in 0..tiles {
            let a = st * 4;
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            s.push_str("    cvt.u32.u16 %sfb_c, %hsb;\n");
            if st + 1 < tiles {
                let nxt = st + 1;
                let _ = writeln!(
                    s,
                    "    add.u64 %rd16, %rd16, %rd_a8; add.u64 %rd17, %rd17, %rd_as8;\n\
                     \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                     \x20   mov.u16 %hsb, 0;\n\
                     \x20   @%pr{nxt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd16];\n\
                     \x20   @%psb{nxt} ld.global.nc.u16 %hsb, [%rd17];"
                );
            }
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};",
                a0 = a,
                a1 = a + 1,
                a2 = a + 2,
                a3 = a + 3
            );
        }
        let _ = writeln!(
            s,
            "    add.u32 %r26, %r26, 4;\n\
             \x20   bra L_{lbl}_KB;\n\
             L_{lbl}_RED:"
        );
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r29, %r4, 9; shl.b32 %r30, %r5, 4; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a,
            a + 1,
            a + 2,
            a + 3
        );
    }
    // Parallel multi-warp reduction: warp w reduces tiles w, w+4, ... (0 extra bar.sync!)
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r31, %r4;\n\
         L_{lbl}_WR:\n\
         \x20   setp.ge.u32 %p7, %r31, {tiles}; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r32, %r31, 11; add.u32 %r32, %r32, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r32; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r33, %r31, 3; shl.b32 %r34, %r7, 1; add.u32 %r33, %r33, %r34;\n\
         \x20   add.u32 %r34, %r33, 1;\n\
         \x20   setp.lt.u32 %p5, %r33, %r19; setp.lt.u32 %p6, %r34, %r19;\n\
         \x20   add.u32 %r33, %r9, %r33;\n\
         \x20   mul.wide.u32 %rd20, %r33, %r1; cvt.u64.u32 %rd21, %r14; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   and.pred %p8, %p5, %p2; and.pred %p9, %p5, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 2; add.u64 %rd20, %rd20, %rd22;\n\
         \x20   and.pred %p8, %p6, %p2; and.pred %p9, %p6, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r31, %r31, 4;\n\
         \x20   bra L_{lbl}_WR;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave-7 FlashPrefill 8-Warp `BM = 128` Native `sm_120a` FP8 `32x32 UE8M0` GEMM (Lean 4 Theorem 42).
/// `256` threads = `2` warp-groups (`wg in {0, 1}`), each warp-group runs `4` Split-K4 warps over
/// `64` rows (`m_base = cta.y * 128 + wg * 64`) sharing the exact same `16 x 64` weight tile in L1/L2!
/// Cuts GDDR7 weight streaming `2x` vs `BM = 64` for `M >= 128`, fits `32,768 B <= 48 KiB` SMEM,
/// `0` spills, and preserves **`0-ULP`** exact Split-K4 equivalence with `BM = 8 / 32 / 64`!
/// grid = (ceil(N/16), ceil(M/128), 1), block = (256, 1, 1).
fn emit_sm120_fp8_gemm_bm128_8w(s: &mut String) {
    let tiles = 8usize;
    let acc_n = tiles * 4;
    let lbl = "S120F8_128_8W";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_fp8_b32_gemm_sk4_bm128_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_red[32768];
    .reg .pred %p<14>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;
    .reg .u16  %hsa, %hsb;
    .reg .b32  %u<4>, %sfb_c;
    .reg .u32  %r<40>;
    .reg .b32  %v<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<24>, %rd_a8, %rd_as8;
    .reg .f32  %fa<{acc_n}>, %fx<8>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r36, %r3,  5;          // global warp 0..7
    shr.u32 %r37, %r36, 2;          // wg 0..1 (0 = rows 0..63, 1 = rows 64..127)
    and.b32 %r4,  %r36, 3;          // kw 0..3 (Split-K4 within wg)
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3
    and.b32 %r30, %r7, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r7, 2; setp.ne.u32 %p_hi,  %r30, 0;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;        // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 7;        // cta m_base = cta.y * 128
    shl.b32 %r38, %r37, 6;                              // wg * 64
    add.u32 %r9,  %r9,  %r38;                           // wg m_base
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L_{lbl}_RET;

    setp.lt.u32 %p1, %r9, %r0;
    sub.u32 %r19, %r0, %r9;
    selp.u32 %r19, %r19, 0, %p1;
    min.u32 %r19, %r19, 64;                             // wg m_rem in 0..64

    shr.u32 %r10, %r2, 6;                               // k64_total = K / 64
    shr.u32 %r11, %r2, 5;                               // kb32_total = K / 32

    add.u32 %r14, %r8, %r6;                             // row0
    add.u32 %r15, %r14, 8;                              // row1
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;       // 16*t
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r11; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p10, %r7, 0;
    setp.eq.u32 %p11, %r7, 1;
    and.pred %p12, %p10, %p2;
    and.pred %p13, %p11, %p3;
    or.pred %p4, %p12, %p13;

    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9,  %r20, %r2;  add.u64 %rd9,  %rd9, %rd5; add.u64 %rd9,  %rd0, %rd9;
    mul.wide.u32 %rd10, %r20, %r11; add.u64 %rd10, %rd1, %rd10;
    shl.b32 %r21, %r2,  3; cvt.u64.u32 %rd_a8,  %r21;   // 8 * K
    shl.b32 %r22, %r11, 3; cvt.u64.u32 %rd_as8, %r22;   // 8 * (K/32)"#
    );
    for st in 0..tiles {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r6, %r19; and.pred %psb0, %p10, %pr0;\n");
        } else {
            let _ = writeln!(
                s,
                "    add.u32 %r23, %r6, {off}; setp.lt.u32 %pr{st}, %r23, %r19; and.pred %psb{st}, %p10, %pr{st};"
            );
        }
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        s,
        "    setp.eq.u32 %p7, %r19, 0;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   mov.u32 %r26, %r4;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r26, %r10;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
         \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   mov.u16 %hsa, 0;\n\
         \x20   add.u64 %rd14, %rd6, %rd12; @%p2 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
         \x20   add.u64 %rd14, %rd7, %rd12; @%p3 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
         \x20   add.u64 %rd15, %rd8, %rd13; @%p4 ld.global.nc.u16 %hsa, [%rd15];"
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    s.push_str(
        "    add.u64 %rd16, %rd9,  %rd12;\n\
         \x20   add.u64 %rd17, %rd10, %rd13;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.u16 %hsb, 0;\n\
         \x20   @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd16];\n\
         \x20   @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n",
    );
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    s.push_str("    cvt.u32.u16 %sfa, %hsa;\n");
    for st in 0..tiles {
        let a = st * 4;
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        s.push_str("    cvt.u32.u16 %sfb_c, %hsb;\n");
        if st + 1 < tiles {
            let nxt = st + 1;
            let _ = writeln!(
                s,
                "    add.u64 %rd16, %rd16, %rd_a8; add.u64 %rd17, %rd17, %rd_as8;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   mov.u16 %hsb, 0;\n\
                 \x20   @%pr{nxt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd16];\n\
                 \x20   @%psb{nxt} ld.global.nc.u16 %hsb, [%rd17];"
            );
        }
        let _ = writeln!(
            s,
            "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        "    add.u32 %r26, %r26, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r39, %r37, 14;\n\
         \x20   cvt.u64.u32 %rd23, %r39; add.u64 %rd18, %rd18, %rd23;\n\
         \x20   shl.b32 %r29, %r4, 9; shl.b32 %r30, %r5, 4; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a,
            a + 1,
            a + 2,
            a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   setp.eq.u32 %p7, %r19, 0; @%p7 bra L_{lbl}_RET;\n\
         \x20   mov.u32 %r31, %r4;\n\
         L_{lbl}_WR:\n\
         \x20   setp.ge.u32 %p7, %r31, {tiles}; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r32, %r31, 11; add.u32 %r32, %r32, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r32; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r33, %r31, 3; shl.b32 %r34, %r7, 1; add.u32 %r33, %r33, %r34;\n\
         \x20   add.u32 %r34, %r33, 1;\n\
         \x20   setp.lt.u32 %p5, %r33, %r19; setp.lt.u32 %p6, %r34, %r19;\n\
         \x20   add.u32 %r33, %r9, %r33;\n\
         \x20   mul.wide.u32 %rd20, %r33, %r1; cvt.u64.u32 %rd21, %r14; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   and.pred %p8, %p5, %p2; and.pred %p9, %p5, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 2; add.u64 %rd20, %rd20, %rd22;\n\
         \x20   and.pred %p8, %p6, %p2; and.pred %p9, %p6, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r31, %r31, 4;\n\
         \x20   bra L_{lbl}_WR;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave-8 Wide-N (`BN = 32`) Native `sm_120a` FP8 `32x32 UE8M0` GEMM (`BM in {64, 128}`, Lean 4 Theorem 47).
/// `BM = 64`: `256` threads (`2` M-WGs × `32` rows × `32` cols, `s_red[16384]` 2-pass epilogue, `6` CTAs/SM).
/// `BM = 128`: `512` threads (`4` M-WGs × `32` rows × `32` cols, `s_red[32768]` 2-pass epilogue, `3` CTAs/SM).
/// Each warp computes `32 rows × 32 cols` (`32` float accumulators, `0` spills), shares ONE `u16` `32x32` weight
/// scale across all `32` N-rows, cuts global activation loads & `emit_quad_transpose_4x4` `2x` vs `BN = 16`,
/// has ZERO `bar.sync` in the K-loop, handles `M = 192` (`3 × 64`) with ZERO remainder split, and preserves
/// exact **`0-ULP`** Split-K4 canonical equivalence with `BM = 8 / 32 / 64 / 128`!
fn emit_sm120_fp8_gemm_bn32(s: &mut String, bm: usize) {
    let n_wg = bm / 32; // 2 for bm=64, 4 for bm=128
    let m_shift = if bm == 128 { 7 } else { 6 };
    let s_red_bytes = n_wg * 8192;
    let lbl = format!("S120F8_BN32_{bm}");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_fp8_b32_gemm_sk4_bm{bm}_bn32_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_red[{s_red_bytes}];
    .reg .pred %p<18>, %p_odd, %p_hi, %pr<4>, %psb<4>, %pn<4>;
    .reg .u16  %hsa, %hsb;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %sfa, %sfb_c;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %c0_0, %c1_0, %c2_0, %c3_0, %c0_1, %c1_1, %c2_1, %c3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1;
    .reg .u32  %r<44>;
    .reg .u64  %rd<28>, %rd_w0, %rd_w1, %rd_w2, %rd_w3, %rd_a8, %rd_as8;
    .reg .f32  %fa<16>, %fb<16>, %fx<8>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r36, %r3,  5;           // global warp 0..(4*n_wg-1)
    shr.u32 %r37, %r36, 2;           // wg 0..(n_wg-1), each owns 32 rows
    and.b32 %r4,  %r36, 3;           // kw 0..3 (Split-K4 within wg)
    and.b32 %r5,  %r3, 31;           // lane 0..31
    shr.u32 %r6,  %r5,  2;           // g 0..7
    and.b32 %r7,  %r5,  3;           // t 0..3
    and.b32 %r30, %r7,  1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r7,  2; setp.ne.u32 %p_hi,  %r30, 0;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 5;         // n_base = cta.x * 32
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, {m_shift}; // cta m_base
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_{lbl}_RET;

    shl.b32 %r38, %r37, 5;                               // wg * 32
    add.u32 %r9,  %r9,  %r38;                            // wg m_base
    setp.lt.u32 %p1, %r9, %r0;
    sub.u32 %r19, %r0, %r9;
    selp.u32 %r19, %r19, 0, %p1;
    min.u32 %r19, %r19, 32;                              // wg m_rem in 0..32

    shr.u32 %r10, %r2, 6;                                // k64_total = K / 64
    shr.u32 %r11, %r2, 5;                                // kb32_total = K / 32

    add.u32 %r14, %r8,  %r6;                             // row0 = n_base + g
    add.u32 %r15, %r14, 8;                               // row1 = n_base + 8 + g
    add.u32 %r40, %r14, 16;                              // row2 = n_base + 16 + g
    add.u32 %r41, %r14, 24;                              // row3 = n_base + 24 + g
    setp.lt.u32 %pn0, %r14, %r1;
    setp.lt.u32 %pn1, %r15, %r1;
    setp.lt.u32 %pn2, %r40, %r1;
    setp.lt.u32 %pn3, %r41, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;        // 16*t
    mul.wide.u32 %rd_w0, %r14, %r2; add.u64 %rd_w0, %rd_w0, %rd5; add.u64 %rd_w0, %rd2, %rd_w0;
    mul.wide.u32 %rd_w1, %r15, %r2; add.u64 %rd_w1, %rd_w1, %rd5; add.u64 %rd_w1, %rd2, %rd_w1;
    mul.wide.u32 %rd_w2, %r40, %r2; add.u64 %rd_w2, %rd_w2, %rd5; add.u64 %rd_w2, %rd2, %rd_w2;
    mul.wide.u32 %rd_w3, %r41, %r2; add.u64 %rd_w3, %rd_w3, %rd5; add.u64 %rd_w3, %rd2, %rd_w3;

    // 32x32 FP8 weight scale: ALL 32 rows [n_base..n_base+31] share ONE [cta.x, kb] entry!
    mov.u32 %r17, %ctaid.x;
    mul.wide.u32 %rd8, %r17, %r11; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p10, %r7, 0;
    setp.eq.u32 %p11, %r7, 1;
    and.pred %p12, %p10, %pn0;
    and.pred %p13, %p11, %pn1;
    or.pred %p4, %p12, %p13;

    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9,  %r20, %r2;  add.u64 %rd9,  %rd9, %rd5; add.u64 %rd9,  %rd0, %rd9;
    mul.wide.u32 %rd10, %r20, %r11; add.u64 %rd10, %rd1, %rd10;
    shl.b32 %r21, %r2,  3; cvt.u64.u32 %rd_a8,  %r21;
    shl.b32 %r22, %r11, 3; cvt.u64.u32 %rd_as8, %r22;"#
    );
    for st in 0..4usize {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r6, %r19; and.pred %psb0, %p10, %pr0;\n");
        } else {
            let _ = writeln!(
                s,
                "    add.u32 %r23, %r6, {off}; setp.lt.u32 %pr{st}, %r23, %r19; and.pred %psb{st}, %p10, %pr{st};"
            );
        }
    }
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0; mov.f32 %fb{i}, 0.0;");
    }
    let _ = writeln!(
        s,
        "    setp.eq.u32 %p7, %r19, 0;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   mov.u32 %r26, %r4;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r26, %r10;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
         \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   mov.u16 %hsa, 0;\n\
         \x20   add.u64 %rd14, %rd_w0, %rd12; @%pn0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
         \x20   add.u64 %rd14, %rd_w1, %rd12; @%pn1 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
         \x20   add.u64 %rd15, %rd8,   %rd13; @%p4  ld.global.nc.u16 %hsa, [%rd15];"
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    s.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd14, %rd_w2, %rd12; @%pn2 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];\n",
    );
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    s.push_str(
        "    mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   add.u64 %rd14, %rd_w3, %rd12; @%pn3 ld.global.nc.v4.u32 {%u0, %u1, %u2, %u3}, [%rd14];\n",
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%c0_0", "%c2_0", "%c0_1", "%c2_1");
    s.push_str(
        "    add.u64 %rd16, %rd9,  %rd12;\n\
         \x20   add.u64 %rd17, %rd10, %rd13;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.u16 %hsb, 0;\n\
         \x20   @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd16];\n\
         \x20   @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n",
    );
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%c1_0", "%c3_0", "%c1_1", "%c3_1");
    s.push_str("    cvt.u32.u16 %sfa, %hsa;\n");
    for st in 0..4usize {
        let a = st * 4;
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        s.push_str("    cvt.u32.u16 %sfb_c, %hsb;\n");
        if st + 1 < 4 {
            let nxt = st + 1;
            let _ = writeln!(
                s,
                "    add.u64 %rd16, %rd16, %rd_a8; add.u64 %rd17, %rd17, %rd_as8;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   mov.u16 %hsb, 0;\n\
                 \x20   @%pr{nxt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd16];\n\
                 \x20   @%psb{nxt} ld.global.nc.u16 %hsb, [%rd17];"
            );
        }
        let _ = writeln!(
            s,
            "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, {{%c0_0, %c1_0, %c2_0, %c3_0}}, {{%b0_0, %b1_0}}, {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, {{%c0_1, %c1_1, %c2_1, %c3_1}}, {{%b0_1, %b1_1}}, {{%fb{a0}, %fb{a1}, %fb{a2}, %fb{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        "    add.u32 %r26, %r26, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r39, %r37, 13; cvt.u64.u32 %rd23, %r39; add.u64 %rd18, %rd18, %rd23;\n\
         \x20   shl.b32 %r29, %r4, 9; shl.b32 %r30, %r5, 4; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   shl.b32 %r32, %r4, 11; add.u32 %r32, %r32, %r30;\n\
         \x20   cvt.u64.u32 %rd24, %r32; add.u64 %rd24, %rd18, %rd24;\n\
         \x20   shl.b32 %r33, %r4, 3; shl.b32 %r34, %r7, 1; add.u32 %r33, %r33, %r34;\n\
         \x20   add.u32 %r34, %r33, 1;\n\
         \x20   setp.lt.u32 %p5, %r33, %r19; setp.lt.u32 %p6, %r34, %r19;\n\
         \x20   add.u32 %r33, %r9, %r33;\n\
         \x20   mul.wide.u32 %rd25, %r33, %r1;\n\
         \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 2;"
    );
    // 2-pass epilogue reusing `s_red` (Pass 0 = N-half 0 [row0, row1]; Pass 1 = N-half 1 [row2, row3])
    for nh in 0..2usize {
        let (acc_pfx, col_reg, p_lo, p_hi) = if nh == 0 {
            ("fa", "%r14", "%pn0", "%pn1")
        } else {
            ("fb", "%r40", "%pn2", "%pn3")
        };
        if nh == 1 {
            s.push_str("    bar.sync 0;\n");
        }
        for st in 0..4usize {
            let a = st * 4;
            let off = st * 2048;
            let _ = writeln!(
                s,
                "    st.shared.v4.f32 [%rd19 + {off}], {{%{acc_pfx}{}, %{acc_pfx}{}, %{acc_pfx}{}, %{acc_pfx}{}}};",
                a, a + 1, a + 2, a + 3
            );
        }
        let _ = writeln!(
            s,
            "    bar.sync 0;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 +    0];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd24 +  512];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd24 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd24 + 1536];\n\
             \x20   add.rn.f32 %fx4, %fx4, %fa0; add.rn.f32 %fx5, %fx5, %fa1;\n\
             \x20   add.rn.f32 %fx6, %fx6, %fa2; add.rn.f32 %fx7, %fx7, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   cvt.u64.u32 %rd21, {col_reg}; add.u64 %rd20, %rd25, %rd21;\n\
             \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
             \x20   and.pred %p8, %p5, {p_lo}; and.pred %p9, %p5, {p_hi};\n\
             \x20   @%p8 st.global.f32 [%rd20 +  0], %fx0;\n\
             \x20   @%p9 st.global.f32 [%rd20 + 32], %fx2;\n\
             \x20   add.u64 %rd20, %rd20, %rd22;\n\
             \x20   and.pred %p8, %p6, {p_lo}; and.pred %p9, %p6, {p_hi};\n\
             \x20   @%p8 st.global.f32 [%rd20 +  0], %fx1;\n\
             \x20   @%p9 st.global.f32 [%rd20 + 32], %fx3;"
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Coalesced 128-bit `v4.u32` `K=64` Native `sm_120a` Grouped `wo_a` (`4096 -> 1024`, `BM in {8, 32, 64}`).
/// When `tp_param == true`, accepts `.param .u32 p_ng` (`ng in {2, 4, 8}`) for `0-ULP` TP=2/4 sharded `wo_a`!
fn emit_sm120_fp8_wo_a(s: &mut String, bm: usize, tp_param: bool) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        32 => 5,
        _ => 6,
    };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let tp_sfx = if tp_param { "_tp" } else { "" };
    let lbl = if tp_param { format!("S120WOTP_{bm}") } else { format!("S120WO_{bm}") };
    let mut extra_regs = String::new();
    if bm == 8 {
        extra_regs.push_str(
            "    .reg .u16  %nhsa, %nhsb;\n\
             \x20   .reg .b32  %u<4>, %ab<4>, %nv<4>, %nu<4>, %nab<4>;\n",
        );
    } else {
        extra_regs.push_str("    .reg .b32  %u<4>, %sfb_c;\n");
    }
    let ng_param = if tp_param { ",\n    .param .u32 p_ng" } else { "" };
    let ng_load = if tp_param {
        "    ld.param.u32 %r30, [p_ng];\n    shl.b32 %r31, %r30, 12;\n    shl.b32 %r18, %r30, 7;\n"
    } else {
        ""
    };
    let act_base = if tp_param {
        "    mul.wide.u32 %rd9,  %r16, %r31; add.u64 %rd9,  %rd9,  %rd10; add.u64 %rd9,  %rd0, %rd9;\n\
         \x20   mul.wide.u32 %rd12, %r16, %r18; add.u64 %rd12, %rd12, %rd11; add.u64 %rd12, %rd1, %rd12;\n\
         \x20   cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 3;\n\
         \x20   cvt.u64.u32 %rd23, %r18; shl.b64 %rd23, %rd23, 3;"
    } else {
        "    cvt.u64.u32 %rd9,  %r16; shl.b64 %rd9,  %rd9,  15; add.u64 %rd9,  %rd9,  %rd10; add.u64 %rd9,  %rd0, %rd9;\n\
         \x20   cvt.u64.u32 %rd12, %r16; shl.b64 %rd12, %rd12, 10; add.u64 %rd12, %rd12, %rd11; add.u64 %rd12, %rd1, %rd12;"
    };
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_fp8_b32_grouped_wo_a{tp_sfx}_sk4_bm{bm}_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m{ng_param}
)
{{
    .shared .align 16 .b8 s_red[{s_red_bytes}];
    .reg .pred %p<10>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;
    .reg .u16  %hsa, %hsb;
{extra_regs}    .reg .u32  %r<33>;
    .reg .b32  %v<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<24>;
    .reg .f32  %fa<{acc_n}>, %fx<8>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
{ng_load}
    mov.u32 %r1,  %tid.x;
    shr.u32 %r2,  %r1, 5;           // warp 0..3
    and.b32 %r3,  %r1, 31;          // lane 0..31
    shr.u32 %r4,  %r3, 2;           // g 0..7
    and.b32 %r5,  %r3, 3;           // t 0..3
    and.b32 %r20, %r5, 1; setp.ne.u32 %p_odd, %r20, 0;
    and.b32 %r20, %r5, 2; setp.ne.u32 %p_hi,  %r20, 0;

    mov.u32 %r6,  %ctaid.z;                             // grp 0..ng-1
    mov.u32 %r7,  %ctaid.x; shl.b32 %r7, %r7, 4;        // n_local 0..1008
    mov.u32 %r8,  %ctaid.y; shl.b32 %r8, %r8, {m_shift}; // m_base
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_{lbl}_RET;
    sub.u32 %r19, %r0, %r8; min.u32 %r19, %r19, {bm};

    // Weight base for grp: [ng, 1024, 4096], scale: [ng, 32, 128]
    shl.b32 %r9, %r6, 10; add.u32 %r9, %r9, %r7; add.u32 %r9, %r9, %r4;
    add.u32 %r10, %r9, 8;
    shl.b32 %r11, %r5, 4; cvt.u64.u32 %rd5, %r11;       // 16*t
    cvt.u64.u32 %rd6, %r9;  shl.b64 %rd6, %rd6, 12; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    cvt.u64.u32 %rd7, %r10; shl.b64 %rd7, %rd7, 12; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shl.b32 %r12, %r6, 5; shr.u32 %r13, %r7, 5; add.u32 %r12, %r12, %r13;
    cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 7; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p1, %r5, 0;
    setp.lt.u32 %p2, %r5, 2;

    // Activation base for grp: aq[m, grp*4096 + k], as[m, grp*128 + kb]
    shl.b32 %r14, %r6, 12; cvt.u64.u32 %rd10, %r14; add.u64 %rd10, %rd10, %rd5;
    shl.b32 %r15, %r6, 7;  cvt.u64.u32 %rd11, %r15;
    add.u32 %r16, %r8, %r4;
{act_base}"#
    );
    for st in 0..tiles {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r4, %r19; and.pred %psb0, %p1, %pr0;\n");
        } else {
            let _ = writeln!(
                s,
                "    add.u32 %r17, %r4, {off}; setp.lt.u32 %pr{st}, %r17, %r19; and.pred %psb{st}, %p1, %pr{st};"
            );
        }
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    // K = 4096 -> k64_total = 64 -> 16 iterations per warp (strided by 4)
    if bm == 8 {
        let _ = writeln!(
            s,
            "    mov.u32 %r21, %r2;\n\
             \x20   shl.b32 %r22, %r21, 6; cvt.u64.u32 %rd13, %r22;\n\
             \x20   shl.b32 %r23, %r21, 1; cvt.u64.u32 %rd14, %r23;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd15, %rd6, %rd13;  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd7, %rd13;  ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd8, %rd14;  @%p2   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd13;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd12, %rd14; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBA:\n\
             \x20   add.u32 %r21, %r21, 4;\n\
             \x20   shl.b32 %r22, %r21, 6; cvt.u64.u32 %rd13, %r22;\n\
             \x20   shl.b32 %r23, %r21, 1; cvt.u64.u32 %rd14, %r23;\n\
             \x20   mov.b32 %nab0, 0; mov.b32 %nab1, 0; mov.b32 %nab2, 0; mov.b32 %nab3, 0;\n\
             \x20   mov.u16 %nhsa, 0; mov.u16 %nhsb, 0;\n\
             \x20   add.u64 %rd15, %rd6, %rd13;  ld.global.nc.v4.u32 {{%nv0, %nv1, %nv2, %nv3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd7, %rd13;  ld.global.nc.v4.u32 {{%nu0, %nu1, %nu2, %nu3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd8, %rd14;  @%p2   ld.global.nc.u16 %nhsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd13;  @%pr0  ld.global.nc.v4.u32 {{%nab0, %nab1, %nab2, %nab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd12, %rd14; @%psb0 ld.global.nc.u16 %nhsb, [%rd17];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%ab0", "%ab1", "%ab2", "%ab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %hsa; cvt.u32.u16 %sfb, %hsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   add.u32 %r21, %r21, 4;\n\
             \x20   setp.lt.u32 %p7, %r21, 64;\n\
             \x20   @!%p7 bra L_{lbl}_KBB_C;\n\
             \x20   shl.b32 %r22, %r21, 6; cvt.u64.u32 %rd13, %r22;\n\
             \x20   shl.b32 %r23, %r21, 1; cvt.u64.u32 %rd14, %r23;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd15, %rd6, %rd13;  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd7, %rd13;  ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd8, %rd14;  @%p2   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd13;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd12, %rd14; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBB_C:"
        );
        emit_quad_transpose_4x4(s, "%nv0", "%nv1", "%nv2", "%nv3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%nu0", "%nu1", "%nu2", "%nu3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%nab0", "%nab1", "%nab2", "%nab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %nhsa; cvt.u32.u16 %sfb, %nhsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   @%p7 bra L_{lbl}_KBA;\n\
             L_{lbl}_RED:"
        );
    } else {
        let _ = writeln!(
            s,
            "    mov.u32 %r21, %r2;\n\
             L_{lbl}_KB:\n\
             \x20   setp.ge.u32 %p7, %r21, 64;\n\
             \x20   @%p7 bra L_{lbl}_RED;\n\
             \x20   shl.b32 %r22, %r21, 6; cvt.u64.u32 %rd13, %r22;\n\
             \x20   shl.b32 %r23, %r21, 1; cvt.u64.u32 %rd14, %r23;\n\
             \x20   mov.u16 %hsa, 0;\n\
             \x20   add.u64 %rd15, %rd6, %rd13; ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd7, %rd13; ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd15];\n\
             \x20   add.u64 %rd15, %rd8, %rd14; @%p2 ld.global.nc.u16 %hsa, [%rd15];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        s.push_str(
            "    add.u64 %rd16, %rd9,  %rd13;\n\
             \x20   add.u64 %rd17, %rd12, %rd14;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.u16 %hsb, 0;\n\
             \x20   @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd16];\n\
             \x20   @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n",
        );
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        s.push_str("    cvt.u32.u16 %sfa, %hsa;\n");
        for st in 0..tiles {
            let a = st * 4;
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            s.push_str("    cvt.u32.u16 %sfb_c, %hsb;\n");
            if st + 1 < tiles {
                let nxt = st + 1;
                let step_line = if tp_param {
                    "    add.u64 %rd16, %rd16, %rd22; add.u64 %rd17, %rd17, %rd23;"
                } else {
                    "    add.u64 %rd16, %rd16, 262144; add.u64 %rd17, %rd17, 8192;"
                };
                let _ = writeln!(
                    s,
                    "{step_line}\n\
                     \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                     \x20   mov.u16 %hsb, 0;\n\
                     \x20   @%pr{nxt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd16];\n\
                     \x20   @%psb{nxt} ld.global.nc.u16 %hsb, [%rd17];"
                );
            }
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};",
                a0 = a,
                a1 = a + 1,
                a2 = a + 2,
                a3 = a + 3
            );
        }
        let _ = writeln!(
            s,
            "    add.u32 %r21, %r21, 4;\n\
             \x20   bra L_{lbl}_KB;\n\
             L_{lbl}_RED:"
        );
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r24, %r2, 9; shl.b32 %r25, %r3, 4; add.u32 %r24, %r24, %r25;\n\
         \x20   cvt.u64.u32 %rd19, %r24; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a,
            a + 1,
            a + 2,
            a + 3
        );
    }
    let out_store = if tp_param {
        "    shl.b32 %r32, %r30, 10;\n\
         \x20   mul.wide.u32 %rd20, %r28, %r32; cvt.u64.u32 %rd21, %r9; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   @%p5 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p5 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd21, %r32; shl.b64 %rd21, %rd21, 2; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   @%p6 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p6 st.global.f32 [%rd20 + 32], %fa3;"
    } else {
        "    cvt.u64.u32 %rd20, %r28; shl.b64 %rd20, %rd20, 13; cvt.u64.u32 %rd21, %r9; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   @%p5 st.global.f32 [%rd20 +     0], %fa0;\n\
         \x20   @%p5 st.global.f32 [%rd20 +    32], %fa2;\n\
         \x20   @%p6 st.global.f32 [%rd20 + 32768], %fa1;\n\
         \x20   @%p6 st.global.f32 [%rd20 + 32800], %fa3;"
    };
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r26, %r2;\n\
         L_{lbl}_WR:\n\
         \x20   setp.ge.u32 %p7, %r26, {tiles}; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r27, %r26, 11; add.u32 %r27, %r27, %r25;\n\
         \x20   cvt.u64.u32 %rd19, %r27; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r28, %r26, 3; shl.b32 %r29, %r5, 1; add.u32 %r28, %r28, %r29;\n\
         \x20   add.u32 %r29, %r28, 1;\n\
         \x20   setp.lt.u32 %p5, %r28, %r19; setp.lt.u32 %p6, %r29, %r19;\n\
         \x20   add.u32 %r28, %r8, %r28;\n\
         {out_store}\n\
         \x20   add.u32 %r26, %r26, 4;\n\
         \x20   bra L_{lbl}_WR;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Coalesced 128-bit `v4.u32` `K=128` Native `sm_120a` Standalone MXFP4 GEMM (`BM = 8`, `K % 128 == 0`).
fn emit_sm120_mxfp4_gemm(s: &mut String) {
    s.push_str(
        r#".visible .entry dsv41_sm120_mxfp4_b32_gemm_sk4_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<14>, %p_odd, %p_hi;
    .reg .u32  %r<36>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>, %a<4>, %b0_<2>, %b1_<2>, %sfa, %sfb;
    .reg .u64  %rd<26>;
    .reg .f32  %c<4>, %fx<8>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3
    and.b32 %r30, %r7, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r7, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r6, 2; shr.u32 %r31, %r7, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4;
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 3;
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_S120G_RET;

    shr.u32 %r10, %r2, 7;           // k128_total = K / 128
    shr.u32 %r11, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r12, %r2, 1;           // K / 2

    add.u32 %r16, %r8, %r6;         // row0
    add.u32 %r17, %r16, 8;          // row1
    setp.lt.u32 %p2, %r16, %r1;
    setp.lt.u32 %p3, %r17, %r1;
    shl.b32 %r18, %r7, 4; cvt.u64.u32 %rd5, %r18; // 16*t
    mul.wide.u32 %rd6, %r16, %r12; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r17, %r12; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    setp.eq.u32 %p10, %r7, 0;
    setp.eq.u32 %p11, %r7, 1;
    and.pred %p12, %p10, %p2;
    and.pred %p13, %p11, %p3;
    or.pred %p4, %p12, %p13;
    selp.u32 %r21, %r16, %r17, %p10;
    mul.wide.u32 %rd8, %r21, %r11; add.u64 %rd8, %rd3, %rd8;

    add.u32 %r22, %r9, %r6;
    setp.lt.u32 %p5, %r22, %r0;
    and.pred %p9, %p10, %p5;
    mul.wide.u32 %rd10, %r22, %r2;  add.u64 %rd10, %rd10, %rd5; add.u64 %rd10, %rd0, %rd10;
    mul.wide.u32 %rd11, %r22, %r11; add.u64 %rd11, %rd1, %rd11;

    mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;
    mov.u32 %r26, %r4;
L_S120G_KB:
    setp.ge.u32 %p6, %r26, %r10;
    @%p6 bra L_S120G_RED;

    shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27; // 64*c (w bytes)
    shl.b32 %r28, %r26, 7; cvt.u64.u32 %rd13, %r28; // 128*c (a bytes)
    shl.b32 %r29, %r26, 2; cvt.u64.u32 %rd14, %r29; // 4*c (4 scales)

    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;
    add.u64 %rd15, %rd6, %rd12;
    @%p2 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd15];
"#,
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
    s.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd15, %rd7, %rd12;\n\
         \x20   @%p3 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd15];\n",
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
    s.push_str(
        "    mov.b32 %sfa, 0; mov.b32 %sfb, 0;\n\
         \x20   add.u64 %rd18, %rd8,  %rd14; @%p4 ld.global.nc.u32 %sfa, [%rd18];\n\
         \x20   add.u64 %rd19, %rd11, %rd14; @%p9 ld.global.nc.u32 %sfb, [%rd19];\n\
         \x20   add.u64 %rd17, %rd10, %rd13;\n",
    );
    for half in 0..2 {
        let a_off = half * 64;
        let _ = writeln!(
            s,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%p5 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd17 + {a_off}];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b0_1", "%b1_0", "%b1_1");
        for sub in 0..2 {
            let q = half * 2 + sub;
            let (m0, m1) = (format!("%m0_{q}"), format!("%m1_{q}"));
            let (b0, b1) = if sub == 0 { ("%b0_0", "%b0_1") } else { ("%b1_0", "%b1_1") };
            emit_mxfp4_unpack_from_quad(s, &m0, "%a0", "%a2");
            emit_mxfp4_unpack_from_quad(s, &m1, "%a1", "%a3");
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%c0, %c1, %c2, %c3}}, {{%a0, %a1, %a2, %a3}}, {{{b0}, {b1}}}, {{%c0, %c1, %c2, %c3}}, %sfa, {{{q}, 0}}, %sfb, {{{q}, 0}};"
            );
        }
    }
    s.push_str(
        r#"    add.u32 %r26, %r26, 4;
    bra L_S120G_KB;

L_S120G_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r30, %r4, 9; shl.b32 %r31, %r5, 4; add.u32 %r30, %r30, %r31;
    cvt.u64.u32 %rd21, %r30; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%c0, %c1, %c2, %c3};
    bar.sync 0;
    setp.ne.u32 %p7, %r4, 0;
    @%p7 bra L_S120G_RET;
    cvt.u64.u32 %rd21, %r31; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%c0,  %c1,  %c2,  %c3},  [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1;
    add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1;
    add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;

    shl.b32 %r32, %r7, 1;
    add.u32 %r33, %r9, %r32;
    add.u32 %r34, %r33, 1;
    setp.lt.u32 %p8, %r33, %r0;
    setp.lt.u32 %p9, %r34, %r0;
    and.pred %p10, %p8, %p2; and.pred %p11, %p8, %p3;
    mul.wide.u32 %rd22, %r33, %r1; cvt.u64.u32 %rd23, %r16; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p10 st.global.f32 [%rd22 +  0], %c0;
    @%p11 st.global.f32 [%rd22 + 32], %c2;
    and.pred %p10, %p9, %p2; and.pred %p11, %p9, %p3;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2; add.u64 %rd22, %rd22, %rd24;
    @%p10 st.global.f32 [%rd22 +  0], %c1;
    @%p11 st.global.f32 [%rd22 + 32], %c3;

L_S120G_RET:
    ret;
}
"#,
    );
}

/// Coalesced 128-bit `v4.u32` `K=128` Low-Register 2-Pass Gate+Up (`w1 -> s_mid`, `w3 -> SwiGLU -> s_mid`)
/// Native `sm_120a` MXFP4 MoE (`BM in {8, 32}`, `0-ULP` across `BM` & `EP`!, <= 80 regs, 0 spills!).
/// Wave-4 register diet: reloads `s_aq_ptr`/`s_as_ptr` from SMEM and streams 1 M-subtile at a time
/// after unpacking `2 x k32` weights once per half (frees ~32 regs -> 1.5-2x Blackwell SM occupancy!).
fn emit_sm120_mxfp4_moe_gu(s: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 32 { 5 } else { 3 };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let mid_floats = bm * 32;
    let lbl = format!("S120GU{bm}");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm{bm}_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{{
    .shared .align 16 .b8  s_red[{s_red_bytes}];
    .shared .align 16 .f32 s_mid[{mid_floats}];
    .shared .align 16 .f32 s_rw[{bm}];
    .shared .align 16 .u64 s_aq_ptr[{bm}];
    .shared .align 16 .u64 s_as_ptr[{bm}];

    .reg .pred %p<14>, %p_odd, %p_hi, %pst<{tiles}>, %pr<{tiles}>, %psb<{tiles}>;
    .reg .b16  %he0;
    .reg .u32  %r<44>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfb, %sfb_c;
    .reg .u64  %rd<34>;
    .reg .f32  %fa<{acc_n}>, %fg<4>, %fx<8>, %flim, %fnlim, %fv<4>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, {m_shift};

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9, %r8, %r6; min.u32 %r9, %r9, {bm};
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r12, %r11, 5;          // warp 0..3
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3
    and.b32 %r30, %r15, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r15, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r14, 2; shr.u32 %r31, %r15, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r18, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r19, %r2, 1;           // K / 2
    shr.u32 %r20, %r2, 7;           // k128_total = K / 128

    setp.lt.u32 %p1, %r11, {bm};
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r11, %r9;
    sub.u32 %r16, %r9, 1; min.u32 %r17, %r11, %r16; add.u32 %r17, %r10, %r17;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.u32 %r23, [%rd15];
    mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd15];
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_rw; add.u64 %rd17, %rd17, %rd16; st.shared.f32 [%rd17], %fv0;
    mul.wide.u32 %rd14, %r23, %r2;  add.u64 %rd14, %rd0, %rd14;
    mul.wide.u32 %rd15, %r23, %r18; add.u64 %rd15, %rd1, %rd15;
    shl.b64 %rd16, %rd16, 1;
    mov.u64 %rd17, s_aq_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd14;
    mov.u64 %rd17, s_as_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd15;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r24, %r15, 4; cvt.u64.u32 %rd19, %r24; // 16*t
    setp.eq.u32 %p12, %r15, 0;
    setp.lt.u32 %p13, %r15, 2;
    cvt.u64.u32 %rd20, %r14; shl.b64 %rd20, %rd20, 3;
    mov.u64 %rd21, s_aq_ptr; add.u64 %rd21, %rd21, %rd20;
    mov.u64 %rd22, s_as_ptr; add.u64 %rd22, %rd22, %rd20;"#
    );
    for st in 0..tiles {
        let th = st * 8;
        let _ = writeln!(
            s,
            "    setp.gt.u32 %pst{st}, %r9, {th};\n\
             \x20   add.u32 %r23, %r14, {th}; setp.lt.u32 %pr{st}, %r23, %r9; and.pred %psb{st}, %p12, %pr{st};"
        );
    }
    let _ = writeln!(
        s,
        r#"    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;  // col_base = cta.x * 32
    mov.u32 %r31, 0;                                // sub in 0..1
L_{lbl}_SUB:
    setp.ge.u32 %p3, %r31, 2;
    @%p3 bra L_{lbl}_QUANT;

    shl.b32 %r32, %r31, 4;
    add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14; // row0
    add.u32 %r34, %r33, 8;                              // row1
    mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd19;
    mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd19;
    selp.u32 %r30, %r33, %r34, %p12;
    mul.wide.u32 %rd25, %r30, %r18;"#
    );
    // Emit Pass 1 (w1 -> s_mid) and Pass 2 (w3 -> SwiGLU * rw -> s_mid) with low regs & 0 spills!
    for pass in 0..2 {
        let (wq_r, ws_r, ptag) = if pass == 0 {
            ("%rd10", "%rd11", "P1")
        } else {
            ("%rd12", "%rd13", "P2")
        };
        for i in 0..acc_n {
            let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
        }
        let _ = writeln!(
            s,
            "    mov.u32 %r35, %r12;\n\
             L_{lbl}_{ptag}_KB:\n\
             \x20   setp.ge.u32 %p7, %r35, %r20;\n\
             \x20   @%p7 bra L_{lbl}_{ptag}_RED;\n\
             \x20   shl.b32 %r36, %r35, 6; cvt.u64.u32 %rd27, %r36;\n\
             \x20   shl.b32 %r37, %r35, 7; cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd28, %rd19;\n\
             \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;\n\
             \x20   add.u64 %rd30, {wq_r}, %rd23; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
             \x20   add.u64 %rd30, {wq_r}, %rd24; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
             \x20   mov.b32 %sfa, 0;\n\
             \x20   add.u64 %rd31, {ws_r}, %rd25; add.u64 %rd31, %rd31, %rd29; @%p13 ld.global.nc.u32 %sfa, [%rd31];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
        for half in 0..2 {
            let a_off = half * 64;
            let q0 = half * 2;
            let q1 = q0 + 1;
            // Preload tile-0 activation + scale BEFORE 4 MXFP4 nibble unpacks (0 extra regs, hides L1/L2 latency!)
            let _ = writeln!(
                s,
                "    ld.shared.u64 %rd32, [%rd21]; add.u64 %rd32, %rd32, %rd28;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 + {a_off}];\n\
                 \x20   mov.b32 %sfb, 0;\n\
                 \x20   @%psb0 ld.shared.u64 %rd32, [%rd22];\n\
                 \x20   @%psb0 add.u64 %rd32, %rd32, %rd29;\n\
                 \x20   @%psb0 ld.global.nc.u32 %sfb, [%rd32];"
            );
            // Unpack BOTH q0 and q1 weight slices ONCE before streaming M-subtiles (0 redundant unpacks!)
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
            for st in 0..tiles {
                let a = st * 4;
                if st > 0 {
                    let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_{ptag}_H{half}_DONE;");
                }
                emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
                s.push_str("    mov.b32 %sfb_c, %sfb;\n");
                if st + 1 < tiles {
                    let nxt = st + 1;
                    let nxt_off = nxt * 64;
                    let _ = writeln!(
                        s,
                        "    ld.shared.u64 %rd32, [%rd21 + {nxt_off}]; add.u64 %rd32, %rd32, %rd28;\n\
                         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                         \x20   @%pr{nxt} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 + {a_off}];\n\
                         \x20   mov.b32 %sfb, 0;\n\
                         \x20   @%psb{nxt} ld.shared.u64 %rd32, [%rd22 + {nxt_off}];\n\
                         \x20   @%psb{nxt} add.u64 %rd32, %rd32, %rd29;\n\
                         \x20   @%psb{nxt} ld.global.nc.u32 %sfb, [%rd32];"
                    );
                }
                let _ = writeln!(
                    s,
                    "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb_c, {{{q0}, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb_c, {{{q1}, 0}};",
                    a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
                );
            }
            if tiles > 1 {
                let _ = writeln!(s, "L_{lbl}_{ptag}_H{half}_DONE:");
            }
        }
        let next_lbl = if pass == 0 {
            format!("L_{lbl}_P2_BEGIN")
        } else {
            format!("L_{lbl}_SUB_N")
        };
        let _ = writeln!(
            s,
            "    add.u32 %r35, %r35, 4;\n\
             \x20   bra L_{lbl}_{ptag}_KB;\n\
             L_{lbl}_{ptag}_RED:\n\
             \x20   mov.u64 %rd30, s_red;\n\
             \x20   shl.b32 %r38, %r12, 9; shl.b32 %r39, %r13, 4; add.u32 %r38, %r38, %r39;\n\
             \x20   cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;"
        );
        for st in 0..tiles {
            let a = st * 4;
            let off = st * 2048;
            let _ = writeln!(
                s,
                "    st.shared.v4.f32 [%rd31 + {off}], {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(
            s,
            r#"    bar.sync 0;
    setp.ge.u32 %p9, %r12, {tiles};
    @%p9 bra {next_lbl};
    shl.b32 %r40, %r12, 3; shl.b32 %r41, %r15, 1; add.u32 %r40, %r40, %r41;
    setp.ge.u32 %p4, %r40, %r9;
    @%p4 bra {next_lbl};
    shl.b32 %r38, %r12, 11; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;
    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd31 +    0];
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 + 1024];
    ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd31 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    add.u32 %r41, %r40, 1;
    setp.lt.u32 %p5, %r41, %r9;
    shl.b32 %r42, %r40, 5; add.u32 %r42, %r42, %r32; add.u32 %r42, %r42, %r14;
    cvt.u64.u32 %rd33, %r42; shl.b64 %rd33, %rd33, 2; mov.u64 %rd26, s_mid; add.u64 %rd26, %rd26, %rd33;"#
        );
        if pass == 0 {
            s.push_str(
                "    st.shared.f32 [%rd26 +   0], %fa0;\n\
                 \x20   st.shared.f32 [%rd26 +  32], %fa2;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 128], %fa1;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 160], %fa3;\n",
            );
            let _ = writeln!(s, "{next_lbl}:\n    bar.sync 0;");
        } else {
            s.push_str(
                r#"    cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; mov.u64 %rd32, s_rw; add.u64 %rd32, %rd32, %rd33;
    ld.shared.f32 %fv0, [%rd32 + 0]; ld.shared.f32 %fv1, [%rd32 + 4];
    ld.shared.f32 %fg0, [%rd26 +   0];
    ld.shared.f32 %fg2, [%rd26 +  32];
    mov.f32 %fg1, 0.0; mov.f32 %fg3, 0.0;
    @%p5 ld.shared.f32 %fg1, [%rd26 + 128];
    @%p5 ld.shared.f32 %fg3, [%rd26 + 160];
    min.f32 %fg0, %fg0, %flim; min.f32 %fa0, %fa0, %flim; max.f32 %fa0, %fa0, %fnlim;
    mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;
    mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fa0; mul.rn.f32 %fx0, %fx0, %fv0;
    min.f32 %fg1, %fg1, %flim; min.f32 %fa1, %fa1, %flim; max.f32 %fa1, %fa1, %fnlim;
    mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;
    mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fa1; mul.rn.f32 %fx1, %fx1, %fv1;
    min.f32 %fg2, %fg2, %flim; min.f32 %fa2, %fa2, %flim; max.f32 %fa2, %fa2, %fnlim;
    mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;
    mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fa2; mul.rn.f32 %fx2, %fx2, %fv0;
    min.f32 %fg3, %fg3, %flim; min.f32 %fa3, %fa3, %flim; max.f32 %fa3, %fa3, %fnlim;
    mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;
    mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fa3; mul.rn.f32 %fx3, %fx3, %fv1;
    st.shared.f32 [%rd26 +   0], %fx0;
    st.shared.f32 [%rd26 +  32], %fx2;
    @%p5 st.shared.f32 [%rd26 + 128], %fx1;
    @%p5 st.shared.f32 [%rd26 + 160], %fx3;
"#,
            );
        }
    }
    let _ = writeln!(
        s,
        r#"L_{lbl}_SUB_N:
    bar.sync 0;
    add.u32 %r31, %r31, 1;
    bra L_{lbl}_SUB;

L_{lbl}_QUANT:
    mov.u32 %r40, %r12;
    shr.u32 %r41, %r3, 5;
    mov.u32 %r42, %ctaid.x;
L_{lbl}_QL:
    setp.ge.u32 %p10, %r40, %r9;
    @%p10 bra L_{lbl}_RET;
    shl.b32 %r38, %r40, 5; add.u32 %r38, %r38, %r13;
    cvt.u64.u32 %rd30, %r38; shl.b64 %rd30, %rd30, 2;
    mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;
    ld.shared.f32 %fx0, [%rd31];

    abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;
    shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mul.rn.f32 %fx3, %fx1, 0f3B124925;
    mov.b32 %r35, %fx3;
    shr.u32 %r36, %r35, 23; and.b32 %r36, %r36, 0xFF;
    and.b32 %r37, %r35, 0x007FFFFF;
    setp.ne.u32 %p11, %r37, 0; selp.u32 %r39, 1, 0, %p11;
    add.u32 %r36, %r36, %r39; max.u32 %r36, %r36, 1; min.u32 %r36, %r36, 253;
    sub.u32 %r39, 254, %r36; shl.b32 %r39, %r39, 23; mov.b32 %fv0, %r39;
    mul.rn.f32 %fv1, %fx0, %fv0;
    min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;
    cvt.u32.u16 %r43, %he0; and.b32 %r43, %r43, 0xFF;

    add.u32 %r38, %r10, %r40;
    mul.wide.u32 %rd32, %r38, %r3;
    add.u32 %r35, %r29, %r13; cvt.u64.u32 %rd33, %r35;
    add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;
    st.global.u8 [%rd32], %r43;

    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra L_{lbl}_QN;
    mul.wide.u32 %rd32, %r38, %r41;
    cvt.u64.u32 %rd33, %r42; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;
    st.global.u8 [%rd32], %r36;
L_{lbl}_QN:
    add.u32 %r40, %r40, 4;
    bra L_{lbl}_QL;

L_{lbl}_RET:
    ret;
}}
"#
    );
}

/// Wave-5 Fused Dual-Projection Native `sm_120a` FP8 `32x32 UE8M0` GEMM (`BM in {8, 32}`).
/// Executes BOTH `(wq1, ws1 -> out1[m, n1])` AND `(wq2, ws2 -> out2[m, n2])` in ONE launch
/// sharing the same input `(aq, as)` (`(wq_a, wkv)` = 128 CTAs; `(sw1, sw3)` = 288 >= 188 SMs!).
/// `n1 % 16 == 0`, `n2 % 16 == 0`, `K % 64 == 0`. `0-ULP` bit-identical to two separate launches!
fn emit_sm120_fp8_dual_gemm(s: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 32 { 5 } else { 3 };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let lbl = format!("S120DF8_{bm}");
    let mut extra_regs = String::new();
    if bm == 8 {
        extra_regs.push_str(
            "    .reg .u16  %nhsa, %nhsb;\n\
             \x20   .reg .b32  %u<4>, %ab<4>, %nv<4>, %nu<4>, %nab<4>;\n",
        );
    } else {
        extra_regs.push_str("    .reg .b32  %u<4>, %sfb_c;\n");
    }
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_fp8_b32_dual_gemm_sk4_bm{bm}_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq1,
    .param .u64 p_ws1,
    .param .u64 p_out1,
    .param .u32 p_n1,
    .param .u64 p_wq2,
    .param .u64 p_ws2,
    .param .u64 p_out2,
    .param .u32 p_n2,
    .param .u32 p_m,
    .param .u32 p_k
)
{{
    .shared .align 16 .b8 s_red[{s_red_bytes}];
    .reg .pred %p<15>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;
    .reg .u16  %hsa, %hsb;
{extra_regs}    .reg .u32  %r<36>;
    .reg .b32  %v<4>, %qt<2>, %qa<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<26>, %rd_a8, %rd_as8;
    .reg .f32  %fa<{acc_n}>, %fx<8>;"#
    );
    let _ = writeln!(
        s,
        r#"
    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r31, [p_n1];
    ld.param.u32 %r32, [p_n2];
    shr.u32 %r33, %r31, 4;                // nt1 = n1 / 16
    mov.u32 %r34, %ctaid.x;
    setp.lt.u32 %p14, %r34, %r33;
    @%p14 bra L_{lbl}_SEL1;
    ld.param.u64 %rd2, [p_wq2];
    ld.param.u64 %rd3, [p_ws2];
    ld.param.u64 %rd4, [p_out2];
    mov.u32 %r1, %r32;
    sub.u32 %r8, %r34, %r33; shl.b32 %r8, %r8, 4;
    bra L_{lbl}_SELDONE;
L_{lbl}_SEL1:
    ld.param.u64 %rd2, [p_wq1];
    ld.param.u64 %rd3, [p_ws1];
    ld.param.u64 %rd4, [p_out1];
    mov.u32 %r1, %r31;
    shl.b32 %r8, %r34, 4;
L_{lbl}_SELDONE:
    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;
    and.b32 %r5,  %r3, 31;
    shr.u32 %r6,  %r5, 2;
    and.b32 %r7,  %r5, 3;
    and.b32 %r30, %r7, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r7, 2; setp.ne.u32 %p_hi,  %r30, 0;

    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, {m_shift};
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_{lbl}_RET;

    sub.u32 %r19, %r0, %r9; min.u32 %r19, %r19, {bm};
    shr.u32 %r10, %r2, 6;
    shr.u32 %r11, %r2, 5;

    add.u32 %r14, %r8, %r6;
    add.u32 %r15, %r14, 8;
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 4; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r11; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p10, %r7, 0;
    setp.eq.u32 %p11, %r7, 1;
    and.pred %p12, %p10, %p2;
    and.pred %p13, %p11, %p3;
    or.pred %p4, %p12, %p13;

    add.u32 %r20, %r9, %r6;
    mul.wide.u32 %rd9,  %r20, %r2;  add.u64 %rd9,  %rd9, %rd5; add.u64 %rd9,  %rd0, %rd9;
    mul.wide.u32 %rd10, %r20, %r11; add.u64 %rd10, %rd1, %rd10;
    shl.b32 %r21, %r2,  3; cvt.u64.u32 %rd_a8,  %r21;
    shl.b32 %r22, %r11, 3; cvt.u64.u32 %rd_as8, %r22;"#
    );
    for st in 0..tiles {
        let off = st * 8;
        if st == 0 {
            s.push_str("    setp.lt.u32 %pr0, %r6, %r19; and.pred %psb0, %p10, %pr0;\n");
        } else {
            let _ = writeln!(
                s,
                "    add.u32 %r23, %r6, {off}; setp.lt.u32 %pr{st}, %r23, %r19; and.pred %psb{st}, %p10, %pr{st};"
            );
        }
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    if bm == 8 {
        let _ = writeln!(
            s,
            "    mov.u32 %r26, %r4;\n\
             \x20   setp.ge.u32 %p7, %r26, %r10;\n\
             \x20   @%p7 bra L_{lbl}_RED;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBA:\n\
             \x20   add.u32 %r26, %r26, 4;\n\
             \x20   setp.lt.u32 %p7, %r26, %r10;\n\
             \x20   @!%p7 bra L_{lbl}_KBA_C;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %nv0, 0; mov.b32 %nv1, 0; mov.b32 %nv2, 0; mov.b32 %nv3, 0;\n\
             \x20   mov.b32 %nu0, 0; mov.b32 %nu1, 0; mov.b32 %nu2, 0; mov.b32 %nu3, 0;\n\
             \x20   mov.b32 %nab0, 0; mov.b32 %nab1, 0; mov.b32 %nab2, 0; mov.b32 %nab3, 0;\n\
             \x20   mov.u16 %nhsa, 0; mov.u16 %nhsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%nv0, %nv1, %nv2, %nv3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%nu0, %nu1, %nu2, %nu3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %nhsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%nab0, %nab1, %nab2, %nab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %nhsb, [%rd17];\n\
             L_{lbl}_KBA_C:"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%ab0", "%ab1", "%ab2", "%ab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %hsa; cvt.u32.u16 %sfb, %hsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   @!%p7 bra L_{lbl}_RED;\n\
             \x20   add.u32 %r26, %r26, 4;\n\
             \x20   setp.lt.u32 %p7, %r26, %r10;\n\
             \x20   @!%p7 bra L_{lbl}_KBB_C;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.b32 %ab0, 0; mov.b32 %ab1, 0; mov.b32 %ab2, 0; mov.b32 %ab3, 0;\n\
             \x20   mov.u16 %hsa, 0; mov.u16 %hsb, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12;  @%p2   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12;  @%p3   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13;  @%p4   ld.global.nc.u16 %hsa, [%rd15];\n\
             \x20   add.u64 %rd16, %rd9, %rd12;  @%pr0  ld.global.nc.v4.u32 {{%ab0, %ab1, %ab2, %ab3}}, [%rd16];\n\
             \x20   add.u64 %rd17, %rd10, %rd13; @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n\
             L_{lbl}_KBB_C:"
        );
        emit_quad_transpose_4x4(s, "%nv0", "%nv1", "%nv2", "%nv3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        emit_quad_transpose_4x4(s, "%nu0", "%nu1", "%nu2", "%nu3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        emit_quad_transpose_4x4(s, "%nab0", "%nab1", "%nab2", "%nab3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    cvt.u32.u16 %sfa, %nhsa; cvt.u32.u16 %sfb, %nhsb;\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{0, 0}}, %sfb, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
             \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{1, 0}}, %sfb, {{1, 0}};\n\
             \x20   @%p7 bra L_{lbl}_KBA;\n\
             L_{lbl}_RED:"
        );
    } else {
        let _ = writeln!(
            s,
            "    mov.u32 %r26, %r4;\n\
             L_{lbl}_KB:\n\
             \x20   setp.ge.u32 %p7, %r26, %r10;\n\
             \x20   @%p7 bra L_{lbl}_RED;\n\
             \x20   shl.b32 %r27, %r26, 6; cvt.u64.u32 %rd12, %r27;\n\
             \x20   shl.b32 %r28, %r26, 1; cvt.u64.u32 %rd13, %r28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   mov.u16 %hsa, 0;\n\
             \x20   add.u64 %rd14, %rd6, %rd12; @%p2 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd14];\n\
             \x20   add.u64 %rd14, %rd7, %rd12; @%p3 ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd14];\n\
             \x20   add.u64 %rd15, %rd8, %rd13; @%p4 ld.global.nc.u16 %hsa, [%rd15];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
        s.push_str(
            "    add.u64 %rd16, %rd9,  %rd12;\n\
             \x20   add.u64 %rd17, %rd10, %rd13;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.u16 %hsb, 0;\n\
             \x20   @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd16];\n\
             \x20   @%psb0 ld.global.nc.u16 %hsb, [%rd17];\n",
        );
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        s.push_str("    cvt.u32.u16 %sfa, %hsa;\n");
        for st in 0..tiles {
            let a = st * 4;
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            s.push_str("    cvt.u32.u16 %sfb_c, %hsb;\n");
            if st + 1 < tiles {
                let nxt = st + 1;
                let _ = writeln!(
                    s,
                    "    add.u64 %rd16, %rd16, %rd_a8; add.u64 %rd17, %rd17, %rd_as8;\n\
                     \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                     \x20   mov.u16 %hsb, 0;\n\
                     \x20   @%pr{nxt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd16];\n\
                     \x20   @%psb{nxt} ld.global.nc.u16 %hsb, [%rd17];"
                );
            }
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{0, 0}}, %sfb_c, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{1, 0}}, %sfb_c, {{1, 0}};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(
            s,
            "    add.u32 %r26, %r26, 4;\n\
             \x20   bra L_{lbl}_KB;\n\
             L_{lbl}_RED:"
        );
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd18, s_red;\n\
         \x20   shl.b32 %r29, %r4, 9; shl.b32 %r30, %r5, 4; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd18, %rd19;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd19 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a, a + 1, a + 2, a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r31, %r4;\n\
         L_{lbl}_WR:\n\
         \x20   setp.ge.u32 %p7, %r31, {tiles}; @%p7 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r32, %r31, 11; add.u32 %r32, %r32, %r30;\n\
         \x20   cvt.u64.u32 %rd19, %r32; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd19 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd19 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   shl.b32 %r33, %r31, 3; shl.b32 %r34, %r7, 1; add.u32 %r33, %r33, %r34;\n\
         \x20   add.u32 %r34, %r33, 1;\n\
         \x20   setp.lt.u32 %p5, %r33, %r19; setp.lt.u32 %p6, %r34, %r19;\n\
         \x20   add.u32 %r33, %r9, %r33;\n\
         \x20   mul.wide.u32 %rd20, %r33, %r1; cvt.u64.u32 %rd21, %r14; add.u64 %rd20, %rd20, %rd21;\n\
         \x20   shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;\n\
         \x20   and.pred %p8, %p5, %p2; and.pred %p9, %p5, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa0;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa2;\n\
         \x20   cvt.u64.u32 %rd22, %r1; shl.b64 %rd22, %rd22, 2; add.u64 %rd20, %rd20, %rd22;\n\
         \x20   and.pred %p8, %p6, %p2; and.pred %p9, %p6, %p3;\n\
         \x20   @%p8 st.global.f32 [%rd20 +  0], %fa1;\n\
         \x20   @%p9 st.global.f32 [%rd20 + 32], %fa3;\n\
         \x20   add.u32 %r31, %r31, 4;\n\
         \x20   bra L_{lbl}_WR;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave-5 8-Warp Parallel `BM = 8` Routed MXFP4 MoE Gate+Up + SwiGLU + UE8M0 Quant (`block = 256`).
/// Eliminates the `sub = 0..2` serial loop (warps 0..3 -> cols 0..15, warps 4..7 -> cols 16..31 in parallel)
/// and runs all `m_rem <= 8` quantization warps in 1 parallel shot! `0-ULP` bit-identical to `gu_bm8` & `gu_bm32`.
fn emit_sm120_mxfp4_moe_gu_bm8_8w(s: &mut String) {
    let lbl = "S120GU8W";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm8_8w_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{{
    .shared .align 16 .b8  s_red[4096];
    .shared .align 16 .f32 s_mid[256];
    .shared .align 16 .f32 s_rw[8];
    .shared .align 16 .u64 s_aq_ptr[8];
    .shared .align 16 .u64 s_as_ptr[8];

    .reg .pred %p<15>, %p_odd, %p_hi, %pr0, %psb0;
    .reg .b16  %he0;
    .reg .u32  %r<46>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<36>;
    .reg .f32  %fa<4>, %fg<4>, %fx<8>, %fv<2>, %flim, %fnlim;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 3;

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9,  %r8, %r6; min.u32 %r9, %r9, 8;
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r44, %r11, 5;          // global warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1 (0 = cols 0..15, 1 = cols 16..31)
    and.b32 %r12, %r44, 3;          // kw 0..3 (Split-K4 slice within wg!)
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3
    and.b32 %r30, %r15, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r15, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r14, 2; shr.u32 %r31, %r15, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r18, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r19, %r2, 1;           // K / 2
    shr.u32 %r20, %r2, 7;           // k128_total = K / 128

    setp.lt.u32 %p1, %r11, 8;
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r11, %r9;
    sub.u32 %r16, %r9, 1; min.u32 %r17, %r11, %r16; add.u32 %r17, %r10, %r17;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.u32 %r23, [%rd15];
    mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd15];
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_rw; add.u64 %rd17, %rd17, %rd16; st.shared.f32 [%rd17], %fv0;
    mul.wide.u32 %rd14, %r23, %r2;  add.u64 %rd14, %rd0, %rd14;
    mul.wide.u32 %rd15, %r23, %r18; add.u64 %rd15, %rd1, %rd15;
    shl.b64 %rd16, %rd16, 1;
    mov.u64 %rd17, s_aq_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd14;
    mov.u64 %rd17, s_as_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd15;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r24, %r15, 4; cvt.u64.u32 %rd19, %r24; // 16*t
    setp.eq.u32 %p12, %r15, 0;
    setp.lt.u32 %p13, %r15, 2;
    setp.lt.u32 %pr0, %r14, %r9; and.pred %psb0, %p12, %pr0;
    cvt.u64.u32 %rd20, %r14; shl.b64 %rd20, %rd20, 3;
    mov.u64 %rd21, s_aq_ptr; add.u64 %rd21, %rd21, %rd20;
    mov.u64 %rd22, s_as_ptr; add.u64 %rd22, %rd22, %rd20;

    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;  // col_base = cta.x * 32
    shl.b32 %r32, %r45, 4;                          // wg_col_off = wg * 16
    add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14; // row0
    add.u32 %r34, %r33, 8;                              // row1
    mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd19;
    mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd19;
    selp.u32 %r30, %r33, %r34, %p12;
    mul.wide.u32 %rd25, %r30, %r18;"#
    );
    for pass in 0..2 {
        let (wq_r, ws_r, ptag, next_lbl) = if pass == 0 {
            ("%rd10", "%rd11", "P1", format!("L_{lbl}_P2_BEGIN"))
        } else {
            ("%rd12", "%rd13", "P2", format!("L_{lbl}_QUANT"))
        };
        let _ = writeln!(
            s,
            "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             \x20   mov.u32 %r35, %r12;\n\
             L_{lbl}_{ptag}_KB:\n\
             \x20   setp.ge.u32 %p7, %r35, %r20;\n\
             \x20   @%p7 bra L_{lbl}_{ptag}_RED;\n\
             \x20   shl.b32 %r36, %r35, 6; cvt.u64.u32 %rd27, %r36;\n\
             \x20   shl.b32 %r37, %r35, 7; cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd28, %rd19;\n\
             \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;\n\
             \x20   add.u64 %rd30, {wq_r}, %rd23; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
             \x20   add.u64 %rd30, {wq_r}, %rd24; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
             \x20   mov.b32 %sfa, 0;\n\
             \x20   add.u64 %rd31, {ws_r}, %rd25; add.u64 %rd31, %rd31, %rd29; @%p13 ld.global.nc.u32 %sfa, [%rd31];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
        for half in 0..2 {
            let a_off = half * 64;
            let q0 = half * 2;
            let q1 = q0 + 1;
            let _ = writeln!(
                s,
                "    ld.shared.u64 %rd32, [%rd21]; add.u64 %rd32, %rd32, %rd28;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 + {a_off}];\n\
                 \x20   mov.b32 %sfb, 0;\n\
                 \x20   @%psb0 ld.shared.u64 %rd32, [%rd22];\n\
                 \x20   @%psb0 add.u64 %rd32, %rd32, %rd29;\n\
                 \x20   @%psb0 ld.global.nc.u32 %sfb, [%rd32];"
            );
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{{q0}, 0}}, %sfb, {{{q0}, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa0, %fa1, %fa2, %fa3}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa0, %fa1, %fa2, %fa3}}, %sfa, {{{q1}, 0}}, %sfb, {{{q1}, 0}};"
            );
        }
        let _ = writeln!(
            s,
            r#"    add.u32 %r35, %r35, 4;
    bra L_{lbl}_{ptag}_KB;
L_{lbl}_{ptag}_RED:
    mov.u64 %rd30, s_red;
    shl.b32 %r38, %r44, 9; shl.b32 %r39, %r13, 4; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;
    st.shared.v4.f32 [%rd31], {{%fa0, %fa1, %fa2, %fa3}};
    bar.sync 0;
    setp.ne.u32 %p9, %r12, 0;
    @%p9 bra {next_lbl};
    shl.b32 %r40, %r15, 1;
    setp.ge.u32 %p4, %r40, %r9;
    @%p4 bra {next_lbl};
    shl.b32 %r38, %r45, 11; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;
    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd31 +    0];
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 + 1024];
    ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd31 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    add.u32 %r41, %r40, 1;
    setp.lt.u32 %p5, %r41, %r9;
    shl.b32 %r42, %r40, 5; add.u32 %r42, %r42, %r32; add.u32 %r42, %r42, %r14;
    cvt.u64.u32 %rd33, %r42; shl.b64 %rd33, %rd33, 2; mov.u64 %rd26, s_mid; add.u64 %rd26, %rd26, %rd33;"#
        );
        if pass == 0 {
            let _ = writeln!(
                s,
                "    st.shared.f32 [%rd26 +   0], %fa0;\n\
                 \x20   st.shared.f32 [%rd26 +  32], %fa2;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 128], %fa1;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 160], %fa3;\n\
                 {next_lbl}:\n\
                 \x20   bar.sync 0;"
            );
        } else {
            let _ = writeln!(
                s,
                r#"    cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; mov.u64 %rd32, s_rw; add.u64 %rd32, %rd32, %rd33;
    ld.shared.f32 %fv0, [%rd32 + 0]; ld.shared.f32 %fv1, [%rd32 + 4];
    ld.shared.f32 %fg0, [%rd26 +   0];
    ld.shared.f32 %fg2, [%rd26 +  32];
    mov.f32 %fg1, 0.0; mov.f32 %fg3, 0.0;
    @%p5 ld.shared.f32 %fg1, [%rd26 + 128];
    @%p5 ld.shared.f32 %fg3, [%rd26 + 160];
    min.f32 %fg0, %fg0, %flim; min.f32 %fa0, %fa0, %flim; max.f32 %fa0, %fa0, %fnlim;
    mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;
    mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fa0; mul.rn.f32 %fx0, %fx0, %fv0;
    min.f32 %fg1, %fg1, %flim; min.f32 %fa1, %fa1, %flim; max.f32 %fa1, %fa1, %fnlim;
    mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;
    mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fa1; mul.rn.f32 %fx1, %fx1, %fv1;
    min.f32 %fg2, %fg2, %flim; min.f32 %fa2, %fa2, %flim; max.f32 %fa2, %fa2, %fnlim;
    mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;
    mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fa2; mul.rn.f32 %fx2, %fx2, %fv0;
    min.f32 %fg3, %fg3, %flim; min.f32 %fa3, %fa3, %flim; max.f32 %fa3, %fa3, %fnlim;
    mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;
    mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fa3; mul.rn.f32 %fx3, %fx3, %fv1;
    st.shared.f32 [%rd26 +   0], %fx0;
    st.shared.f32 [%rd26 +  32], %fx2;
    @%p5 st.shared.f32 [%rd26 + 128], %fx1;
    @%p5 st.shared.f32 [%rd26 + 160], %fx3;
L_{lbl}_QUANT:
    bar.sync 0;
    setp.ge.u32 %p10, %r44, %r9;
    @%p10 bra L_{lbl}_RET;
    shr.u32 %r41, %r3, 5;
    mov.u32 %r42, %ctaid.x;
    shl.b32 %r38, %r44, 5; add.u32 %r38, %r38, %r13;
    cvt.u64.u32 %rd30, %r38; shl.b64 %rd30, %rd30, 2;
    mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;
    ld.shared.f32 %fx0, [%rd31];

    abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;
    shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mul.rn.f32 %fx3, %fx1, 0f3B124925;
    mov.b32 %r35, %fx3;
    shr.u32 %r36, %r35, 23; and.b32 %r36, %r36, 0xFF;
    and.b32 %r37, %r35, 0x007FFFFF;
    setp.ne.u32 %p11, %r37, 0; selp.u32 %r39, 1, 0, %p11;
    add.u32 %r36, %r36, %r39; max.u32 %r36, %r36, 1; min.u32 %r36, %r36, 253;
    sub.u32 %r39, 254, %r36; shl.b32 %r39, %r39, 23; mov.b32 %fv0, %r39;
    mul.rn.f32 %fv1, %fx0, %fv0;
    min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;
    cvt.u32.u16 %r43, %he0; and.b32 %r43, %r43, 0xFF;

    add.u32 %r38, %r10, %r44;
    mul.wide.u32 %rd32, %r38, %r3;
    add.u32 %r35, %r29, %r13; cvt.u64.u32 %rd33, %r35;
    add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;
    st.global.u8 [%rd32], %r43;

    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra L_{lbl}_RET;
    mul.wide.u32 %rd32, %r38, %r41;
    cvt.u64.u32 %rd33, %r42; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;
    st.global.u8 [%rd32], %r36;
L_{lbl}_RET:
    ret;
}}
"#
            );
        }
    }
}

/// Wave-6 8-Warp Parallel `BM = 32` Routed MXFP4 MoE Gate+Up + SwiGLU + UE8M0 Quant (`block = 256`).
/// Formally verified in `proofs/Dsv41PcieRoofline.lean` Theorem 34 (`s_red[16384]` disjoint halves,
/// `21,120 B <= 48 KiB` SMEM -> 4 CTAs/SM = 32 warps/SM): eliminates the `sub = 0..2` serial loop
/// (warps 0..3 -> cols 0..15, warps 4..7 -> cols 16..31 in parallel), runs all 8 warps active in
/// reduction & quantization, hoists concurrent loads, and preserves exact `0-ULP` bit-identity!
fn emit_sm120_mxfp4_moe_gu_bm32_8w(s: &mut String) {
    let lbl = "S120GU32W";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{{
    .shared .align 16 .b8  s_red[16384];
    .shared .align 16 .f32 s_mid[1024];
    .shared .align 16 .f32 s_rw[32];
    .shared .align 16 .u64 s_aq_ptr[32];
    .shared .align 16 .u64 s_as_ptr[32];

    .reg .pred %p<15>, %p_odd, %p_hi, %pst<4>, %pr<4>, %psb<4>;
    .reg .b16  %he0;
    .reg .u32  %r<46>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfb, %sfb_c;
    .reg .u64  %rd<36>;
    .reg .f32  %fa<16>, %fg<4>, %fx<8>, %fv<2>, %flim, %fnlim;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 5;

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9,  %r8, %r6; min.u32 %r9, %r9, 32;
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r44, %r11, 5;          // g_warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1 (0 = cols 0..15, 1 = cols 16..31)
    and.b32 %r12, %r44, 3;          // kw 0..3 (Split-K4 slice within wg)
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3
    and.b32 %r30, %r15, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r15, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r14, 2; shr.u32 %r31, %r15, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r18, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r19, %r2, 1;           // K / 2
    shr.u32 %r20, %r2, 7;           // k128_total = K / 128

    setp.lt.u32 %p1, %r11, 32;
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r11, %r9;
    sub.u32 %r16, %r9, 1; min.u32 %r17, %r11, %r16; add.u32 %r17, %r10, %r17;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.u32 %r23, [%rd15];
    mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd15];
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_rw; add.u64 %rd17, %rd17, %rd16; st.shared.f32 [%rd17], %fv0;
    mul.wide.u32 %rd14, %r23, %r2;  add.u64 %rd14, %rd0, %rd14;
    mul.wide.u32 %rd15, %r23, %r18; add.u64 %rd15, %rd1, %rd15;
    shl.b64 %rd16, %rd16, 1;
    mov.u64 %rd17, s_aq_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd14;
    mov.u64 %rd17, s_as_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd15;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r24, %r15, 4; cvt.u64.u32 %rd19, %r24; // 16*t
    setp.eq.u32 %p12, %r15, 0;
    setp.lt.u32 %p13, %r15, 2;
    cvt.u64.u32 %rd20, %r14; shl.b64 %rd20, %rd20, 3;
    mov.u64 %rd21, s_aq_ptr; add.u64 %rd21, %rd21, %rd20;
    mov.u64 %rd22, s_as_ptr; add.u64 %rd22, %rd22, %rd20;"#
    );
    for st in 0..4usize {
        let th = st * 8;
        let _ = writeln!(
            s,
            "    setp.gt.u32 %pst{st}, %r9, {th};\n\
             \x20   add.u32 %r23, %r14, {th}; setp.lt.u32 %pr{st}, %r23, %r9; and.pred %psb{st}, %p12, %pr{st};"
        );
    }
    let _ = writeln!(
        s,
        "    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;  // col_base = cta.x * 32\n\
         \x20   shl.b32 %r32, %r45, 4;                          // wg_col_off = wg * 16\n\
         \x20   add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14; // row0\n\
         \x20   add.u32 %r34, %r33, 8;                              // row1\n\
         \x20   mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd19;\n\
         \x20   mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd19;\n\
         \x20   selp.u32 %r30, %r33, %r34, %p12;\n\
         \x20   mul.wide.u32 %rd25, %r30, %r18;"
    );
    for pass in 0..2 {
        let (wq_r, ws_r, ptag, next_lbl) = if pass == 0 {
            ("%rd10", "%rd11", "P1", format!("L_{lbl}_P2_BEGIN"))
        } else {
            ("%rd12", "%rd13", "P2", format!("L_{lbl}_QUANT"))
        };
        for i in 0..16 {
            let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
        }
        let _ = writeln!(
            s,
            "    mov.u32 %r35, %r12;\n\
             L_{lbl}_{ptag}_KB:\n\
             \x20   setp.ge.u32 %p7, %r35, %r20;\n\
             \x20   @%p7 bra L_{lbl}_{ptag}_RED;\n\
             \x20   shl.b32 %r36, %r35, 6; cvt.u64.u32 %rd27, %r36;\n\
             \x20   shl.b32 %r37, %r35, 7; cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd28, %rd19;\n\
             \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;\n\
             \x20   add.u64 %rd30, {wq_r}, %rd23; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
             \x20   add.u64 %rd30, {wq_r}, %rd24; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
             \x20   mov.b32 %sfa, 0;\n\
             \x20   add.u64 %rd31, {ws_r}, %rd25; add.u64 %rd31, %rd31, %rd29; @%p13 ld.global.nc.u32 %sfa, [%rd31];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
        for half in 0..2 {
            let a_off = half * 64;
            let q0 = half * 2;
            let q1 = q0 + 1;
            let _ = writeln!(
                s,
                "    ld.shared.u64 %rd32, [%rd21]; add.u64 %rd32, %rd32, %rd28;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 + {a_off}];\n\
                 \x20   mov.b32 %sfb, 0;\n\
                 \x20   @%psb0 ld.shared.u64 %rd32, [%rd22];\n\
                 \x20   @%psb0 add.u64 %rd32, %rd32, %rd29;\n\
                 \x20   @%psb0 ld.global.nc.u32 %sfb, [%rd32];"
            );
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
            for st in 0..4usize {
                let a = st * 4;
                if st > 0 {
                    let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_{ptag}_H{half}_DONE;");
                }
                emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
                s.push_str("    mov.b32 %sfb_c, %sfb;\n");
                if st + 1 < 4 {
                    let nxt = st + 1;
                    let nxt_off = nxt * 64;
                    let _ = writeln!(
                        s,
                        "    ld.shared.u64 %rd32, [%rd21 + {nxt_off}]; add.u64 %rd32, %rd32, %rd28;\n\
                         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                         \x20   @%pr{nxt} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 + {a_off}];\n\
                         \x20   mov.b32 %sfb, 0;\n\
                         \x20   @%psb{nxt} ld.shared.u64 %rd32, [%rd22 + {nxt_off}];\n\
                         \x20   @%psb{nxt} add.u64 %rd32, %rd32, %rd29;\n\
                         \x20   @%psb{nxt} ld.global.nc.u32 %sfb, [%rd32];"
                    );
                }
                let _ = writeln!(
                    s,
                    "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb_c, {{{q0}, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb_c, {{{q1}, 0}};",
                    a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
                );
            }
            let _ = writeln!(s, "L_{lbl}_{ptag}_H{half}_DONE:");
        }
        let _ = writeln!(
            s,
            r#"    add.u32 %r35, %r35, 4;
    bra L_{lbl}_{ptag}_KB;
L_{lbl}_{ptag}_RED:
    mov.u64 %rd30, s_red;
    shl.b32 %r38, %r45, 13; shl.b32 %r39, %r12, 9; add.u32 %r38, %r38, %r39;
    shl.b32 %r39, %r13, 4; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;
    st.shared.v4.f32 [%rd31 +    0], {{%fa0,  %fa1,  %fa2,  %fa3}};
    st.shared.v4.f32 [%rd31 + 2048], {{%fa4,  %fa5,  %fa6,  %fa7}};
    st.shared.v4.f32 [%rd31 + 4096], {{%fa8,  %fa9,  %fa10, %fa11}};
    st.shared.v4.f32 [%rd31 + 6144], {{%fa12, %fa13, %fa14, %fa15}};
    bar.sync 0;
    shl.b32 %r40, %r12, 3; shl.b32 %r41, %r15, 1; add.u32 %r40, %r40, %r41;
    setp.ge.u32 %p4, %r40, %r9;
    @%p4 bra {next_lbl};
    shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r39;
    cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;
    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd31 +    0];
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 + 1024];
    ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd31 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    add.u32 %r41, %r40, 1;
    setp.lt.u32 %p5, %r41, %r9;
    shl.b32 %r42, %r40, 5; add.u32 %r42, %r42, %r32; add.u32 %r42, %r42, %r14;
    cvt.u64.u32 %rd33, %r42; shl.b64 %rd33, %rd33, 2; mov.u64 %rd26, s_mid; add.u64 %rd26, %rd26, %rd33;"#
        );
        if pass == 0 {
            let _ = writeln!(
                s,
                "    st.shared.f32 [%rd26 +   0], %fa0;\n\
                 \x20   st.shared.f32 [%rd26 +  32], %fa2;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 128], %fa1;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 160], %fa3;\n\
                 {next_lbl}:\n\
                 \x20   bar.sync 0;"
            );
        } else {
            let _ = writeln!(
                s,
                r#"    cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; mov.u64 %rd32, s_rw; add.u64 %rd32, %rd32, %rd33;
    ld.shared.f32 %fv0, [%rd32 + 0]; ld.shared.f32 %fv1, [%rd32 + 4];
    ld.shared.f32 %fg0, [%rd26 +   0];
    ld.shared.f32 %fg2, [%rd26 +  32];
    mov.f32 %fg1, 0.0; mov.f32 %fg3, 0.0;
    @%p5 ld.shared.f32 %fg1, [%rd26 + 128];
    @%p5 ld.shared.f32 %fg3, [%rd26 + 160];
    min.f32 %fg0, %fg0, %flim; min.f32 %fa0, %fa0, %flim; max.f32 %fa0, %fa0, %fnlim;
    mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;
    mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fa0; mul.rn.f32 %fx0, %fx0, %fv0;
    min.f32 %fg1, %fg1, %flim; min.f32 %fa1, %fa1, %flim; max.f32 %fa1, %fa1, %fnlim;
    mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;
    mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fa1; mul.rn.f32 %fx1, %fx1, %fv1;
    min.f32 %fg2, %fg2, %flim; min.f32 %fa2, %fa2, %flim; max.f32 %fa2, %fa2, %fnlim;
    mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;
    mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fa2; mul.rn.f32 %fx2, %fx2, %fv0;
    min.f32 %fg3, %fg3, %flim; min.f32 %fa3, %fa3, %flim; max.f32 %fa3, %fa3, %fnlim;
    mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;
    mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fa3; mul.rn.f32 %fx3, %fx3, %fv1;
    st.shared.f32 [%rd26 +   0], %fx0;
    st.shared.f32 [%rd26 +  32], %fx2;
    @%p5 st.shared.f32 [%rd26 + 128], %fx1;
    @%p5 st.shared.f32 [%rd26 + 160], %fx3;
L_{lbl}_QUANT:
    bar.sync 0;
    mov.u32 %r40, %r44;
    shr.u32 %r41, %r3, 5;
    mov.u32 %r42, %ctaid.x;
L_{lbl}_QL:
    setp.ge.u32 %p10, %r40, %r9;
    @%p10 bra L_{lbl}_RET;
    shl.b32 %r38, %r40, 5; add.u32 %r38, %r38, %r13;
    cvt.u64.u32 %rd30, %r38; shl.b64 %rd30, %rd30, 2;
    mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;
    ld.shared.f32 %fx0, [%rd31];

    abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;
    shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mul.rn.f32 %fx3, %fx1, 0f3B124925;
    mov.b32 %r35, %fx3;
    shr.u32 %r36, %r35, 23; and.b32 %r36, %r36, 0xFF;
    and.b32 %r37, %r35, 0x007FFFFF;
    setp.ne.u32 %p11, %r37, 0; selp.u32 %r39, 1, 0, %p11;
    add.u32 %r36, %r36, %r39; max.u32 %r36, %r36, 1; min.u32 %r36, %r36, 253;
    sub.u32 %r39, 254, %r36; shl.b32 %r39, %r39, 23; mov.b32 %fv0, %r39;
    mul.rn.f32 %fv1, %fx0, %fv0;
    min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;
    cvt.u32.u16 %r43, %he0; and.b32 %r43, %r43, 0xFF;

    add.u32 %r38, %r10, %r40;
    mul.wide.u32 %rd32, %r38, %r3;
    add.u32 %r35, %r29, %r13; cvt.u64.u32 %rd33, %r35;
    add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;
    st.global.u8 [%rd32], %r43;

    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra L_{lbl}_QN;
    mul.wide.u32 %rd32, %r38, %r41;
    cvt.u64.u32 %rd33, %r42; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;
    st.global.u8 [%rd32], %r36;
L_{lbl}_QN:
    add.u32 %r40, %r40, 8;
    bra L_{lbl}_QL;

L_{lbl}_RET:
    ret;
}}
"#
            );
        }
    }
}

/// Wave-8 Single-Pass Fused-W1W3 + Cooperative Pre-Transposed SMEM-Shared `BM = 32` Native `sm_120a`
/// Routed MXFP4 MoE Gate+Up + SwiGLU + UE8M0 Quant (`block = 256`, Lean 4 Theorem 48).
/// - Aliases `s_red[16384]` as `s_act[4][4][2][32][16B]` (`0` extra SMEM; total `21,632 B <= 48 KiB`, `4` CTAs/SM).
/// - Cooperative load (`wg=0` loads rows `0..15`, `wg=1` loads rows `16..31`) pre-transposes activations ONCE
///   before `st.shared.v4.b32`, then BOTH WGs execute BOTH `w1` and `w3` from `s_act` in ONE pass over K!
/// - Cuts global activation loads, `s_aq_ptr` lookups, and `emit_quad_transpose_4x4` **`4x`**!
/// - Uniform `k_step` loop guarantees 100% deadlock-free `bar.sync 0` for any `K % 128 == 0` and **`0-ULP`** exactness!
fn emit_sm120_mxfp4_moe_gu_bm32_8w_fused(s: &mut String) {
    let lbl = "S120GU32F";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_fused_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{{
    .shared .align 16 .b8  s_red[16384];
    .shared .align 16 .f32 s_mid[1024];
    .shared .align 16 .u32 s_as_tile[128];
    .shared .align 16 .f32 s_rw[32];
    .shared .align 16 .u64 s_aq_ptr[32];
    .shared .align 16 .u64 s_as_ptr[32];

    .reg .pred %p<18>, %p_odd, %p_hi, %p_c, %pst<4>, %plst<2>, %prl<2>, %psbl<2>;
    .reg .b16  %he0;
    .reg .u32  %r<50>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<38>, %rd_sact, %rd_sact_w, %rd_sasc, %rd_sasc_w;
    .reg .f32  %fg<16>, %fu<16>, %fx<8>, %fv<2>, %flim, %fnlim;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 5;

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9,  %r8, %r6; min.u32 %r9, %r9, 32;
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r44, %r11, 5;          // g_warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1 (0 = cols 0..15 / load rows 0..15, 1 = cols 16..31 / load rows 16..31)
    and.b32 %r12, %r44, 3;          // kw 0..3
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3
    and.b32 %r30, %r15, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r15, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r14, 2; shr.u32 %r31, %r15, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r18, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r19, %r2, 1;           // K / 2
    shr.u32 %r20, %r2, 7;           // k128_total = K / 128

    setp.lt.u32 %p1, %r11, 32;
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r11, %r9;
    sub.u32 %r16, %r9, 1; min.u32 %r17, %r11, %r16; add.u32 %r17, %r10, %r17;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.u32 %r23, [%rd15];
    mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd15];
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_rw; add.u64 %rd17, %rd17, %rd16; st.shared.f32 [%rd17], %fv0;
    mul.wide.u32 %rd14, %r23, %r2;  add.u64 %rd14, %rd0, %rd14;
    mul.wide.u32 %rd15, %r23, %r18; add.u64 %rd15, %rd1, %rd15;
    shl.b64 %rd16, %rd16, 1;
    mov.u64 %rd17, s_aq_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd14;
    mov.u64 %rd17, s_as_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd15;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r24, %r15, 4; cvt.u64.u32 %rd19, %r24; // 16*t
    setp.eq.u32 %p12, %r15, 0;
    setp.lt.u32 %p13, %r15, 2;

    // Cooperative load pointer bases: wg=0 loads rows [0..15], wg=1 loads rows [16..31]
    shl.b32 %r46, %r45, 4;                          // wg * 16
    add.u32 %r47, %r46, %r14;                       // wg*16 + g
    cvt.u64.u32 %rd20, %r47; shl.b64 %rd20, %rd20, 3;
    mov.u64 %rd21, s_aq_ptr; add.u64 %rd21, %rd21, %rd20;
    mov.u64 %rd22, s_as_ptr; add.u64 %rd22, %rd22, %rd20;
    setp.gt.u32 %plst0, %r9, %r46;
    add.u32 %r23, %r46, 8; setp.gt.u32 %plst1, %r9, %r23;
    setp.lt.u32 %prl0, %r47, %r9; and.pred %psbl0, %p12, %prl0;
    add.u32 %r23, %r47, 8; setp.lt.u32 %prl1, %r23, %r9; and.pred %psbl1, %p12, %prl1;

    // SMEM aliased s_act[kw][st][half][lane] inside s_red[16384] and s_as_tile[kw][st*8+g]
    mov.u64 %rd_sact, s_red;
    shl.b32 %r25, %r12, 12; shl.b32 %r26, %r13, 4; add.u32 %r25, %r25, %r26;
    cvt.u64.u32 %rd26, %r25; add.u64 %rd_sact, %rd_sact, %rd26;
    shl.b32 %r25, %r45, 11; cvt.u64.u32 %rd26, %r25; add.u64 %rd_sact_w, %rd_sact, %rd26;

    mov.u64 %rd_sasc, s_as_tile;
    shl.b32 %r25, %r12, 7; shl.b32 %r26, %r14, 2; add.u32 %r25, %r25, %r26;
    cvt.u64.u32 %rd26, %r25; add.u64 %rd_sasc, %rd_sasc, %rd26;
    shl.b32 %r25, %r45, 6; cvt.u64.u32 %rd26, %r25; add.u64 %rd_sasc_w, %rd_sasc, %rd26;"#
    );
    for st in 0..4usize {
        let th = st * 8;
        let _ = writeln!(s, "    setp.gt.u32 %pst{st}, %r9, {th};");
    }
    let _ = writeln!(
        s,
        "    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;  // col_base = cta.x * 32\n\
         \x20   shl.b32 %r32, %r45, 4;                          // wg_col_off = wg * 16\n\
         \x20   add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14; // row0\n\
         \x20   add.u32 %r34, %r33, 8;                              // row1\n\
         \x20   mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd19;\n\
         \x20   mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd19;\n\
         \x20   selp.u32 %r30, %r33, %r34, %p12;\n\
         \x20   mul.wide.u32 %rd25, %r30, %r18;"
    );
    for i in 0..16 {
        let _ = writeln!(s, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    // Uniform k_step loop (0, 4, 8, ...) so ALL 8 warps hit every bar.sync 0!
    let _ = writeln!(
        s,
        "    mov.u32 %r48, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r48, %r20;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   add.u32 %r35, %r48, %r12;                       // c = k_step + kw\n\
         \x20   setp.lt.u32 %p_c, %r35, %r20;\n\
         \x20   @!%p_c bra L_{lbl}_LOAD_DONE;\n\
         \x20   shl.b32 %r37, %r35, 7; cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd28, %rd19;\n\
         \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;"
    );
    // Cooperative pre-transposed activation load into s_act (2 subtiles per WG)
    for lst in 0..2usize {
        let ptr_off = lst * 64;
        let sact_off0 = lst * 1024;
        let sact_off1 = sact_off0 + 512;
        let sasc_off = lst * 32;
        let _ = writeln!(
            s,
            "    @!%plst{lst} bra L_{lbl}_LOAD_DONE;\n\
             \x20   ld.shared.u64 %rd32, [%rd21 + {ptr_off}]; add.u64 %rd32, %rd32, %rd28;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   @%prl{lst} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 +  0];\n\
             \x20   @%prl{lst} ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd32 + 64];\n\
             \x20   mov.b32 %sfb, 0;\n\
             \x20   @%psbl{lst} ld.shared.u64 %rd33, [%rd22 + {ptr_off}];\n\
             \x20   @%psbl{lst} add.u64 %rd33, %rd33, %rd29;\n\
             \x20   @%psbl{lst} ld.global.nc.u32 %sfb, [%rd33];\n\
             \x20   @%p12 st.shared.u32 [%rd_sasc_w + {sasc_off}], %sfb;"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    st.shared.v4.b32 [%rd_sact_w + {sact_off0}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
        );
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    st.shared.v4.b32 [%rd_sact_w + {sact_off1}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_LOAD_DONE:\n\
         \x20   @%p_c shl.b32 %r36, %r35, 6;\n\
         \x20   @%p_c cvt.u64.u32 %rd27, %r36;\n\
         \x20   @%p_c add.u64 %rd30, %rd10, %rd23;\n\
         \x20   @%p_c add.u64 %rd30, %rd30, %rd27;\n\
         \x20   @%p_c ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
         \x20   @%p_c add.u64 %rd30, %rd10, %rd24;\n\
         \x20   @%p_c add.u64 %rd30, %rd30, %rd27;\n\
         \x20   @%p_c ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
         \x20   mov.b32 %sfa, 0; and.pred %p14, %p_c, %p13;\n\
         \x20   @%p14 add.u64 %rd31, %rd11, %rd25;\n\
         \x20   @%p14 add.u64 %rd31, %rd31, %rd29;\n\
         \x20   @%p14 ld.global.nc.u32 %sfa, [%rd31];\n\
         \x20   bar.sync 0;\n\
         \x20   @!%p_c bra L_{lbl}_STEP_END;"
    );
    // Pipelined single-pass compute: transpose w1, hoist w3 global loads BEFORE w1's 16 MMAs
    // (100% hiding w3's ~400-cycle GDDR7 latency behind w1 Tensor Core execution!), then run w3!
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
    let _ = writeln!(
        s,
        "    add.u64 %rd30, %rd12, %rd23; add.u64 %rd30, %rd30, %rd27;\n\
         \x20   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
         \x20   add.u64 %rd30, %rd12, %rd24; add.u64 %rd30, %rd30, %rd27;\n\
         \x20   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
         \x20   mov.b32 %sfa_w3, 0;\n\
         \x20   add.u64 %rd31, %rd13, %rd25; add.u64 %rd31, %rd31, %rd29; @%p13 ld.global.nc.u32 %sfa_w3, [%rd31];"
    );
    for &(acc_pfx, sfa_reg, wtag) in &[("fg", "%sfa", "W1"), ("fu", "%sfa_w3", "W3")] {
        if wtag == "W3" {
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
            emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
        }
        for half in 0..2usize {
            let q0 = half * 2;
            let q1 = q0 + 1;
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
            for st in 0..4usize {
                let a = st * 4;
                let sact_off = st * 1024 + half * 512;
                let sasc_off = st * 32;
                if st > 0 {
                    let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_{wtag}_H{half}_DONE;");
                }
                let _ = writeln!(
                    s,
                    "    ld.shared.v4.b32 {{%b0_0, %b1_0, %b0_1, %b1_1}}, [%rd_sact + {sact_off}];\n\
                     \x20   mov.b32 %sfb, 0; @%p12 ld.shared.u32 %sfb, [%rd_sasc + {sasc_off}];\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%{acc_pfx}{a0}, %{acc_pfx}{a1}, %{acc_pfx}{a2}, %{acc_pfx}{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%{acc_pfx}{a0}, %{acc_pfx}{a1}, %{acc_pfx}{a2}, %{acc_pfx}{a3}}}, {sfa_reg}, {{{q0}, 0}}, %sfb, {{{q0}, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%{acc_pfx}{a0}, %{acc_pfx}{a1}, %{acc_pfx}{a2}, %{acc_pfx}{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%{acc_pfx}{a0}, %{acc_pfx}{a1}, %{acc_pfx}{a2}, %{acc_pfx}{a3}}}, {sfa_reg}, {{{q1}, 0}}, %sfb, {{{q1}, 0}};",
                    a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
                );
            }
            let _ = writeln!(s, "L_{lbl}_{wtag}_H{half}_DONE:");
        }
    }
    let _ = writeln!(
        s,
        "L_{lbl}_STEP_END:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r48, %r48, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd30, s_red;\n\
         \x20   shl.b32 %r38, %r45, 13; shl.b32 %r39, %r12, 9; add.u32 %r38, %r38, %r39;\n\
         \x20   shl.b32 %r39, %r13, 4; add.u32 %r38, %r38, %r39;\n\
         \x20   cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;\n\
         \x20   st.shared.v4.f32 [%rd31 +    0], {{%fg0,  %fg1,  %fg2,  %fg3}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 2048], {{%fg4,  %fg5,  %fg6,  %fg7}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 4096], {{%fg8,  %fg9,  %fg10, %fg11}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 6144], {{%fg12, %fg13, %fg14, %fg15}};\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r40, %r12, 3; shl.b32 %r41, %r15, 1; add.u32 %r40, %r40, %r41;\n\
         \x20   setp.ge.u32 %p4, %r40, %r9;\n\
         \x20   @%p4 bra L_{lbl}_P2_RED;\n\
         \x20   shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r39;\n\
         \x20   cvt.u64.u32 %rd35, %r38; add.u64 %rd35, %rd30, %rd35;\n\
         \x20   ld.shared.v4.f32 {{%fg0, %fg1, %fg2, %fg3}}, [%rd35 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 +  512];\n\
         \x20   add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1;\n\
         \x20   add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd35 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1;\n\
         \x20   add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;\n\
         \x20   add.u32 %r41, %r40, 1;\n\
         \x20   setp.lt.u32 %p5, %r41, %r9;\n\
         \x20   shl.b32 %r42, %r40, 5; add.u32 %r42, %r42, %r32; add.u32 %r42, %r42, %r14;\n\
         \x20   cvt.u64.u32 %rd33, %r42; shl.b64 %rd33, %rd33, 2; mov.u64 %rd26, s_mid; add.u64 %rd26, %rd26, %rd33;\n\
         \x20   st.shared.f32 [%rd26 +   0], %fg0;\n\
         \x20   st.shared.f32 [%rd26 +  32], %fg2;\n\
         \x20   @%p5 st.shared.f32 [%rd26 + 128], %fg1;\n\
         \x20   @%p5 st.shared.f32 [%rd26 + 160], %fg3;\n\
         L_{lbl}_P2_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   st.shared.v4.f32 [%rd31 +    0], {{%fu0,  %fu1,  %fu2,  %fu3}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 2048], {{%fu4,  %fu5,  %fu6,  %fu7}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 4096], {{%fu8,  %fu9,  %fu10, %fu11}};\n\
         \x20   st.shared.v4.f32 [%rd31 + 6144], {{%fu12, %fu13, %fu14, %fu15}};\n\
         \x20   bar.sync 0;\n\
         \x20   @%p4 bra L_{lbl}_QUANT;\n\
         \x20   ld.shared.v4.f32 {{%fu0, %fu1, %fu2, %fu3}}, [%rd35 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 +  512];\n\
         \x20   add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1;\n\
         \x20   add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd35 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd35 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1;\n\
         \x20   add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;\n\
         \x20   cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; mov.u64 %rd32, s_rw; add.u64 %rd32, %rd32, %rd33;\n\
         \x20   ld.shared.f32 %fv0, [%rd32 + 0]; ld.shared.f32 %fv1, [%rd32 + 4];\n\
         \x20   ld.shared.f32 %fg0, [%rd26 +   0];\n\
         \x20   ld.shared.f32 %fg2, [%rd26 +  32];\n\
         \x20   mov.f32 %fg1, 0.0; mov.f32 %fg3, 0.0;\n\
         \x20   @%p5 ld.shared.f32 %fg1, [%rd26 + 128];\n\
         \x20   @%p5 ld.shared.f32 %fg3, [%rd26 + 160];\n\
         \x20   min.f32 %fg0, %fg0, %flim; min.f32 %fu0, %fu0, %flim; max.f32 %fu0, %fu0, %fnlim;\n\
         \x20   mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;\n\
         \x20   mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fu0; mul.rn.f32 %fx0, %fx0, %fv0;\n\
         \x20   min.f32 %fg1, %fg1, %flim; min.f32 %fu1, %fu1, %flim; max.f32 %fu1, %fu1, %fnlim;\n\
         \x20   mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;\n\
         \x20   mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fu1; mul.rn.f32 %fx1, %fx1, %fv1;\n\
         \x20   min.f32 %fg2, %fg2, %flim; min.f32 %fu2, %fu2, %flim; max.f32 %fu2, %fu2, %fnlim;\n\
         \x20   mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;\n\
         \x20   mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fu2; mul.rn.f32 %fx2, %fx2, %fv0;\n\
         \x20   min.f32 %fg3, %fg3, %flim; min.f32 %fu3, %fu3, %flim; max.f32 %fu3, %fu3, %fnlim;\n\
         \x20   mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;\n\
         \x20   mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fu3; mul.rn.f32 %fx3, %fx3, %fv1;\n\
         \x20   st.shared.f32 [%rd26 +   0], %fx0;\n\
         \x20   st.shared.f32 [%rd26 +  32], %fx2;\n\
         \x20   @%p5 st.shared.f32 [%rd26 + 128], %fx1;\n\
         \x20   @%p5 st.shared.f32 [%rd26 + 160], %fx3;\n\
         L_{lbl}_QUANT:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r40, %r44;\n\
         \x20   shr.u32 %r41, %r3, 5;\n\
         \x20   mov.u32 %r42, %ctaid.x;\n\
         L_{lbl}_QL:\n\
         \x20   setp.ge.u32 %p10, %r40, %r9;\n\
         \x20   @%p10 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r38, %r40, 5; add.u32 %r38, %r38, %r13;\n\
         \x20   cvt.u64.u32 %rd30, %r38; shl.b64 %rd30, %rd30, 2;\n\
         \x20   mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;\n\
         \x20   ld.shared.f32 %fx0, [%rd31];\n\
         \x20   abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   mul.rn.f32 %fx3, %fx1, 0f3B124925;\n\
         \x20   mov.b32 %r35, %fx3;\n\
         \x20   shr.u32 %r36, %r35, 23; and.b32 %r36, %r36, 0xFF;\n\
         \x20   and.b32 %r37, %r35, 0x007FFFFF;\n\
         \x20   setp.ne.u32 %p11, %r37, 0; selp.u32 %r39, 1, 0, %p11;\n\
         \x20   add.u32 %r36, %r36, %r39; max.u32 %r36, %r36, 1; min.u32 %r36, %r36, 253;\n\
         \x20   sub.u32 %r39, 254, %r36; shl.b32 %r39, %r39, 23; mov.b32 %fv0, %r39;\n\
         \x20   mul.rn.f32 %fv1, %fx0, %fv0;\n\
         \x20   min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;\n\
         \x20   cvt.u32.u16 %r43, %he0; and.b32 %r43, %r43, 0xFF;\n\
         \x20   add.u32 %r38, %r10, %r40;\n\
         \x20   mul.wide.u32 %rd32, %r38, %r3;\n\
         \x20   add.u32 %r35, %r29, %r13; cvt.u64.u32 %rd33, %r35;\n\
         \x20   add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;\n\
         \x20   st.global.u8 [%rd32], %r43;\n\
         \x20   setp.eq.u32 %p11, %r13, 0;\n\
         \x20   @!%p11 bra L_{lbl}_QN;\n\
         \x20   mul.wide.u32 %rd32, %r38, %r41;\n\
         \x20   cvt.u64.u32 %rd33, %r42; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;\n\
         \x20   st.global.u8 [%rd32], %r36;\n\
         L_{lbl}_QN:\n\
         \x20   add.u32 %r40, %r40, 8;\n\
         \x20   bra L_{lbl}_QL;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave-8 `BM = 64` 8-Warp Cooperative SMEM-Shared Native `sm_120a` Routed MXFP4 MoE Gate+Up + SwiGLU + Quant
/// (`block = 256`, Lean 4 Theorem 48): halves MXFP4 expert weight DRAM reads (`64` tok reuse vs `32` in prefill!),
/// aliases `s_red[32768]` as `s_act[4][8][2][32][16B]` (`43,264 B <= 48 KiB`, `2` CTAs/SM in `100 KiB`), `32` float
/// accumulators (`0` spills!), and **`0-ULP`** bit-identical to `gu_bm8` / `gu_bm32`!
fn emit_sm120_mxfp4_moe_gu_bm64_8w(s: &mut String) {
    let lbl = "S120GU64W";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm64_8w_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{{
    .shared .align 16 .b8  s_red[32768];
    .shared .align 16 .f32 s_mid[2048];
    .shared .align 16 .u32 s_as_tile[256];
    .shared .align 16 .f32 s_rw[64];
    .shared .align 16 .u64 s_aq_ptr[64];
    .shared .align 16 .u64 s_as_ptr[64];

    .reg .pred %p<18>, %p_odd, %p_hi, %p_c, %pst<8>, %plst<4>, %prl<4>, %psbl<4>;
    .reg .b16  %he0;
    .reg .u32  %r<52>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<38>, %rd_sact, %rd_sact_w, %rd_sasc, %rd_sasc_w;
    .reg .f32  %fa<32>, %fg<4>, %fx<8>, %fv<2>, %flim, %fnlim;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];
    neg.f32 %fnlim, %flim;

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 6; // tile_off * 64

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9 +  0];
    ld.global.nc.u64 %rd11, [%rd9 +  8];
    ld.global.nc.u64 %rd12, [%rd9 + 16];
    ld.global.nc.u64 %rd13, [%rd9 + 24];
    ld.global.nc.u32 %r7,   [%rd9 + 48];
    ld.global.nc.u32 %r8,   [%rd9 + 52];

    sub.u32 %r9,  %r8, %r6; min.u32 %r9, %r9, 64;
    add.u32 %r10, %r7, %r6;

    mov.u32 %r11, %tid.x;
    shr.u32 %r44, %r11, 5;          // g_warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1
    and.b32 %r12, %r44, 3;          // kw 0..3
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3
    and.b32 %r30, %r15, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r15, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r14, 2; shr.u32 %r31, %r15, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r18, %r2, 5;
    shr.u32 %r19, %r2, 1;
    shr.u32 %r20, %r2, 7;

    setp.lt.u32 %p1, %r11, 64;
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r11, %r9;
    sub.u32 %r16, %r9, 1; min.u32 %r17, %r11, %r16; add.u32 %r17, %r10, %r17;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd4, %rd14; ld.global.nc.u32 %r23, [%rd15];
    mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd5, %rd14; @%p2 ld.global.nc.f32 %fv0, [%rd15];
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_rw; add.u64 %rd17, %rd17, %rd16; st.shared.f32 [%rd17], %fv0;
    mul.wide.u32 %rd14, %r23, %r2;  add.u64 %rd14, %rd0, %rd14;
    mul.wide.u32 %rd15, %r23, %r18; add.u64 %rd15, %rd1, %rd15;
    shl.b64 %rd16, %rd16, 1;
    mov.u64 %rd17, s_aq_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd14;
    mov.u64 %rd17, s_as_ptr; add.u64 %rd17, %rd17, %rd16; st.shared.u64 [%rd17], %rd15;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r24, %r15, 4; cvt.u64.u32 %rd19, %r24;
    setp.eq.u32 %p12, %r15, 0;
    setp.lt.u32 %p13, %r15, 2;

    shl.b32 %r46, %r45, 5;                          // wg * 32
    add.u32 %r47, %r46, %r14;                       // wg*32 + g
    cvt.u64.u32 %rd20, %r47; shl.b64 %rd20, %rd20, 3;
    mov.u64 %rd21, s_aq_ptr; add.u64 %rd21, %rd21, %rd20;
    mov.u64 %rd22, s_as_ptr; add.u64 %rd22, %rd22, %rd20;"#
    );
    for lst in 0..4usize {
        let th = lst * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r23, %r46, {th}; setp.gt.u32 %plst{lst}, %r9, %r23;\n\
             \x20   add.u32 %r23, %r47, {th}; setp.lt.u32 %prl{lst}, %r23, %r9; and.pred %psbl{lst}, %p12, %prl{lst};"
        );
    }
    for st in 0..8usize {
        let th = st * 8;
        let _ = writeln!(s, "    setp.gt.u32 %pst{st}, %r9, {th};");
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd_sact, s_red;\n\
         \x20   shl.b32 %r25, %r12, 13; shl.b32 %r26, %r13, 4; add.u32 %r25, %r25, %r26;\n\
         \x20   cvt.u64.u32 %rd26, %r25; add.u64 %rd_sact, %rd_sact, %rd26;\n\
         \x20   shl.b32 %r25, %r45, 12; cvt.u64.u32 %rd26, %r25; add.u64 %rd_sact_w, %rd_sact, %rd26;\n\
         \x20   mov.u64 %rd_sasc, s_as_tile;\n\
         \x20   shl.b32 %r25, %r12, 8; shl.b32 %r26, %r14, 2; add.u32 %r25, %r25, %r26;\n\
         \x20   cvt.u64.u32 %rd26, %r25; add.u64 %rd_sasc, %rd_sasc, %rd26;\n\
         \x20   shl.b32 %r25, %r45, 7; cvt.u64.u32 %rd26, %r25; add.u64 %rd_sasc_w, %rd_sasc, %rd26;\n\
         \x20   mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5;\n\
         \x20   shl.b32 %r32, %r45, 4;\n\
         \x20   add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14;\n\
         \x20   add.u32 %r34, %r33, 8;\n\
         \x20   mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd19;\n\
         \x20   mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd19;\n\
         \x20   selp.u32 %r30, %r33, %r34, %p12;\n\
         \x20   mul.wide.u32 %rd25, %r30, %r18;"
    );
    for pass in 0..2usize {
        let (wq_r, ws_r, ptag, next_lbl) = if pass == 0 {
            ("%rd10", "%rd11", "P1", format!("L_{lbl}_P2_BEGIN"))
        } else {
            ("%rd12", "%rd13", "P2", format!("L_{lbl}_QUANT"))
        };
        for i in 0..32 {
            let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
        }
        let _ = writeln!(
            s,
            "    mov.u32 %r48, 0;\n\
             L_{lbl}_{ptag}_KB:\n\
             \x20   setp.ge.u32 %p7, %r48, %r20;\n\
             \x20   @%p7 bra L_{lbl}_{ptag}_RED;\n\
             \x20   add.u32 %r35, %r48, %r12;\n\
             \x20   setp.lt.u32 %p_c, %r35, %r20;\n\
             \x20   @!%p_c bra L_{lbl}_{ptag}_LDONE;\n\
             \x20   shl.b32 %r37, %r35, 7; cvt.u64.u32 %rd28, %r37; add.u64 %rd28, %rd28, %rd19;\n\
             \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;"
        );
        for lst in 0..4usize {
            let ptr_off = lst * 64;
            let sact_off0 = lst * 1024;
            let sact_off1 = sact_off0 + 512;
            let sasc_off = lst * 32;
            let _ = writeln!(
                s,
                "    @!%plst{lst} bra L_{lbl}_{ptag}_LDONE;\n\
                 \x20   ld.shared.u64 %rd32, [%rd21 + {ptr_off}]; add.u64 %rd32, %rd32, %rd28;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
                 \x20   @%prl{lst} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd32 +  0];\n\
                 \x20   @%prl{lst} ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd32 + 64];\n\
                 \x20   mov.b32 %sfb, 0;\n\
                 \x20   @%psbl{lst} ld.shared.u64 %rd33, [%rd22 + {ptr_off}];\n\
                 \x20   @%psbl{lst} add.u64 %rd33, %rd33, %rd29;\n\
                 \x20   @%psbl{lst} ld.global.nc.u32 %sfb, [%rd33];\n\
                 \x20   @%p12 st.shared.u32 [%rd_sasc_w + {sasc_off}], %sfb;"
            );
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            let _ = writeln!(
                s,
                "    st.shared.v4.b32 [%rd_sact_w + {sact_off0}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
            );
            emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            let _ = writeln!(
                s,
                "    st.shared.v4.b32 [%rd_sact_w + {sact_off1}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
            );
        }
        let _ = writeln!(
            s,
            "L_{lbl}_{ptag}_LDONE:\n\
             \x20   bar.sync 0;\n\
             \x20   @!%p_c bra L_{lbl}_{ptag}_SEND;\n\
             \x20   shl.b32 %r36, %r35, 6; cvt.u64.u32 %rd27, %r36;\n\
             \x20   shl.b32 %r38, %r35, 2; cvt.u64.u32 %rd29, %r38;\n\
             \x20   add.u64 %rd30, {wq_r}, %rd23; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd30];\n\
             \x20   add.u64 %rd30, {wq_r}, %rd24; add.u64 %rd30, %rd30, %rd27;\n\
             \x20   ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd30];\n\
             \x20   mov.b32 %sfa, 0;\n\
             \x20   add.u64 %rd31, {ws_r}, %rd25; add.u64 %rd31, %rd31, %rd29; @%p13 ld.global.nc.u32 %sfa, [%rd31];"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
        for half in 0..2usize {
            let q0 = half * 2;
            let q1 = q0 + 1;
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
            emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
            emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
            for st in 0..8usize {
                let a = st * 4;
                let sact_off = st * 1024 + half * 512;
                let sasc_off = st * 32;
                if st > 0 {
                    let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_{ptag}_H{half}_DONE;");
                }
                let _ = writeln!(
                    s,
                    "    ld.shared.v4.b32 {{%b0_0, %b1_0, %b0_1, %b1_1}}, [%rd_sact + {sact_off}];\n\
                     \x20   mov.b32 %sfb, 0; @%p12 ld.shared.u32 %sfb, [%rd_sasc + {sasc_off}];\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb, {{{q0}, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                     \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb, {{{q1}, 0}};",
                    a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
                );
            }
            let _ = writeln!(s, "L_{lbl}_{ptag}_H{half}_DONE:");
        }
        let _ = writeln!(
            s,
            "L_{lbl}_{ptag}_SEND:\n\
             \x20   bar.sync 0;\n\
             \x20   add.u32 %r48, %r48, 4;\n\
             \x20   bra L_{lbl}_{ptag}_KB;\n\
             L_{lbl}_{ptag}_RED:\n\
             \x20   mov.u64 %rd30, s_red;\n\
             \x20   shl.b32 %r38, %r45, 14; shl.b32 %r39, %r12, 9; add.u32 %r38, %r38, %r39;\n\
             \x20   shl.b32 %r39, %r13, 4; add.u32 %r38, %r38, %r39;\n\
             \x20   cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;"
        );
        for st in 0..8usize {
            let a = st * 4;
            let off = st * 2048;
            let _ = writeln!(
                s,
                "    st.shared.v4.f32 [%rd31 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
                a, a + 1, a + 2, a + 3
            );
        }
        let _ = writeln!(
            s,
            "    bar.sync 0;\n\
             \x20   mov.u32 %r49, %r12;\n\
             L_{lbl}_{ptag}_RL:\n\
             \x20   setp.ge.u32 %p9, %r49, 8; @%p9 bra {next_lbl};\n\
             \x20   shl.b32 %r40, %r49, 3; shl.b32 %r41, %r15, 1; add.u32 %r40, %r40, %r41;\n\
             \x20   setp.ge.u32 %p4, %r40, %r9; @%p4 bra L_{lbl}_{ptag}_RN;\n\
             \x20   shl.b32 %r38, %r45, 14; shl.b32 %r50, %r49, 11; add.u32 %r38, %r38, %r50; add.u32 %r38, %r38, %r39;\n\
             \x20   cvt.u64.u32 %rd31, %r38; add.u64 %rd31, %rd30, %rd31;\n\
             \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd31 +    0];\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 +  512];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd31 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd31 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             \x20   add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p5, %r41, %r9;\n\
             \x20   shl.b32 %r42, %r40, 5; add.u32 %r42, %r42, %r32; add.u32 %r42, %r42, %r14;\n\
             \x20   cvt.u64.u32 %rd33, %r42; shl.b64 %rd33, %rd33, 2; mov.u64 %rd26, s_mid; add.u64 %rd26, %rd26, %rd33;"
        );
        if pass == 0 {
            let _ = writeln!(
                s,
                "    st.shared.f32 [%rd26 +   0], %fa0;\n\
                 \x20   st.shared.f32 [%rd26 +  32], %fa2;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 128], %fa1;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 160], %fa3;\n\
                 L_{lbl}_{ptag}_RN:\n\
                 \x20   add.u32 %r49, %r49, 4;\n\
                 \x20   bra L_{lbl}_{ptag}_RL;\n\
                 {next_lbl}:\n\
                 \x20   bar.sync 0;"
            );
        } else {
            let _ = writeln!(
                s,
                "    cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; mov.u64 %rd32, s_rw; add.u64 %rd32, %rd32, %rd33;\n\
                 \x20   ld.shared.f32 %fv0, [%rd32 + 0]; ld.shared.f32 %fv1, [%rd32 + 4];\n\
                 \x20   ld.shared.f32 %fg0, [%rd26 +   0];\n\
                 \x20   ld.shared.f32 %fg2, [%rd26 +  32];\n\
                 \x20   mov.f32 %fg1, 0.0; mov.f32 %fg3, 0.0;\n\
                 \x20   @%p5 ld.shared.f32 %fg1, [%rd26 + 128];\n\
                 \x20   @%p5 ld.shared.f32 %fg3, [%rd26 + 160];\n\
                 \x20   min.f32 %fg0, %fg0, %flim; min.f32 %fa0, %fa0, %flim; max.f32 %fa0, %fa0, %fnlim;\n\
                 \x20   mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;\n\
                 \x20   mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fa0; mul.rn.f32 %fx0, %fx0, %fv0;\n\
                 \x20   min.f32 %fg1, %fg1, %flim; min.f32 %fa1, %fa1, %flim; max.f32 %fa1, %fa1, %fnlim;\n\
                 \x20   mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;\n\
                 \x20   mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fa1; mul.rn.f32 %fx1, %fx1, %fv1;\n\
                 \x20   min.f32 %fg2, %fg2, %flim; min.f32 %fa2, %fa2, %flim; max.f32 %fa2, %fa2, %fnlim;\n\
                 \x20   mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;\n\
                 \x20   mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fa2; mul.rn.f32 %fx2, %fx2, %fv0;\n\
                 \x20   min.f32 %fg3, %fg3, %flim; min.f32 %fa3, %fa3, %flim; max.f32 %fa3, %fa3, %fnlim;\n\
                 \x20   mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;\n\
                 \x20   mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fa3; mul.rn.f32 %fx3, %fx3, %fv1;\n\
                 \x20   st.shared.f32 [%rd26 +   0], %fx0;\n\
                 \x20   st.shared.f32 [%rd26 +  32], %fx2;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 128], %fx1;\n\
                 \x20   @%p5 st.shared.f32 [%rd26 + 160], %fx3;\n\
                 L_{lbl}_{ptag}_RN:\n\
                 \x20   add.u32 %r49, %r49, 4;\n\
                 \x20   bra L_{lbl}_{ptag}_RL;\n\
                 L_{lbl}_QUANT:\n\
                 \x20   bar.sync 0;\n\
                 \x20   mov.u32 %r40, %r44;\n\
                 \x20   shr.u32 %r41, %r3, 5;\n\
                 \x20   mov.u32 %r42, %ctaid.x;\n\
                 L_{lbl}_QL:\n\
                 \x20   setp.ge.u32 %p10, %r40, %r9; @%p10 bra L_{lbl}_RET;\n\
                 \x20   shl.b32 %r38, %r40, 5; add.u32 %r38, %r38, %r13;\n\
                 \x20   cvt.u64.u32 %rd30, %r38; shl.b64 %rd30, %rd30, 2;\n\
                 \x20   mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;\n\
                 \x20   ld.shared.f32 %fx0, [%rd31];\n\
                 \x20   abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;\n\
                 \x20   shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
                 \x20   shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
                 \x20   shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
                 \x20   shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
                 \x20   shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;\n\
                 \x20   mul.rn.f32 %fx3, %fx1, 0f3B124925;\n\
                 \x20   mov.b32 %r35, %fx3;\n\
                 \x20   shr.u32 %r36, %r35, 23; and.b32 %r36, %r36, 0xFF;\n\
                 \x20   and.b32 %r37, %r35, 0x007FFFFF;\n\
                 \x20   setp.ne.u32 %p11, %r37, 0; selp.u32 %r39, 1, 0, %p11;\n\
                 \x20   add.u32 %r36, %r36, %r39; max.u32 %r36, %r36, 1; min.u32 %r36, %r36, 253;\n\
                 \x20   sub.u32 %r39, 254, %r36; shl.b32 %r39, %r39, 23; mov.b32 %fv0, %r39;\n\
                 \x20   mul.rn.f32 %fv1, %fx0, %fv0;\n\
                 \x20   min.f32 %fv1, %fv1, 0f43E00000; max.f32 %fv1, %fv1, 0fC3E00000;\n\
                 \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fv1, %fv1;\n\
                 \x20   cvt.u32.u16 %r43, %he0; and.b32 %r43, %r43, 0xFF;\n\
                 \x20   add.u32 %r38, %r10, %r40;\n\
                 \x20   mul.wide.u32 %rd32, %r38, %r3;\n\
                 \x20   add.u32 %r35, %r29, %r13; cvt.u64.u32 %rd33, %r35;\n\
                 \x20   add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;\n\
                 \x20   st.global.u8 [%rd32], %r43;\n\
                 \x20   setp.eq.u32 %p11, %r13, 0;\n\
                 \x20   @!%p11 bra L_{lbl}_QN;\n\
                 \x20   mul.wide.u32 %rd32, %r38, %r41;\n\
                 \x20   cvt.u64.u32 %rd33, %r42; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;\n\
                 \x20   st.global.u8 [%rd32], %r36;\n\
                 L_{lbl}_QN:\n\
                 \x20   add.u32 %r40, %r40, 8;\n\
                 \x20   bra L_{lbl}_QL;\n\
                 L_{lbl}_RET:\n\
                 \x20   ret;\n\
                 }}\n"
            );
        }
    }
}

/// Coalesced 128-bit `v4.u32` `K=128` Low-Register Native `sm_120a` Routed MXFP4 MoE Down + Disjoint Slot Scatter
/// (`BM in {8, 32}`, `0-ULP` across `BM` & `EP`!, <= 72 regs, 0 spills!).
fn emit_sm120_mxfp4_moe_down(s: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 32 { 5 } else { 3 };
    let acc_n = tiles * 4;
    let s_red_bytes = tiles * 2048;
    let lbl = format!("S120DN{bm}");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm{bm}_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{{
    .shared .align 16 .b8  s_red[{s_red_bytes}];
    .shared .align 16 .u32 s_dst_row[{bm}];
    .shared .align 16 .u64 s_mq_ptr[{bm}];
    .shared .align 16 .u64 s_ms_ptr[{bm}];

    .reg .pred %p<14>, %p_odd, %p_hi, %pst<{tiles}>, %pr<{tiles}>, %psb<{tiles}>;
    .reg .u32  %r<44>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfb, %sfb_c;
    .reg .u64  %rd<32>;
    .reg .f32  %fa<{acc_n}>, %fx<8>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_mid_q];
    ld.param.u64 %rd1, [p_mid_s];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_slot];
    ld.param.u64 %rd6, [p_slots_out];
    ld.param.u32 %r2,  [p_inter];
    ld.param.u32 %r3,  [p_dim];
    ld.param.u32 %r4,  [p_topk];

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    shr.u32 %r6, %r5, 16;
    and.b32 %r7, %r5, 0xFFFF; shl.b32 %r7, %r7, {m_shift};

    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u64 %rd9,  [%rd8 + 32]; // d_w2_q
    ld.global.nc.u64 %rd10, [%rd8 + 40]; // d_w2_s
    ld.global.nc.u32 %r8,   [%rd8 + 48]; // pair_off
    ld.global.nc.u32 %r9,   [%rd8 + 52]; // pair_cnt

    sub.u32 %r10, %r9, %r7; min.u32 %r10, %r10, {bm};
    add.u32 %r11, %r8, %r7;

    mov.u32 %r12, %tid.x;
    shr.u32 %r13, %r12, 5;          // warp 0..3
    and.b32 %r14, %r12, 31;         // lane 0..31
    shr.u32 %r15, %r14, 2;          // g 0..7
    and.b32 %r16, %r14, 3;          // t 0..3
    and.b32 %r30, %r16, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r16, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r15, 2; shr.u32 %r31, %r16, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r23, %r2, 5;           // kb32_total = inter / 32
    shr.u32 %r24, %r2, 1;           // inter / 2
    shr.u32 %r25, %r2, 7;           // k128_total = inter / 128

    setp.lt.u32 %p1, %r12, {bm};
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r12, %r10;
    add.u32 %r17, %r11, %r12;
    cvt.u64.u32 %rd11, %r17; shl.b64 %rd11, %rd11, 2;
    mov.u32 %r18, 0; mov.u32 %r19, 0;
    add.u64 %rd12, %rd4, %rd11; @%p2 ld.global.nc.u32 %r18, [%rd12];
    add.u64 %rd12, %rd5, %rd11; @%p2 ld.global.nc.u32 %r19, [%rd12];
    mad.lo.u32 %r18, %r18, %r4, %r19;
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_dst_row; add.u64 %rd14, %rd14, %rd13; st.shared.u32 [%rd14], %r18;
    sub.u32 %r29, %r10, 1; min.u32 %r30, %r12, %r29; add.u32 %r30, %r11, %r30;
    mul.wide.u32 %rd11, %r30, %r2;  add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r30, %r23; add.u64 %rd12, %rd1, %rd12;
    shl.b64 %rd13, %rd13, 1;
    mov.u64 %rd14, s_mq_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd11;
    mov.u64 %rd14, s_ms_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd12;
L_{lbl}_S0:
    bar.sync 0;
    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 4;
    add.u32 %r21, %r20, %r15;       // row0
    add.u32 %r22, %r21, 8;          // row1
    setp.lt.u32 %p2, %r21, %r3;
    setp.lt.u32 %p3, %r22, %r3;
    shl.b32 %r28, %r16, 4; cvt.u64.u32 %rd15, %r28; // 16*t
    mul.wide.u32 %rd16, %r21, %r24; add.u64 %rd16, %rd16, %rd15; add.u64 %rd16, %rd9, %rd16;
    mul.wide.u32 %rd17, %r22, %r24; add.u64 %rd17, %rd17, %rd15; add.u64 %rd17, %rd9, %rd17;
    setp.eq.u32 %p11, %r16, 0;
    setp.eq.u32 %p12, %r16, 1;
    and.pred %p8, %p11, %p2;
    and.pred %p9, %p12, %p3;
    or.pred %p13, %p8, %p9;
    selp.u32 %r33, %r21, %r22, %p11;
    mul.wide.u32 %rd18, %r33, %r23; add.u64 %rd18, %rd10, %rd18;
    cvt.u64.u32 %rd19, %r15; shl.b64 %rd19, %rd19, 3;
    mov.u64 %rd20, s_mq_ptr; add.u64 %rd20, %rd20, %rd19;
    mov.u64 %rd21, s_ms_ptr; add.u64 %rd21, %rd21, %rd19;"#
    );
    for st in 0..tiles {
        let th = st * 8;
        let _ = writeln!(
            s,
            "    setp.gt.u32 %pst{st}, %r10, {th};\n\
             \x20   add.u32 %r29, %r15, {th}; setp.lt.u32 %pr{st}, %r29, %r10; and.pred %psb{st}, %p11, %pr{st};"
        );
    }
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        s,
        "    mov.u32 %r36, %r13;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r36, %r25;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r37, %r36, 6; cvt.u64.u32 %rd24, %r37;\n\
         \x20   shl.b32 %r38, %r36, 7; cvt.u64.u32 %rd25, %r38; add.u64 %rd25, %rd25, %rd15;\n\
         \x20   shl.b32 %r39, %r36, 2; cvt.u64.u32 %rd26, %r39;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   mov.b32 %sfa, 0;\n\
         \x20   add.u64 %rd27, %rd16, %rd24; @%p2  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27];\n\
         \x20   add.u64 %rd27, %rd17, %rd24; @%p3  ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd27];\n\
         \x20   add.u64 %rd27, %rd18, %rd26; @%p13 ld.global.nc.u32 %sfa, [%rd27];"
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
    for half in 0..2 {
        let a_off = half * 64;
        let q0 = half * 2;
        let q1 = q0 + 1;
        let _ = writeln!(
            s,
            "    ld.shared.u64 %rd27, [%rd20]; add.u64 %rd27, %rd27, %rd25;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27 + {a_off}];\n\
             \x20   mov.b32 %sfb, 0;\n\
             \x20   @%psb0 ld.shared.u64 %rd27, [%rd21];\n\
             \x20   @%psb0 add.u64 %rd27, %rd27, %rd26;\n\
             \x20   @%psb0 ld.global.nc.u32 %sfb, [%rd27];"
        );
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
        for st in 0..tiles {
            let a = st * 4;
            if st > 0 {
                let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_H{half}_DONE;");
            }
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            s.push_str("    mov.b32 %sfb_c, %sfb;\n");
            if st + 1 < tiles {
                let nxt = st + 1;
                let nxt_off = nxt * 64;
                let _ = writeln!(
                    s,
                    "    ld.shared.u64 %rd27, [%rd20 + {nxt_off}]; add.u64 %rd27, %rd27, %rd25;\n\
                     \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                     \x20   @%pr{nxt} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27 + {a_off}];\n\
                     \x20   mov.b32 %sfb, 0;\n\
                     \x20   @%psb{nxt} ld.shared.u64 %rd27, [%rd21 + {nxt_off}];\n\
                     \x20   @%psb{nxt} add.u64 %rd27, %rd27, %rd26;\n\
                     \x20   @%psb{nxt} ld.global.nc.u32 %sfb, [%rd27];"
                );
            }
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb_c, {{{q0}, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb_c, {{{q1}, 0}};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        if tiles > 1 {
            let _ = writeln!(s, "L_{lbl}_H{half}_DONE:");
        }
    }
    let _ = writeln!(
        s,
        "    add.u32 %r36, %r36, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd24, s_red;\n\
         \x20   shl.b32 %r37, %r13, 9; shl.b32 %r38, %r14, 4; add.u32 %r37, %r37, %r38;\n\
         \x20   cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd24, %rd25;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd25 + {off}], {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};",
            a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
        );
    }
    let _ = writeln!(
        s,
        r#"    bar.sync 0;
    setp.ge.u32 %p4, %r13, {tiles};
    @%p4 bra L_{lbl}_RET;
    shl.b32 %r41, %r13, 3; shl.b32 %r42, %r16, 1; add.u32 %r41, %r41, %r42;
    setp.ge.u32 %p5, %r41, %r10;
    @%p5 bra L_{lbl}_RET;
    shl.b32 %r37, %r13, 11; add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd30, %r37; add.u64 %rd30, %rd24, %rd30;
    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd30 +    0];
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 + 1024];
    ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd30 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    add.u32 %r42, %r41, 1;
    setp.lt.u32 %p6, %r42, %r10;
    cvt.u64.u32 %rd26, %r41; shl.b64 %rd26, %rd26, 2;
    mov.u64 %rd27, s_dst_row; add.u64 %rd27, %rd27, %rd26;
    ld.shared.u32 %r39, [%rd27 + 0]; ld.shared.u32 %r40, [%rd27 + 4];
    mul.wide.u32 %rd28, %r39, %r3; cvt.u64.u32 %rd29, %r21; add.u64 %rd28, %rd28, %rd29;
    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;
    @%p2 st.global.f32 [%rd28 +  0], %fa0;
    @%p3 st.global.f32 [%rd28 + 32], %fa2;
    and.pred %p9,  %p6, %p2;
    and.pred %p10, %p6, %p3;
    mul.wide.u32 %rd28, %r40, %r3; add.u64 %rd28, %rd28, %rd29;
    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;
    @%p9  st.global.f32 [%rd28 +  0], %fa1;
    @%p10 st.global.f32 [%rd28 + 32], %fa3;
L_{lbl}_RET:
    ret;
}}
"#
    );
}

/// Wave-7 8-Warp `BM = 32` Native `sm_120a` MXFP4 MoE Down+Scatter (Lean 4 Theorem 41).
/// `256` threads = `2` warp-groups (`wg in {0, 1}`): `wg = 0` computes rows `0..15` (`2` tiles of 8),
/// `wg = 1` computes rows `16..31` (`2` tiles of 8), sharing the same `16 x 128` MXFP4 `w2` tile!
/// Halves register accumulators (`16 -> 8`), fits `16,384 B <= 48 KiB` SMEM (`6` CTAs/SM),
/// `0` spills, and preserves **`0-ULP`** exact Split-K4 equivalence with `down_bm8` / `down_bm32`!
/// grid = (ceil(dim/16), num_tiles, 1), block = (256, 1, 1).
fn emit_sm120_mxfp4_moe_down_bm32_8w(s: &mut String) {
    let lbl = "S120DN32_8W";
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_8w_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{{
    .shared .align 16 .b8  s_red[16384];
    .shared .align 16 .u32 s_dst_row[32];
    .shared .align 16 .u64 s_mq_ptr[32];
    .shared .align 16 .u64 s_ms_ptr[32];

    .reg .pred %p<14>, %p_odd, %p_hi, %pst<2>, %pr<2>, %psb<2>;
    .reg .u32  %r<48>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfb, %sfb_c;
    .reg .u64  %rd<34>;
    .reg .f32  %fa<8>, %fx<8>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_mid_q];
    ld.param.u64 %rd1, [p_mid_s];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_slot];
    ld.param.u64 %rd6, [p_slots_out];
    ld.param.u32 %r2,  [p_inter];
    ld.param.u32 %r3,  [p_dim];
    ld.param.u32 %r4,  [p_topk];

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    shr.u32 %r6, %r5, 16;
    and.b32 %r7, %r5, 0xFFFF; shl.b32 %r7, %r7, 5; // tile_off * 32

    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u64 %rd9,  [%rd8 + 32]; // d_w2_q
    ld.global.nc.u64 %rd10, [%rd8 + 40]; // d_w2_s
    ld.global.nc.u32 %r8,   [%rd8 + 48]; // pair_off
    ld.global.nc.u32 %r9,   [%rd8 + 52]; // pair_cnt

    sub.u32 %r10, %r9, %r7; min.u32 %r10, %r10, 32;
    add.u32 %r11, %r8, %r7;

    mov.u32 %r12, %tid.x;
    shr.u32 %r44, %r12, 5;          // global warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1 (0 = rows 0..15, 1 = rows 16..31)
    and.b32 %r13, %r44, 3;          // kw 0..3
    and.b32 %r14, %r12, 31;         // lane 0..31
    shr.u32 %r15, %r14, 2;          // g 0..7
    and.b32 %r16, %r14, 3;          // t 0..3
    and.b32 %r30, %r16, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r16, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r15, 2; shr.u32 %r31, %r16, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r23, %r2, 5;           // kb32_total = inter / 32
    shr.u32 %r24, %r2, 1;           // inter / 2
    shr.u32 %r25, %r2, 7;           // k128_total = inter / 128

    setp.lt.u32 %p1, %r12, 32;
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r12, %r10;
    add.u32 %r17, %r11, %r12;
    cvt.u64.u32 %rd11, %r17; shl.b64 %rd11, %rd11, 2;
    mov.u32 %r18, 0; mov.u32 %r19, 0;
    add.u64 %rd12, %rd4, %rd11; @%p2 ld.global.nc.u32 %r18, [%rd12];
    add.u64 %rd12, %rd5, %rd11; @%p2 ld.global.nc.u32 %r19, [%rd12];
    mad.lo.u32 %r18, %r18, %r4, %r19;
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_dst_row; add.u64 %rd14, %rd14, %rd13; st.shared.u32 [%rd14], %r18;
    sub.u32 %r29, %r10, 1; min.u32 %r30, %r12, %r29; add.u32 %r30, %r11, %r30;
    mul.wide.u32 %rd11, %r30, %r2;  add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r30, %r23; add.u64 %rd12, %rd1, %rd12;
    shl.b64 %rd13, %rd13, 1;
    mov.u64 %rd14, s_mq_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd11;
    mov.u64 %rd14, s_ms_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd12;
L_{lbl}_S0:
    bar.sync 0;
    shl.b32 %r46, %r45, 4;          // wg_row_base = wg * 16 (0 or 16)
    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 4;
    add.u32 %r21, %r20, %r15;       // row0
    add.u32 %r22, %r21, 8;          // row1
    setp.lt.u32 %p2, %r21, %r3;
    setp.lt.u32 %p3, %r22, %r3;
    shl.b32 %r28, %r16, 4; cvt.u64.u32 %rd15, %r28; // 16*t
    mul.wide.u32 %rd16, %r21, %r24; add.u64 %rd16, %rd16, %rd15; add.u64 %rd16, %rd9, %rd16;
    mul.wide.u32 %rd17, %r22, %r24; add.u64 %rd17, %rd17, %rd15; add.u64 %rd17, %rd9, %rd17;
    setp.eq.u32 %p11, %r16, 0;
    setp.eq.u32 %p12, %r16, 1;
    and.pred %p8, %p11, %p2;
    and.pred %p9, %p12, %p3;
    or.pred %p13, %p8, %p9;
    selp.u32 %r33, %r21, %r22, %p11;
    mul.wide.u32 %rd18, %r33, %r23; add.u64 %rd18, %rd10, %rd18;

    add.u32 %r47, %r46, %r15;       // wg_row_base + g
    cvt.u64.u32 %rd19, %r47; shl.b64 %rd19, %rd19, 3;
    mov.u64 %rd20, s_mq_ptr; add.u64 %rd20, %rd20, %rd19;
    mov.u64 %rd21, s_ms_ptr; add.u64 %rd21, %rd21, %rd19;

    setp.gt.u32 %pst0, %r10, %r46;
    add.u32 %r29, %r46, 8; setp.gt.u32 %pst1, %r10, %r29;
    setp.lt.u32 %pr0, %r47, %r10; and.pred %psb0, %p11, %pr0;
    add.u32 %r29, %r47, 8; setp.lt.u32 %pr1, %r29, %r10; and.pred %psb1, %p11, %pr1;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    @!%pst0 bra L_{lbl}_RED;
    mov.u32 %r36, %r13;
L_{lbl}_KB:
    setp.ge.u32 %p7, %r36, %r25;
    @%p7 bra L_{lbl}_RED;
    shl.b32 %r37, %r36, 6; cvt.u64.u32 %rd24, %r37;
    shl.b32 %r38, %r36, 7; cvt.u64.u32 %rd25, %r38; add.u64 %rd25, %rd25, %rd15;
    shl.b32 %r39, %r36, 2; cvt.u64.u32 %rd26, %r39;
    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;
    mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;
    mov.b32 %sfa, 0;
    add.u64 %rd27, %rd16, %rd24; @%p2  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27];
    add.u64 %rd27, %rd17, %rd24; @%p3  ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd27];
    add.u64 %rd27, %rd18, %rd26; @%p13 ld.global.nc.u32 %sfa, [%rd27];"#
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
    for half in 0..2 {
        let a_off = half * 64;
        let q0 = half * 2;
        let q1 = q0 + 1;
        let _ = writeln!(
            s,
            "    ld.shared.u64 %rd27, [%rd20]; add.u64 %rd27, %rd27, %rd25;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27 + {a_off}];\n\
             \x20   mov.b32 %sfb, 0;\n\
             \x20   @%psb0 ld.shared.u64 %rd27, [%rd21];\n\
             \x20   @%psb0 add.u64 %rd27, %rd27, %rd26;\n\
             \x20   @%psb0 ld.global.nc.u32 %sfb, [%rd27];"
        );
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
        for st in 0..2usize {
            let a = st * 4;
            if st > 0 {
                let _ = writeln!(s, "    @!%pst1 bra L_{lbl}_H{half}_DONE;");
            }
            emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            s.push_str("    mov.b32 %sfb_c, %sfb;\n");
            if st == 0 {
                let _ = writeln!(
                    s,
                    "    ld.shared.u64 %rd27, [%rd20 + 64]; add.u64 %rd27, %rd27, %rd25;\n\
                     \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                     \x20   @%pr1 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27 + {a_off}];\n\
                     \x20   mov.b32 %sfb, 0;\n\
                     \x20   @%psb1 ld.shared.u64 %rd27, [%rd21 + 64];\n\
                     \x20   @%psb1 add.u64 %rd27, %rd27, %rd26;\n\
                     \x20   @%psb1 ld.global.nc.u32 %sfb, [%rd27];"
                );
            }
            let _ = writeln!(
                s,
                "    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb_c, {{{q0}, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb_c, {{{q1}, 0}};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(s, "L_{lbl}_H{half}_DONE:");
    }
    let _ = writeln!(
        s,
        r#"    add.u32 %r36, %r36, 4;
    bra L_{lbl}_KB;
L_{lbl}_RED:
    mov.u64 %rd24, s_red;
    shl.b32 %r37, %r45, 13; cvt.u64.u32 %rd32, %r37; add.u64 %rd24, %rd24, %rd32;
    shl.b32 %r37, %r13, 9; shl.b32 %r38, %r14, 4; add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd24, %rd25;
    st.shared.v4.f32 [%rd25 +    0], {{%fa0, %fa1, %fa2, %fa3}};
    st.shared.v4.f32 [%rd25 + 2048], {{%fa4, %fa5, %fa6, %fa7}};
    bar.sync 0;
    @!%pst0 bra L_{lbl}_RET;
    setp.ge.u32 %p4, %r13, 2;
    @%p4 bra L_{lbl}_RET;
    shl.b32 %r41, %r13, 3; add.u32 %r41, %r41, %r46;
    shl.b32 %r42, %r16, 1; add.u32 %r41, %r41, %r42;
    setp.ge.u32 %p5, %r41, %r10;
    @%p5 bra L_{lbl}_RET;
    shl.b32 %r37, %r13, 11; add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd30, %r37; add.u64 %rd30, %rd24, %rd30;
    ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd30 +    0];
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 + 1024];
    ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd30 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    add.u32 %r42, %r41, 1;
    setp.lt.u32 %p6, %r42, %r10;
    cvt.u64.u32 %rd26, %r41; shl.b64 %rd26, %rd26, 2;
    mov.u64 %rd27, s_dst_row; add.u64 %rd27, %rd27, %rd26;
    ld.shared.u32 %r39, [%rd27 + 0]; ld.shared.u32 %r40, [%rd27 + 4];
    mul.wide.u32 %rd28, %r39, %r3; cvt.u64.u32 %rd29, %r21; add.u64 %rd28, %rd28, %rd29;
    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;
    @%p2 st.global.f32 [%rd28 +  0], %fa0;
    @%p3 st.global.f32 [%rd28 + 32], %fa2;
    and.pred %p9,  %p6, %p2;
    and.pred %p10, %p6, %p3;
    mul.wide.u32 %rd28, %r40, %r3; add.u64 %rd28, %rd28, %rd29;
    shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;
    @%p9  st.global.f32 [%rd28 +  0], %fa1;
    @%p10 st.global.f32 [%rd28 + 32], %fa3;
L_{lbl}_RET:
    ret;
}}
"#
    );
}

/// Wave-8 Wide-N (`BN = 32`) Cooperative SMEM-Shared Native `sm_120a` Routed MXFP4 MoE Down+Scatter
/// (`BM in {32, 64}`, `block = 256` = `2` N-WGs × `4` Split-K4 warps, Lean 4 Theorem 48).
/// Unlike Wave-7 `down_bm32_8w` (which split `M` and doubled weight reads), this splits **`N` (`BN = 32`)**,
/// giving FULL `BM`-token `w2` weight reuse (`2x` at `BM = 64`), `2x` fewer CTAs (`320 -> 160`), and
/// cooperative pre-transposed `s_act` aliased in `s_red` (`4x` less `mid_q/mid_s` global activation traffic!).
/// Uniform `k_step` loop is 100% deadlock-free even when `inter / 128 = 18` (`18 % 4 != 0`), **`0-ULP`** exact!
fn emit_sm120_mxfp4_moe_down_bn32_8w(s: &mut String, bm: usize) {
    let tiles = bm / 8; // 4 or 8
    let half_tiles = tiles / 2; // 2 or 4
    let m_shift = if bm == 64 { 6 } else { 5 };
    let acc_n = tiles * 4; // 16 or 32
    let s_red_bytes = tiles * 4096; // 16384 or 32768
    let s_as_elems = 4 * bm; // 128 or 256
    let kw_act_shift = if bm == 64 { 13 } else { 12 };
    let wg_act_shift = if bm == 64 { 12 } else { 11 };
    let kw_asc_shift = if bm == 64 { 8 } else { 7 };
    let wg_asc_shift = if bm == 64 { 7 } else { 6 };
    let wg_red_shift = if bm == 64 { 14 } else { 13 };
    let wg_row_shift = if bm == 64 { 5 } else { 4 };
    let lbl = format!("S120DN{bm}_BN32");
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm{bm}_bn32_8w_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{{
    .shared .align 16 .b8  s_red[{s_red_bytes}];
    .shared .align 16 .u32 s_as_tile[{s_as_elems}];
    .shared .align 16 .u32 s_dst_row[{bm}];
    .shared .align 16 .u64 s_mq_ptr[{bm}];
    .shared .align 16 .u64 s_ms_ptr[{bm}];

    .reg .pred %p<16>, %p_odd, %p_hi, %p_c, %pst<{tiles}>, %plst<{half_tiles}>, %prl<{half_tiles}>, %psbl<{half_tiles}>;
    .reg .u32  %r<54>, %r_llo, %r_lhi, %r_psel, %wlo, %whi, %raw, %lo, %hi;
    .reg .b32  %v<4>, %u<4>, %qt<2>, %qa<4>, %m0_<4>, %m1_<4>;
    .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;
    .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa, %sfa_w3, %sfb;
    .reg .u64  %rd<36>, %rd_sact, %rd_sact_w, %rd_sasc, %rd_sasc_w;
    .reg .f32  %fa<{acc_n}>, %fx<8>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_{lbl}_RET;

    ld.param.u64 %rd0, [p_mid_q];
    ld.param.u64 %rd1, [p_mid_s];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_slot];
    ld.param.u64 %rd6, [p_slots_out];
    ld.param.u32 %r2,  [p_inter];
    ld.param.u32 %r3,  [p_dim];
    ld.param.u32 %r4,  [p_topk];

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    shr.u32 %r6, %r5, 16;
    and.b32 %r7, %r5, 0xFFFF; shl.b32 %r7, %r7, {m_shift};

    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u64 %rd9,  [%rd8 + 32]; // d_w2_q
    ld.global.nc.u64 %rd10, [%rd8 + 40]; // d_w2_s
    ld.global.nc.u32 %r8,   [%rd8 + 48]; // pair_off
    ld.global.nc.u32 %r9,   [%rd8 + 52]; // pair_cnt

    sub.u32 %r10, %r9, %r7; min.u32 %r10, %r10, {bm};
    add.u32 %r11, %r8, %r7;

    mov.u32 %r12, %tid.x;
    shr.u32 %r44, %r12, 5;          // g_warp 0..7
    shr.u32 %r45, %r44, 2;          // wg 0..1 (0 = cols 0..15, 1 = cols 16..31)
    and.b32 %r13, %r44, 3;          // kw 0..3
    and.b32 %r14, %r12, 31;         // lane 0..31
    shr.u32 %r15, %r14, 2;          // g 0..7
    and.b32 %r16, %r14, 3;          // t 0..3
    and.b32 %r30, %r16, 1; setp.ne.u32 %p_odd, %r30, 0;
    and.b32 %r30, %r16, 2; setp.ne.u32 %p_hi,  %r30, 0;
    shl.b32 %r30, %r15, 2; shr.u32 %r31, %r16, 1; add.u32 %r_llo, %r30, %r31;
    add.u32 %r_lhi, %r_llo, 2;
    selp.u32 %r_psel, 0x7632, 0x5410, %p_odd;

    shr.u32 %r23, %r2, 5;           // kb32_total = inter / 32
    shr.u32 %r24, %r2, 1;           // inter / 2
    shr.u32 %r25, %r2, 7;           // k128_total = inter / 128

    setp.lt.u32 %p1, %r12, {bm};
    @!%p1 bra L_{lbl}_S0;
    setp.lt.u32 %p2, %r12, %r10;
    add.u32 %r17, %r11, %r12;
    cvt.u64.u32 %rd11, %r17; shl.b64 %rd11, %rd11, 2;
    mov.u32 %r18, 0; mov.u32 %r19, 0;
    add.u64 %rd12, %rd4, %rd11; @%p2 ld.global.nc.u32 %r18, [%rd12];
    add.u64 %rd12, %rd5, %rd11; @%p2 ld.global.nc.u32 %r19, [%rd12];
    mad.lo.u32 %r18, %r18, %r4, %r19;
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_dst_row; add.u64 %rd14, %rd14, %rd13; st.shared.u32 [%rd14], %r18;
    sub.u32 %r29, %r10, 1; min.u32 %r30, %r12, %r29; add.u32 %r30, %r11, %r30;
    mul.wide.u32 %rd11, %r30, %r2;  add.u64 %rd11, %rd0, %rd11;
    mul.wide.u32 %rd12, %r30, %r23; add.u64 %rd12, %rd1, %rd12;
    shl.b64 %rd13, %rd13, 1;
    mov.u64 %rd14, s_mq_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd11;
    mov.u64 %rd14, s_ms_ptr; add.u64 %rd14, %rd14, %rd13; st.shared.u64 [%rd14], %rd12;
L_{lbl}_S0:
    bar.sync 0;
    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 5;  // col_base = cta.x * 32
    shl.b32 %r46, %r45, 4;                          // wg * 16
    add.u32 %r21, %r20, %r46; add.u32 %r21, %r21, %r15; // row0
    add.u32 %r22, %r21, 8;                              // row1
    setp.lt.u32 %p2, %r21, %r3;
    setp.lt.u32 %p3, %r22, %r3;
    shl.b32 %r28, %r16, 4; cvt.u64.u32 %rd15, %r28; // 16*t
    mul.wide.u32 %rd16, %r21, %r24; add.u64 %rd16, %rd16, %rd15; add.u64 %rd16, %rd9, %rd16;
    mul.wide.u32 %rd17, %r22, %r24; add.u64 %rd17, %rd17, %rd15; add.u64 %rd17, %rd9, %rd17;
    setp.eq.u32 %p11, %r16, 0;
    setp.eq.u32 %p12, %r16, 1;
    and.pred %p8, %p11, %p2;
    and.pred %p9, %p12, %p3;
    or.pred %p13, %p8, %p9;
    selp.u32 %r33, %r21, %r22, %p11;
    mul.wide.u32 %rd18, %r33, %r23; add.u64 %rd18, %rd10, %rd18;

    shl.b32 %r47, %r45, {wg_row_shift};             // wg * (bm/2)
    add.u32 %r48, %r47, %r15;                       // wg*(bm/2) + g
    cvt.u64.u32 %rd19, %r48; shl.b64 %rd19, %rd19, 3;
    mov.u64 %rd20, s_mq_ptr; add.u64 %rd20, %rd20, %rd19;
    mov.u64 %rd21, s_ms_ptr; add.u64 %rd21, %rd21, %rd19;"#
    );
    for lst in 0..half_tiles {
        let th = lst * 8;
        let _ = writeln!(
            s,
            "    add.u32 %r29, %r47, {th}; setp.gt.u32 %plst{lst}, %r10, %r29;\n\
             \x20   add.u32 %r29, %r48, {th}; setp.lt.u32 %prl{lst}, %r29, %r10; and.pred %psbl{lst}, %p11, %prl{lst};"
        );
    }
    for st in 0..tiles {
        let th = st * 8;
        let _ = writeln!(s, "    setp.gt.u32 %pst{st}, %r10, {th};");
    }
    let _ = writeln!(
        s,
        "    mov.u64 %rd_sact, s_red;\n\
         \x20   shl.b32 %r29, %r13, {kw_act_shift}; shl.b32 %r30, %r14, 4; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd22, %r29; add.u64 %rd_sact, %rd_sact, %rd22;\n\
         \x20   shl.b32 %r29, %r45, {wg_act_shift}; cvt.u64.u32 %rd22, %r29; add.u64 %rd_sact_w, %rd_sact, %rd22;\n\
         \x20   mov.u64 %rd_sasc, s_as_tile;\n\
         \x20   shl.b32 %r29, %r13, {kw_asc_shift}; shl.b32 %r30, %r15, 2; add.u32 %r29, %r29, %r30;\n\
         \x20   cvt.u64.u32 %rd22, %r29; add.u64 %rd_sasc, %rd_sasc, %rd22;\n\
         \x20   shl.b32 %r29, %r45, {wg_asc_shift}; cvt.u64.u32 %rd22, %r29; add.u64 %rd_sasc_w, %rd_sasc, %rd22;"
    );
    for i in 0..acc_n {
        let _ = writeln!(s, "    mov.f32 %fa{i}, 0.0;");
    }
    // Uniform k_step loop (deadlock-free for inter=2304 -> k128_total=18!)
    let _ = writeln!(
        s,
        "    mov.u32 %r49, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p7, %r49, %r25;\n\
         \x20   @%p7 bra L_{lbl}_RED;\n\
         \x20   add.u32 %r36, %r49, %r13;                       // c = k_step + kw\n\
         \x20   setp.lt.u32 %p_c, %r36, %r25;\n\
         \x20   @!%p_c bra L_{lbl}_LDONE;\n\
         \x20   shl.b32 %r38, %r36, 7; cvt.u64.u32 %rd25, %r38; add.u64 %rd25, %rd25, %rd15;\n\
         \x20   shl.b32 %r39, %r36, 2; cvt.u64.u32 %rd26, %r39;"
    );
    for lst in 0..half_tiles {
        let ptr_off = lst * 64;
        let sact_off0 = lst * 1024;
        let sact_off1 = sact_off0 + 512;
        let sasc_off = lst * 32;
        let _ = writeln!(
            s,
            "    @!%plst{lst} bra L_{lbl}_LDONE;\n\
             \x20   ld.shared.u64 %rd27, [%rd20 + {ptr_off}]; add.u64 %rd27, %rd27, %rd25;\n\
             \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
             \x20   @%prl{lst} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27 +  0];\n\
             \x20   @%prl{lst} ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd27 + 64];\n\
             \x20   mov.b32 %sfb, 0;\n\
             \x20   @%psbl{lst} ld.shared.u64 %rd28, [%rd21 + {ptr_off}];\n\
             \x20   @%psbl{lst} add.u64 %rd28, %rd28, %rd26;\n\
             \x20   @%psbl{lst} ld.global.nc.u32 %sfb, [%rd28];\n\
             \x20   @%p11 st.shared.u32 [%rd_sasc_w + {sasc_off}], %sfb;"
        );
        emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    st.shared.v4.b32 [%rd_sact_w + {sact_off0}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
        );
        emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            s,
            "    st.shared.v4.b32 [%rd_sact_w + {sact_off1}], {{%b0_0, %b1_0, %b0_1, %b1_1}};"
        );
    }
    let _ = writeln!(
        s,
        "L_{lbl}_LDONE:\n\
         \x20   bar.sync 0;\n\
         \x20   @!%p_c bra L_{lbl}_SEND;\n\
         \x20   shl.b32 %r37, %r36, 6; cvt.u64.u32 %rd24, %r37;\n\
         \x20   shl.b32 %r39, %r36, 2; cvt.u64.u32 %rd26, %r39;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %u0, 0; mov.b32 %u1, 0; mov.b32 %u2, 0; mov.b32 %u3, 0;\n\
         \x20   mov.b32 %sfa, 0;\n\
         \x20   add.u64 %rd27, %rd16, %rd24; @%p2  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd27];\n\
         \x20   add.u64 %rd27, %rd17, %rd24; @%p3  ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd27];\n\
         \x20   add.u64 %rd27, %rd18, %rd26; @%p13 ld.global.nc.u32 %sfa, [%rd27];"
    );
    emit_quad_transpose_4x4(s, "%v0", "%v1", "%v2", "%v3", "%m0_0", "%m0_1", "%m0_2", "%m0_3");
    emit_quad_transpose_4x4(s, "%u0", "%u1", "%u2", "%u3", "%m1_0", "%m1_1", "%m1_2", "%m1_3");
    for half in 0..2usize {
        let q0 = half * 2;
        let q1 = q0 + 1;
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q0}"), "%a0_0", "%a2_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q0}"), "%a1_0", "%a3_0");
        emit_mxfp4_unpack_from_quad(s, &format!("%m0_{q1}"), "%a0_1", "%a2_1");
        emit_mxfp4_unpack_from_quad(s, &format!("%m1_{q1}"), "%a1_1", "%a3_1");
        for st in 0..tiles {
            let a = st * 4;
            let sact_off = st * 1024 + half * 512;
            let sasc_off = st * 32;
            if st > 0 {
                let _ = writeln!(s, "    @!%pst{st} bra L_{lbl}_H{half}_DONE;");
            }
            let _ = writeln!(
                s,
                "    ld.shared.v4.b32 {{%b0_0, %b1_0, %b0_1, %b1_1}}, [%rd_sact + {sact_off}];\n\
                 \x20   mov.b32 %sfb, 0; @%p11 ld.shared.u32 %sfb, [%rd_sasc + {sasc_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q0}, 0}}, %sfb, {{{q0}, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0\n\
                 \x20       {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, %sfa, {{{q1}, 0}}, %sfb, {{{q1}, 0}};",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(s, "L_{lbl}_H{half}_DONE:");
    }
    let _ = writeln!(
        s,
        "L_{lbl}_SEND:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r49, %r49, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd24, s_red;\n\
         \x20   shl.b32 %r37, %r45, {wg_red_shift}; cvt.u64.u32 %rd32, %r37; add.u64 %rd24, %rd24, %rd32;\n\
         \x20   shl.b32 %r37, %r13, 9; shl.b32 %r38, %r14, 4; add.u32 %r37, %r37, %r38;\n\
         \x20   cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd24, %rd25;"
    );
    for st in 0..tiles {
        let a = st * 4;
        let off = st * 2048;
        let _ = writeln!(
            s,
            "    st.shared.v4.f32 [%rd25 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            a, a + 1, a + 2, a + 3
        );
    }
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   mov.u32 %r50, %r13;\n\
         L_{lbl}_RL:\n\
         \x20   setp.ge.u32 %p4, %r50, {tiles}; @%p4 bra L_{lbl}_RET;\n\
         \x20   shl.b32 %r41, %r50, 3; shl.b32 %r42, %r16, 1; add.u32 %r41, %r41, %r42;\n\
         \x20   setp.ge.u32 %p5, %r41, %r10; @%p5 bra L_{lbl}_RN;\n\
         \x20   shl.b32 %r37, %r50, 11; add.u32 %r37, %r37, %r38;\n\
         \x20   cvt.u64.u32 %rd30, %r37; add.u64 %rd30, %rd24, %rd30;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd30 +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 +  512];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd30 + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd30 + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
         \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
         \x20   add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         \x20   add.u32 %r42, %r41, 1;\n\
         \x20   setp.lt.u32 %p6, %r42, %r10;\n\
         \x20   cvt.u64.u32 %rd26, %r41; shl.b64 %rd26, %rd26, 2;\n\
         \x20   mov.u64 %rd27, s_dst_row; add.u64 %rd27, %rd27, %rd26;\n\
         \x20   ld.shared.u32 %r39, [%rd27 + 0]; ld.shared.u32 %r40, [%rd27 + 4];\n\
         \x20   mul.wide.u32 %rd28, %r39, %r3; cvt.u64.u32 %rd29, %r21; add.u64 %rd28, %rd28, %rd29;\n\
         \x20   shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;\n\
         \x20   @%p2 st.global.f32 [%rd28 +  0], %fa0;\n\
         \x20   @%p3 st.global.f32 [%rd28 + 32], %fa2;\n\
         \x20   and.pred %p9,  %p6, %p2;\n\
         \x20   and.pred %p10, %p6, %p3;\n\
         \x20   mul.wide.u32 %rd28, %r40, %r3; add.u64 %rd28, %rd28, %rd29;\n\
         \x20   shl.b64 %rd28, %rd28, 2; add.u64 %rd28, %rd6, %rd28;\n\
         \x20   @%p9  st.global.f32 [%rd28 +  0], %fa1;\n\
         \x20   @%p10 st.global.f32 [%rd28 + 32], %fa3;\n\
         L_{lbl}_RN:\n\
         \x20   add.u32 %r50, %r50, 4;\n\
         \x20   bra L_{lbl}_RL;\n\
         L_{lbl}_RET:\n\
         \x20   ret;\n\
         }}\n"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CocoonNvBackend;
    use cocoon_core::CocoonBackend;
    use std::ffi::c_void;
    use std::time::Instant;

    #[test]
    fn dump_sm120_ptx_for_ptxas_gate() {
        let ptx = build_dsv41_sm120_ptx();
        assert!(ptx.contains("dsv41_sm120_fp8_b32_gemm_sk4_bm64_tc_f32"));
        assert!(ptx.contains("dsv41_sm120_fp8_b32_gemm_sk4_bm128_tc_f32"));
        assert!(ptx.contains("dsv41_sm120_fp8_b32_gemm_sk4_bm64_bn32_tc_f32"));
        assert!(ptx.contains("dsv41_sm120_fp8_b32_gemm_sk4_bm128_bn32_tc_f32"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_fused_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm64_8w_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_8w_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_bn32_8w_tc"));
        assert!(ptx.contains("dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm64_bn32_8w_tc"));
        if let Ok(path) = std::env::var("COCOON_DUMP_SM120_PTX") {
            std::fs::write(&path, &ptx).expect("write sm120 ptx");
            println!("Wrote {} bytes -> {path}", ptx.len());
        }
    }

    #[test]
    fn verify_and_bench_sm120_native_kernels_on_blackwell() {
        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(_) => return,
        };
        if !nv.capabilities().supports_fp4 {
            return;
        }
        let ptx = build_dsv41_sm120_ptx();
        let m_mod = nv.drv.load_ptx(&ptx).expect("load sm120 ptx");
        let f_f8_8 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_gemm_sk4_bm8_tc_f32").unwrap();
        let f_f8_64 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_gemm_sk4_bm64_tc_f32").unwrap();
        let f_f4_8 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_b32_gemm_sk4_tc_f32").unwrap();
        let f_gu8 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm8_tc").unwrap();
        let f_gu32 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_tc").unwrap();
        let f_dn8 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm8_tc").unwrap();
        let f_dn32 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_tc").unwrap();
        let stream = nv.drv.create_stream().unwrap();

        let (m_big, n, k) = (64usize, 64usize, 512usize);
        let e4m3_vals = [0x38u8, 0xB8, 0x3C, 0x30, 0x40, 0xC0, 0x00, 0x34];
        let aq: Vec<u8> = (0..m_big * k).map(|i| e4m3_vals[(i * 17 + 3) % e4m3_vals.len()]).collect();
        let a_s: Vec<u8> = (0..m_big * (k / 32)).map(|i| 125 + ((i * 7) % 5) as u8).collect();
        let wf8: Vec<u8> = (0..n * k).map(|i| e4m3_vals[(i * 13 + 5) % e4m3_vals.len()]).collect();
        let wsf8: Vec<u8> = (0..(n / 32) * (k / 32)).map(|i| 126 + ((i * 5) % 4) as u8).collect();
        let wf4: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 7 + 1) % 16) as u8 | ((((i * 11 + 3) % 16) as u8) << 4)).collect();
        let wsf4: Vec<u8> = (0..n * (k / 32)).map(|i| 125 + ((i * 11) % 5) as u8).collect();

        let d_aq = nv.drv.upload(&aq).unwrap();
        let d_as = nv.drv.upload(&a_s).unwrap();
        let d_wf8 = nv.drv.upload(&wf8).unwrap();
        let d_ws8 = nv.drv.upload(&wsf8).unwrap();
        let d_wf4 = nv.drv.upload(&wf4).unwrap();
        let d_ws4 = nv.drv.upload(&wsf4).unwrap();
        let d_ref = nv.drv.alloc(m_big * n * 4).unwrap();
        let d_new1 = nv.drv.alloc(n * 4).unwrap();
        let d_new64 = nv.drv.alloc(m_big * n * 4).unwrap();

        let f_w2_f8_64 = nv.dsv41_mxfp4.fn_fp8_gemm_sk4_bm64.unwrap();
        let f_w2_f4_8 = nv.dsv41_mxfp4.fn_mxfp4_gemm_sk4.unwrap();
        let f_w2_gu32 = nv.dsv41_mxfp4.fn_mxfp4_moe_gu_sq_bm32.unwrap();
        let f_w2_dn32 = nv.dsv41_mxfp4.fn_mxfp4_moe_down_scatter_bm32.unwrap();

        // 1) FP8 coalesced K=64 exactness + BM8 vs BM64 0-ULP
        {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wf8, d_ws8, d_ref, m_big as u32, n as u32, k as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_f8_64, (n / 16) as u32, 1, 128, stream, &mut params).unwrap(); }
        }
        for &(f, mm, out_p, gy) in &[(f_f8_8, 1u32, d_new1, 1u32), (f_f8_64, m_big as u32, d_new64, 1u32)] {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wf8, d_ws8, out_p, mm, n as u32, k as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f, (n / 16) as u32, gy, 128, stream, &mut params).unwrap(); }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut h_ref = vec![0.0f32; m_big * n];
        let mut h_n1 = vec![0.0f32; n];
        let mut h_n64 = vec![0.0f32; m_big * n];
        nv.drv.download(d_ref, &mut h_ref).unwrap();
        nv.drv.download(d_new1, &mut h_n1).unwrap();
        nv.drv.download(d_new64, &mut h_n64).unwrap();
        let fp8_err = h_ref.iter().zip(h_n64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let fp8_ulp = (0..n).map(|j| h_n1[j].to_bits().abs_diff(h_n64[j].to_bits())).max().unwrap();
        println!("SM120 FP8 coalesced K=64: max_err_vs_wave2={fp8_err:.3e}, M1_vs_M64_ulp={fp8_ulp}");
        assert!(fp8_err <= 1e-3, "FP8 coalesced err {fp8_err}");
        assert_eq!(fp8_ulp, 0, "FP8 M1 vs M64 ULP mismatch");

        // 2) MXFP4 coalesced K=128 exactness + M1 vs M64 0-ULP
        {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wf4, d_ws4, d_ref, m_big as u32, n as u32, k as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_f4_8, (n / 16) as u32, (m_big / 8) as u32, 128, stream, &mut params).unwrap(); }
        }
        for &(mm, out_p, gy) in &[(1u32, d_new1, 1u32), (m_big as u32, d_new64, (m_big / 8) as u32)] {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_aq, d_as, d_wf4, d_ws4, out_p, mm, n as u32, k as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_f4_8, (n / 16) as u32, gy, 128, stream, &mut params).unwrap(); }
        }
        nv.drv.sync_stream(stream).unwrap();
        nv.drv.download(d_ref, &mut h_ref).unwrap();
        nv.drv.download(d_new1, &mut h_n1).unwrap();
        nv.drv.download(d_new64, &mut h_n64).unwrap();
        let fp4_err = h_ref.iter().zip(h_n64.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let fp4_ulp = (0..n).map(|j| h_n1[j].to_bits().abs_diff(h_n64[j].to_bits())).max().unwrap();
        println!("SM120 MXFP4 coalesced K=128: max_err_vs_wave2={fp4_err:.3e}, M1_vs_M64_ulp={fp4_ulp}");
        assert!(fp4_err <= 1e-3, "MXFP4 coalesced err {fp4_err}");
        assert_eq!(fp4_ulp, 0, "MXFP4 M1 vs M64 ULP mismatch");

        // 3) MXFP4 MoE fused w1+w3 + down coalesced K=128 exactness + BM8 vs BM32 0-ULP
        let (me_m, me_dim, me_inter) = (32usize, 512usize, 256usize);
        let d_me_aq = nv.drv.upload(&aq[..me_m * me_dim]).unwrap();
        let d_me_as = nv.drv.upload(&a_s[..me_m * (me_dim / 32)]).unwrap();
        let ew1q: Vec<u8> = (0..me_inter * (me_dim / 2)).map(|i| ((i * 3 + 1) % 16) as u8 | ((((i * 7 + 2) % 16) as u8) << 4)).collect();
        let ew1s: Vec<u8> = (0..me_inter * (me_dim / 32)).map(|i| 125 + ((i * 3) % 4) as u8).collect();
        let ew3q: Vec<u8> = (0..me_inter * (me_dim / 2)).map(|i| ((i * 5 + 3) % 16) as u8 | ((((i * 11 + 1) % 16) as u8) << 4)).collect();
        let ew3s: Vec<u8> = (0..me_inter * (me_dim / 32)).map(|i| 125 + ((i * 5) % 4) as u8).collect();
        let ew2q: Vec<u8> = (0..me_dim * (me_inter / 2)).map(|i| ((i * 9 + 5) % 16) as u8 | ((((i * 13 + 7) % 16) as u8) << 4)).collect();
        let ew2s: Vec<u8> = (0..me_dim * (me_inter / 32)).map(|i| 125 + ((i * 7) % 4) as u8).collect();
        let d_ew1q = nv.drv.upload(&ew1q).unwrap();
        let d_ew1s = nv.drv.upload(&ew1s).unwrap();
        let d_ew3q = nv.drv.upload(&ew3q).unwrap();
        let d_ew3s = nv.drv.upload(&ew3s).unwrap();
        let d_ew2q = nv.drv.upload(&ew2q).unwrap();
        let d_ew2s = nv.drv.upload(&ew2s).unwrap();
        let task = crate::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask {
            d_w1_q: d_ew1q, d_w1_s: d_ew1s, d_w3_q: d_ew3q, d_w3_s: d_ew3s,
            d_w2_q: d_ew2q, d_w2_s: d_ew2s, pair_off: 0, pair_cnt: me_m as u32, _pad0: 0, _pad1: 0,
        };
        let d_tasks = nv.drv.upload(&[task]).unwrap();
        let d_tiles32 = nv.drv.upload(&[0u32]).unwrap();
        let d_tiles8 = nv.drv.upload(&[0u32, 1, 2, 3]).unwrap();
        let pt: Vec<u32> = (0..me_m as u32).collect();
        let ps: Vec<u32> = vec![0u32; me_m];
        let pw: Vec<f32> = (0..me_m).map(|i| 0.1 + 0.02 * (i as f32)).collect();
        let d_pt = nv.drv.upload(&pt).unwrap();
        let d_ps = nv.drv.upload(&ps).unwrap();
        let d_pw = nv.drv.upload(&pw).unwrap();
        let d_mq_ref = nv.drv.alloc(me_m * me_inter).unwrap();
        let d_ms_ref = nv.drv.alloc(me_m * (me_inter / 32)).unwrap();
        let d_so_ref = nv.drv.alloc(me_m * me_dim * 4).unwrap();
        let d_mq_8 = nv.drv.alloc(me_m * me_inter).unwrap();
        let d_ms_8 = nv.drv.alloc(me_m * (me_inter / 32)).unwrap();
        let d_so_8 = nv.drv.alloc(me_m * me_dim * 4).unwrap();
        let d_mq_32 = nv.drv.alloc(me_m * me_inter).unwrap();
        let d_ms_32 = nv.drv.alloc(me_m * (me_inter / 32)).unwrap();
        let d_so_32 = nv.drv.alloc(me_m * me_dim * 4).unwrap();
        {
            let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                (d_me_aq, d_me_as, d_tasks, d_tiles32, d_pt, d_pw, d_mq_ref, d_ms_ref, 1u32, me_dim as u32, me_inter as u32, 7.0f32);
            let mut p1 = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_gu32, (me_inter / 32) as u32, 1, 128, stream, &mut p1).unwrap(); }
            let (mut pmq2, mut pms2, mut ptk2, mut ptl2, mut ppt2, mut pps2, mut pso2, mut pnt2, mut pi2, mut pd2, mut ptop) =
                (d_mq_ref, d_ms_ref, d_tasks, d_tiles32, d_pt, d_ps, d_so_ref, 1u32, me_inter as u32, me_dim as u32, 1u32);
            let mut p2 = [
                &mut pmq2 as *mut _ as *mut c_void, &mut pms2 as *mut _ as *mut c_void,
                &mut ptk2 as *mut _ as *mut c_void, &mut ptl2 as *mut _ as *mut c_void,
                &mut ppt2 as *mut _ as *mut c_void, &mut pps2 as *mut _ as *mut c_void,
                &mut pso2 as *mut _ as *mut c_void, &mut pnt2 as *mut _ as *mut c_void,
                &mut pi2 as *mut _ as *mut c_void, &mut pd2 as *mut _ as *mut c_void,
                &mut ptop as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_dn32, (me_dim / 16) as u32, 1, 128, stream, &mut p2).unwrap(); }
        }
        for &(fgu, fdn, dtl, nt, dmq, dms, dso) in &[
            (f_gu8, f_dn8, d_tiles8, 4u32, d_mq_8, d_ms_8, d_so_8),
            (f_gu32, f_dn32, d_tiles32, 1u32, d_mq_32, d_ms_32, d_so_32),
        ] {
            let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                (d_me_aq, d_me_as, d_tasks, dtl, d_pt, d_pw, dmq, dms, nt, me_dim as u32, me_inter as u32, 7.0f32);
            let mut p1 = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(fgu, (me_inter / 32) as u32, nt, 128, stream, &mut p1).unwrap(); }
            let (mut pmq2, mut pms2, mut ptk2, mut ptl2, mut ppt2, mut pps2, mut pso2, mut pnt2, mut pi2, mut pd2, mut ptop) =
                (dmq, dms, d_tasks, dtl, d_pt, d_ps, dso, nt, me_inter as u32, me_dim as u32, 1u32);
            let mut p2 = [
                &mut pmq2 as *mut _ as *mut c_void, &mut pms2 as *mut _ as *mut c_void,
                &mut ptk2 as *mut _ as *mut c_void, &mut ptl2 as *mut _ as *mut c_void,
                &mut ppt2 as *mut _ as *mut c_void, &mut pps2 as *mut _ as *mut c_void,
                &mut pso2 as *mut _ as *mut c_void, &mut pnt2 as *mut _ as *mut c_void,
                &mut pi2 as *mut _ as *mut c_void, &mut pd2 as *mut _ as *mut c_void,
                &mut ptop as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(fdn, (me_dim / 16) as u32, nt, 128, stream, &mut p2).unwrap(); }
        }
        nv.drv.sync_stream(stream).unwrap();
        let mut h_so_ref = vec![0.0f32; me_m * me_dim];
        let mut h_so_8 = vec![0.0f32; me_m * me_dim];
        let mut h_so_32 = vec![0.0f32; me_m * me_dim];
        nv.drv.download(d_so_ref, &mut h_so_ref).unwrap();
        nv.drv.download(d_so_8, &mut h_so_8).unwrap();
        nv.drv.download(d_so_32, &mut h_so_32).unwrap();
        let moe_err = h_so_ref.iter().zip(h_so_32.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let moe_ulp = h_so_8.iter().zip(h_so_32.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
        println!("SM120 MXFP4 MoE coalesced K=128 fused w1+w3: max_err_vs_wave2={moe_err:.3e}, BM8_vs_BM32_ulp={moe_ulp}");
        assert!(moe_err <= 2e-2, "MoE coalesced err {moe_err}");
        assert_eq!(moe_ulp, 0, "MoE BM8 vs BM32 ULP mismatch");

        // 4) Real RTX 5070 silicon benchmarks (FP8 64x5120x5120 + MXFP4 MoE 16 distinct experts x 24 tok!)
        let (bm, bn, bk) = (64usize, 5120usize, 5120usize);
        let d_baq = nv.drv.alloc(bm * bk).unwrap();
        let d_bas = nv.drv.alloc(bm * (bk / 32)).unwrap();
        let d_bw = nv.drv.alloc(bn * bk).unwrap();
        let d_bws = nv.drv.alloc((bn / 32) * (bk / 32)).unwrap();
        let d_bo = nv.drv.alloc(bm * bn * 4).unwrap();
        let run_w2_fp8 = || {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_baq, d_bas, d_bw, d_bws, d_bo, bm as u32, bn as u32, bk as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_f8_64, (bn / 16) as u32, (bm / 64) as u32, 128, stream, &mut params).unwrap(); }
        };
        for _ in 0..5 { run_w2_fp8(); }
        nv.drv.sync_stream(stream).unwrap();
        let t0 = Instant::now();
        for _ in 0..40 { run_w2_fp8(); }
        nv.drv.sync_stream(stream).unwrap();
        let w2_us = t0.elapsed().as_secs_f64() * 1e6 / 40.0;

        let run_sm120 = || {
            let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                (d_baq, d_bas, d_bw, d_bws, d_bo, bm as u32, bn as u32, bk as u32);
            let mut params = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_f8_64, (bn / 16) as u32, (bm / 64) as u32, 128, stream, &mut params).unwrap(); }
        };
        for _ in 0..5 { run_sm120(); }
        nv.drv.sync_stream(stream).unwrap();
        let t1 = Instant::now();
        for _ in 0..40 { run_sm120(); }
        nv.drv.sync_stream(stream).unwrap();
        let w3_us = t1.elapsed().as_secs_f64() * 1e6 / 40.0;
        let fp8_gbps = (bn * bk) as f64 / (w3_us * 1e3);
        println!("RTX 5070 FP8 GEMM (64x5120x5120): Wave2={w2_us:.1} us -> Wave3_Coal={w3_us:.1} us (speedup={:.2}x, {fp8_gbps:.1} GB/s)", w2_us / w3_us);

        // Allocate 16 DISTINCT 18.8 MB experts (= 300.8 MB > L2) to measure real DRAM GDDR7 bandwidth!
        let (bk_d, bk_i, bk_ne, bk_ppe) = (5120usize, 2304usize, 16usize, 24usize);
        let bk_np = bk_ne * bk_ppe;
        let exp_bytes = 18_800_640usize;
        let d_exp_slab = nv.drv.alloc(bk_ne * exp_bytes).unwrap();
        let b_tasks: Vec<_> = (0..bk_ne).map(|e| {
            let base = d_exp_slab + (e * exp_bytes) as u64;
            crate::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask {
                d_w1_q: base,
                d_w1_s: base + (2304 * 2560) as u64,
                d_w3_q: base + (2304 * 2560 + 2304 * 160) as u64,
                d_w3_s: base + (2 * 2304 * 2560 + 2304 * 160) as u64,
                d_w2_q: base + (2 * 2304 * 2560 + 2 * 2304 * 160) as u64,
                d_w2_s: base + (2 * 2304 * 2560 + 2 * 2304 * 160 + 5120 * 1152) as u64,
                pair_off: (e * bk_ppe) as u32, pair_cnt: bk_ppe as u32, _pad0: 0, _pad1: 0,
            }
        }).collect();
        let b_tiles: Vec<u32> = (0..bk_ne as u32).map(|e| e << 16).collect();
        let b_pt: Vec<u32> = (0..bk_np as u32).map(|i| i % 64).collect();
        let b_ps: Vec<u32> = (0..bk_np as u32).map(|i| i % 6).collect();
        let b_pw: Vec<f32> = vec![0.25f32; bk_np];
        let d_btk = nv.drv.upload(&b_tasks).unwrap();
        let d_btl = nv.drv.upload(&b_tiles).unwrap();
        let d_bpt = nv.drv.upload(&b_pt).unwrap();
        let d_bps = nv.drv.upload(&b_ps).unwrap();
        let d_bpw = nv.drv.upload(&b_pw).unwrap();
        let d_bmq = nv.drv.alloc(bk_np * bk_i).unwrap();
        let d_bms = nv.drv.alloc(bk_np * (bk_i / 32)).unwrap();
        let d_bso = nv.drv.alloc(64 * 6 * bk_d * 4).unwrap();
        let run_w2_moe = || {
            let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                (d_baq, d_bas, d_btk, d_btl, d_bpt, d_bpw, d_bmq, d_bms, bk_ne as u32, bk_d as u32, bk_i as u32, 7.0f32);
            let mut p1 = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_gu32, (bk_i / 32) as u32, bk_ne as u32, 128, stream, &mut p1).unwrap(); }
            let (mut pmq2, mut pms2, mut ptk2, mut ptl2, mut ppt2, mut pps2, mut pso2, mut pnt2, mut pi2, mut pd2, mut ptop) =
                (d_bmq, d_bms, d_btk, d_btl, d_bpt, d_bps, d_bso, bk_ne as u32, bk_i as u32, bk_d as u32, 6u32);
            let mut p2 = [
                &mut pmq2 as *mut _ as *mut c_void, &mut pms2 as *mut _ as *mut c_void,
                &mut ptk2 as *mut _ as *mut c_void, &mut ptl2 as *mut _ as *mut c_void,
                &mut ppt2 as *mut _ as *mut c_void, &mut pps2 as *mut _ as *mut c_void,
                &mut pso2 as *mut _ as *mut c_void, &mut pnt2 as *mut _ as *mut c_void,
                &mut pi2 as *mut _ as *mut c_void, &mut pd2 as *mut _ as *mut c_void,
                &mut ptop as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_w2_dn32, (bk_d / 16) as u32, bk_ne as u32, 128, stream, &mut p2).unwrap(); }
        };
        let run_w3_moe = || {
            let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                (d_baq, d_bas, d_btk, d_btl, d_bpt, d_bpw, d_bmq, d_bms, bk_ne as u32, bk_d as u32, bk_i as u32, 7.0f32);
            let mut p1 = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_gu32, (bk_i / 32) as u32, bk_ne as u32, 128, stream, &mut p1).unwrap(); }
            let (mut pmq2, mut pms2, mut ptk2, mut ptl2, mut ppt2, mut pps2, mut pso2, mut pnt2, mut pi2, mut pd2, mut ptop) =
                (d_bmq, d_bms, d_btk, d_btl, d_bpt, d_bps, d_bso, bk_ne as u32, bk_i as u32, bk_d as u32, 6u32);
            let mut p2 = [
                &mut pmq2 as *mut _ as *mut c_void, &mut pms2 as *mut _ as *mut c_void,
                &mut ptk2 as *mut _ as *mut c_void, &mut ptl2 as *mut _ as *mut c_void,
                &mut ppt2 as *mut _ as *mut c_void, &mut pps2 as *mut _ as *mut c_void,
                &mut pso2 as *mut _ as *mut c_void, &mut pnt2 as *mut _ as *mut c_void,
                &mut pi2 as *mut _ as *mut c_void, &mut pd2 as *mut _ as *mut c_void,
                &mut ptop as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_dn32, (bk_d / 16) as u32, bk_ne as u32, 128, stream, &mut p2).unwrap(); }
        };
        for _ in 0..3 { run_w2_moe(); }
        nv.drv.sync_stream(stream).unwrap();
        let tm0 = Instant::now();
        for _ in 0..15 { run_w2_moe(); }
        nv.drv.sync_stream(stream).unwrap();
        let mw2_us = tm0.elapsed().as_secs_f64() * 1e6 / 15.0;
        for _ in 0..3 { run_w3_moe(); }
        nv.drv.sync_stream(stream).unwrap();
        let tm1 = Instant::now();
        for _ in 0..15 { run_w3_moe(); }
        nv.drv.sync_stream(stream).unwrap();
        let mw3_us = tm1.elapsed().as_secs_f64() * 1e6 / 15.0;
        let moe_gbps = (bk_ne * exp_bytes) as f64 / (mw3_us * 1e3);
        println!("RTX 5070 MXFP4 MoE (16 DISTINCT exp x 24 tok, 301 MB): Wave2_prmt={mw2_us:.1} us -> Wave3_Coal={mw3_us:.1} us (speedup={:.2}x, {moe_gbps:.1} GB/s)", mw2_us / mw3_us);

        // Wave-5 exactness + speed verification: 8-warp `gu_bm8_8w` vs 4-warp `gu_bm8` AND fused dual-proj FP8 GEMM!
        let f_gu8_8w = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm8_8w_tc").unwrap();
        let f_df8_8 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_dual_gemm_sk4_bm8_tc_f32").unwrap();
        let f_df8_32 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_dual_gemm_sk4_bm32_tc_f32").unwrap();
        {
            // 0-ULP check: `gu_bm8_8w` vs `gu_bm8`
            let d_mq_8w = nv.drv.alloc(me_m * me_inter).unwrap();
            let d_ms_8w = nv.drv.alloc(me_m * (me_inter / 32)).unwrap();
            let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                (d_me_aq, d_me_as, d_tasks, d_tiles8, d_pt, d_pw, d_mq_8w, d_ms_8w, 4u32, me_dim as u32, me_inter as u32, 7.0f32);
            let mut p = [
                &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_gu8_8w, (me_inter / 32) as u32, 4u32, 256, stream, &mut p).unwrap(); }
            nv.drv.sync_stream(stream).unwrap();
            let mut mq_ref = vec![0u8; me_m * me_inter];
            let mut ms_ref = vec![0u8; me_m * (me_inter / 32)];
            let mut mq_8w = vec![0u8; me_m * me_inter];
            let mut ms_8w = vec![0u8; me_m * (me_inter / 32)];
            nv.drv.download(d_mq_8, &mut mq_ref).unwrap();
            nv.drv.download(d_ms_8, &mut ms_ref).unwrap();
            nv.drv.download(d_mq_8w, &mut mq_8w).unwrap();
            nv.drv.download(d_ms_8w, &mut ms_8w).unwrap();
            assert_eq!(mq_8w, mq_ref, "Wave-5 gu_bm8_8w mid_q 0-ULP mismatch");
            assert_eq!(ms_8w, ms_ref, "Wave-5 gu_bm8_8w mid_s 0-ULP mismatch");
            nv.drv.free(d_mq_8w);
            nv.drv.free(d_ms_8w);

            // 0-ULP check: dual FP8 GEMM (`BM=8` and `BM=32`) vs fresh FP8 `f_f8_64` reference in `d_ref`
            {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (d_aq, d_as, d_wf8, d_ws8, d_ref, m_big as u32, n as u32, k as u32);
                let mut pr = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_f8_64, (n / 16) as u32, (m_big / 64) as u32, 128, stream, &mut pr).unwrap(); }
            }
            let d_o1 = nv.drv.alloc(m_big * n * 4).unwrap();
            let d_o2 = nv.drv.alloc(m_big * n * 4).unwrap();
            for (bm_test, f_df, m_use) in [(8u32, f_df8_8, 7u32), (32u32, f_df8_32, 32u32)] {
                let (mut pa, mut pas, mut pw1, mut ps1, mut po1, mut pn1, mut pw2, mut ps2, mut po2, mut pn2, mut pm, mut pk) =
                    (d_aq, d_as, d_wf8, d_ws8, d_o1, n as u32, d_wf8, d_ws8, d_o2, n as u32, m_use, k as u32);
                let mut pd = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void, &mut ps1 as *mut _ as *mut c_void,
                    &mut po1 as *mut _ as *mut c_void, &mut pn1 as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void, &mut ps2 as *mut _ as *mut c_void,
                    &mut po2 as *mut _ as *mut c_void, &mut pn2 as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                let gx = (n as u32 / 16) * 2;
                let gy = m_use.div_ceil(bm_test);
                unsafe { nv.drv.launch_2d_on_stream(f_df, gx, gy, 128, stream, &mut pd).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                let mut h_ref = vec![0f32; (m_use as usize) * n];
                let mut h_o1 = vec![0f32; (m_use as usize) * n];
                let mut h_o2 = vec![0f32; (m_use as usize) * n];
                nv.drv.download(d_ref, &mut h_ref).unwrap();
                nv.drv.download(d_o1, &mut h_o1).unwrap();
                nv.drv.download(d_o2, &mut h_o2).unwrap();
                for i in 0..h_ref.len() {
                    assert_eq!(h_o1[i].to_bits(), h_ref[i].to_bits(), "dual_gemm bm{bm_test} o1 mismatch at {i}");
                    assert_eq!(h_o2[i].to_bits(), h_ref[i].to_bits(), "dual_gemm bm{bm_test} o2 mismatch at {i}");
                }
            }
            nv.drv.free(d_o1);
            nv.drv.free(d_o2);

            // Microbench 1-expert B=1 `gu_bm8` (4w) vs `gu_bm8_8w` (8w)
            let b1_tasks = vec![b_tasks[0]];
            let b1_tiles = vec![0u32];
            let d_1tk = nv.drv.upload(&b1_tasks).unwrap();
            let d_1tl = nv.drv.upload(&b1_tiles).unwrap();
            let run_gu = |func, blk: u32| {
                let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                    (d_baq, d_bas, d_1tk, d_1tl, d_bpt, d_bpw, d_bmq, d_bms, 1u32, bk_d as u32, bk_i as u32, 7.0f32);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (bk_i / 32) as u32, 1, blk, stream, &mut p1).unwrap(); }
            };
            for _ in 0..5 { run_gu(f_gu8, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let tg0 = Instant::now();
            for _ in 0..40 { run_gu(f_gu8, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let gu4_us = tg0.elapsed().as_secs_f64() * 1e6 / 40.0;
            for _ in 0..5 { run_gu(f_gu8_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let tg1 = Instant::now();
            for _ in 0..40 { run_gu(f_gu8_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let gu8_us = tg1.elapsed().as_secs_f64() * 1e6 / 40.0;
            nv.drv.free(d_1tk);
            nv.drv.free(d_1tl);
            println!("Wave-5 SM120: gu_bm8_8w=0ULP ({gu4_us:.1} us -> {gu8_us:.1} us, {:.2}x), dual_fp8_bm8/32=0ULP", gu4_us / gu8_us);

            // Wave-6 exactness + speed verification: 8-warp `gu_bm32_8w` vs 4-warp `gu_bm32` AND pipelined `fp8_gemm_bm8` (M=7)!
            let f_gu32_8w = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_tc").unwrap();
            let d_mq_32w = nv.drv.alloc(me_m * me_inter).unwrap();
            let d_ms_32w = nv.drv.alloc(me_m * (me_inter / 32)).unwrap();
            {
                let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                    (d_me_aq, d_me_as, d_tasks, d_tiles32, d_pt, d_pw, d_mq_32w, d_ms_32w, 1u32, me_dim as u32, me_inter as u32, 7.0f32);
                let mut p = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_gu32_8w, (me_inter / 32) as u32, 1u32, 256, stream, &mut p).unwrap(); }
            }
            nv.drv.sync_stream(stream).unwrap();
            let mut mq_32r = vec![0u8; me_m * me_inter];
            let mut ms_32r = vec![0u8; me_m * (me_inter / 32)];
            let mut mq_32w = vec![0u8; me_m * me_inter];
            let mut ms_32w = vec![0u8; me_m * (me_inter / 32)];
            nv.drv.download(d_mq_32, &mut mq_32r).unwrap();
            nv.drv.download(d_ms_32, &mut ms_32r).unwrap();
            nv.drv.download(d_mq_32w, &mut mq_32w).unwrap();
            nv.drv.download(d_ms_32w, &mut ms_32w).unwrap();
            assert_eq!(mq_32w, mq_32r, "Wave-6 gu_bm32_8w mid_q 0-ULP mismatch");
            assert_eq!(ms_32w, ms_32r, "Wave-6 gu_bm32_8w mid_s 0-ULP mismatch");
            nv.drv.free(d_mq_32w);
            nv.drv.free(d_ms_32w);

            let run_gu32 = |func, blk: u32| {
                let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                    (d_baq, d_bas, d_btk, d_btl, d_bpt, d_bpw, d_bmq, d_bms, bk_ne as u32, bk_d as u32, bk_i as u32, 7.0f32);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (bk_i / 32) as u32, bk_ne as u32, blk, stream, &mut p1).unwrap(); }
            };
            for _ in 0..3 { run_gu32(f_gu32, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let t32_0 = Instant::now();
            for _ in 0..15 { run_gu32(f_gu32, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let gu32_4_us = t32_0.elapsed().as_secs_f64() * 1e6 / 15.0;
            for _ in 0..3 { run_gu32(f_gu32_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let t32_1 = Instant::now();
            for _ in 0..15 { run_gu32(f_gu32_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let gu32_8_us = t32_1.elapsed().as_secs_f64() * 1e6 / 15.0;

            // Pipelined FP8 BM=8 M=7 (DSpark k=6 verify shape!) speed on 5120x5120
            let run_f8_m7 = || {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (d_baq, d_bas, d_bw, d_bws, d_bo, 7u32, bn as u32, bk as u32);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_f8_8, (bn / 16) as u32, 1, 128, stream, &mut params).unwrap(); }
            };
            for _ in 0..5 { run_f8_m7(); }
            nv.drv.sync_stream(stream).unwrap();
            let tf7 = Instant::now();
            for _ in 0..40 { run_f8_m7(); }
            nv.drv.sync_stream(stream).unwrap();
            let f8_m7_us = tf7.elapsed().as_secs_f64() * 1e6 / 40.0;
            let f8_m7_gbps = (bn * bk) as f64 / (f8_m7_us * 1e3);
            println!(
                "Wave-6 SM120: gu_bm32_8w=0ULP ({gu32_4_us:.1} us -> {gu32_8_us:.1} us, {:.2}x), fp8_bm8_pipe(7x5120x5120)={f8_m7_us:.1} us ({f8_m7_gbps:.1} GB/s)",
                gu32_4_us / gu32_8_us
            );

            // Wave-7 SM120 0-ULP + speedup: FlashPrefill FP8 BM=128 (256x5120x5120) + 8-warp down_bm32_8w!
            let f_f8_128 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_gemm_sk4_bm128_tc_f32").unwrap();
            let f_dn32_8w = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_8w_tc").unwrap();
            let w7_m = 256usize;
            let d_w7_aq = nv.drv.alloc(w7_m * bk).unwrap();
            let d_w7_as = nv.drv.alloc(w7_m * (bk / 32)).unwrap();
            let d_w7_o64 = nv.drv.alloc(w7_m * bn * 4).unwrap();
            let d_w7_o128 = nv.drv.alloc(w7_m * bn * 4).unwrap();
            let w7_aq: Vec<u8> = (0..w7_m * bk).map(|i| e4m3_vals[(i * 17 + 3) % e4m3_vals.len()]).collect();
            let w7_as: Vec<u8> = (0..w7_m * (bk / 32)).map(|i| 125 + ((i * 7) % 5) as u8).collect();
            nv.drv.upload_into(d_w7_aq, &w7_aq).unwrap();
            nv.drv.upload_into(d_w7_as, &w7_as).unwrap();
            let run_f8_big = |func, gy: u32, blk: u32, out_p| {
                let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                    (d_w7_aq, d_w7_as, d_bw, d_bws, out_p, w7_m as u32, bn as u32, bk as u32);
                let mut params = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                    &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (bn / 16) as u32, gy, blk, stream, &mut params).unwrap(); }
            };
            run_f8_big(f_f8_64, (w7_m / 64) as u32, 128, d_w7_o64);
            run_f8_big(f_f8_128, (w7_m / 128) as u32, 256, d_w7_o128);
            nv.drv.sync_stream(stream).unwrap();
            let (mut ho64, mut ho128) = (vec![0.0f32; w7_m * bn], vec![0.0f32; w7_m * bn]);
            nv.drv.download(d_w7_o64, &mut ho64).unwrap();
            nv.drv.download(d_w7_o128, &mut ho128).unwrap();
            let bm128_ulp = ho64.iter().zip(ho128.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
            assert_eq!(bm128_ulp, 0, "Wave-7 FP8 BM=128 vs BM=64 ULP mismatch!");
            for _ in 0..3 { run_f8_big(f_f8_64, (w7_m / 64) as u32, 128, d_w7_o64); }
            nv.drv.sync_stream(stream).unwrap();
            let t64 = Instant::now();
            for _ in 0..15 { run_f8_big(f_f8_64, (w7_m / 64) as u32, 128, d_w7_o64); }
            nv.drv.sync_stream(stream).unwrap();
            let f8_256_64_us = t64.elapsed().as_secs_f64() * 1e6 / 15.0;
            for _ in 0..3 { run_f8_big(f_f8_128, (w7_m / 128) as u32, 256, d_w7_o128); }
            nv.drv.sync_stream(stream).unwrap();
            let t128 = Instant::now();
            for _ in 0..15 { run_f8_big(f_f8_128, (w7_m / 128) as u32, 256, d_w7_o128); }
            nv.drv.sync_stream(stream).unwrap();
            let f8_256_128_us = t128.elapsed().as_secs_f64() * 1e6 / 15.0;

            // 8-warp down_bm32_8w exact 0-ULP + speedup vs 4-warp down_bm32!
            let d_so_dn8w = nv.drv.alloc(me_m * me_dim * 4).unwrap();
            let run_dn_check = |func, blk: u32, dst| {
                let (mut pmq, mut pms, mut ptk, mut ptl, mut ppt, mut pps, mut pso, mut pnt, mut pi, mut pd, mut ptop) =
                    (d_mq_32, d_ms_32, d_tasks, d_tiles32, d_pt, d_ps, dst, 1u32, me_inter as u32, me_dim as u32, 1u32);
                let mut params = [
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut pps as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void, &mut pnt as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (me_dim / 16) as u32, 1, blk, stream, &mut params).unwrap(); }
            };
            run_dn_check(f_dn32_8w, 256, d_so_dn8w);
            nv.drv.sync_stream(stream).unwrap();
            let (mut hso4, mut hso8) = (vec![0.0f32; me_m * me_dim], vec![0.0f32; me_m * me_dim]);
            nv.drv.download(d_so_32, &mut hso4).unwrap();
            nv.drv.download(d_so_dn8w, &mut hso8).unwrap();
            let dn8w_ulp = hso4.iter().zip(hso8.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
            assert_eq!(dn8w_ulp, 0, "Wave-7 down_bm32_8w vs down_bm32 ULP mismatch!");

            let run_dn32_b = |func, blk: u32| {
                let (mut pmq, mut pms, mut ptk, mut ptl, mut ppt, mut pps, mut pso, mut pnt, mut pi, mut pd, mut ptop) =
                    (d_bmq, d_bms, d_btk, d_btl, d_bpt, d_bps, d_bso, bk_ne as u32, bk_i as u32, bk_d as u32, 6u32);
                let mut params = [
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut pps as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void, &mut pnt as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (bk_d / 16) as u32, bk_ne as u32, blk, stream, &mut params).unwrap(); }
            };
            for _ in 0..3 { run_dn32_b(f_dn32, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let td4 = Instant::now();
            for _ in 0..15 { run_dn32_b(f_dn32, 128); }
            nv.drv.sync_stream(stream).unwrap();
            let dn32_4_us = td4.elapsed().as_secs_f64() * 1e6 / 15.0;
            for _ in 0..3 { run_dn32_b(f_dn32_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let td8 = Instant::now();
            for _ in 0..15 { run_dn32_b(f_dn32_8w, 256); }
            nv.drv.sync_stream(stream).unwrap();
            let dn32_8_us = td8.elapsed().as_secs_f64() * 1e6 / 15.0;
            println!(
                "Wave-7 SM120: fp8_bm128=0ULP (256x5120x5120: {f8_256_64_us:.1} us -> {f8_256_128_us:.1} us, {:.2}x), down_bm32_8w=0ULP ({dn32_4_us:.1} us -> {dn32_8_us:.1} us, {:.2}x)",
                f8_256_64_us / f8_256_128_us, dn32_4_us / dn32_8_us
            );
            for p in [d_w7_aq, d_w7_as, d_w7_o64, d_w7_o128, d_so_dn8w] {
                nv.drv.free(p);
            }

            // Wave-8 SM120 Pre-Silicon Resource Audit (0 spills!) + Exact 0-ULP + RTX 5070 Silicon Speedups!
            let f_f8_64_bn32 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_gemm_sk4_bm64_bn32_tc_f32").unwrap();
            let f_f8_128_bn32 = nv.drv.get_function(m_mod, "dsv41_sm120_fp8_b32_gemm_sk4_bm128_bn32_tc_f32").unwrap();
            let f_gu32_fused = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm32_8w_fused_tc").unwrap();
            let f_gu64_8w = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_gu_swiglu_quant_sk4_bm64_8w_tc").unwrap();
            let f_dn32_bn32 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm32_bn32_8w_tc").unwrap();
            let f_dn64_bn32 = nv.drv.get_function(m_mod, "dsv41_sm120_mxfp4_moe_down_scatter_sk4_bm64_bn32_8w_tc").unwrap();
            for &(name, func) in &[
                ("fp8_bm64_bn32", f_f8_64_bn32),
                ("fp8_bm128_bn32", f_f8_128_bn32),
                ("gu_bm32_8w_fused", f_gu32_fused),
                ("gu_bm64_8w", f_gu64_8w),
                ("down_bm32_bn32_8w", f_dn32_bn32),
                ("down_bm64_bn32_8w", f_dn64_bn32),
            ] {
                let (regs, local_b, smem_b) = nv.drv.func_resource_info(func).expect("func_resource_info");
                println!("Wave-8 SM120 resource {name}: regs={regs}, local_bytes={local_b}, smem_bytes={smem_b}");
                assert_eq!(local_b, 0, "Wave-8 kernel {name} spilled {local_b} local bytes!");
            }

            // 8.1) FP8 BN=32 (BM=64 & BM=128) exact 0-ULP on M=192 (non-128 multiple!) and M=256 + speedups
            for &(tm, label) in &[(192usize, "192x5120x5120"), (256usize, "256x5120x5120")] {
                let d_taq = nv.drv.alloc(tm * bk).unwrap();
                let d_tas = nv.drv.alloc(tm * (bk / 32)).unwrap();
                let d_to_ref = nv.drv.alloc(tm * bn * 4).unwrap();
                let d_to_64n32 = nv.drv.alloc(tm * bn * 4).unwrap();
                let d_to_128n32 = nv.drv.alloc(tm * bn * 4).unwrap();
                let taq: Vec<u8> = (0..tm * bk).map(|i| e4m3_vals[(i * 19 + 5) % e4m3_vals.len()]).collect();
                let tas: Vec<u8> = (0..tm * (bk / 32)).map(|i| 125 + ((i * 11) % 5) as u8).collect();
                nv.drv.upload_into(d_taq, &taq).unwrap();
                nv.drv.upload_into(d_tas, &tas).unwrap();
                let run_f = |func, gx: u32, gy: u32, blk: u32, out_p| {
                    let (mut pa, mut pas, mut pw, mut pws, mut po, mut pm, mut pn, mut pk) =
                        (d_taq, d_tas, d_bw, d_bws, out_p, tm as u32, bn as u32, bk as u32);
                    let mut params = [
                        &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                        &mut pn as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(func, gx, gy, blk, stream, &mut params).unwrap(); }
                };
                run_f(f_f8_64, (bn / 16) as u32, tm.div_ceil(64) as u32, 128, d_to_ref);
                run_f(f_f8_64_bn32, (bn / 32) as u32, tm.div_ceil(64) as u32, 256, d_to_64n32);
                run_f(f_f8_128_bn32, (bn / 32) as u32, tm.div_ceil(128) as u32, 512, d_to_128n32);
                nv.drv.sync_stream(stream).unwrap();
                let (mut hr, mut h64, mut h128) = (vec![0.0f32; tm * bn], vec![0.0f32; tm * bn], vec![0.0f32; tm * bn]);
                nv.drv.download(d_to_ref, &mut hr).unwrap();
                nv.drv.download(d_to_64n32, &mut h64).unwrap();
                nv.drv.download(d_to_128n32, &mut h128).unwrap();
                let u64 = hr.iter().zip(h64.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
                let u128 = hr.iter().zip(h128.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
                assert_eq!(u64, 0, "Wave-8 fp8_bm64_bn32 0-ULP mismatch on {label}");
                assert_eq!(u128, 0, "Wave-8 fp8_bm128_bn32 0-ULP mismatch on {label}");

                for _ in 0..3 { run_f(f_f8_64, (bn / 16) as u32, tm.div_ceil(64) as u32, 128, d_to_ref); }
                nv.drv.sync_stream(stream).unwrap();
                let t0 = Instant::now();
                for _ in 0..15 { run_f(f_f8_64, (bn / 16) as u32, tm.div_ceil(64) as u32, 128, d_to_ref); }
                nv.drv.sync_stream(stream).unwrap();
                let base_us = t0.elapsed().as_secs_f64() * 1e6 / 15.0;

                for _ in 0..3 { run_f(f_f8_64_bn32, (bn / 32) as u32, tm.div_ceil(64) as u32, 256, d_to_64n32); }
                nv.drv.sync_stream(stream).unwrap();
                let t1 = Instant::now();
                for _ in 0..15 { run_f(f_f8_64_bn32, (bn / 32) as u32, tm.div_ceil(64) as u32, 256, d_to_64n32); }
                nv.drv.sync_stream(stream).unwrap();
                let bn32_64_us = t1.elapsed().as_secs_f64() * 1e6 / 15.0;

                for _ in 0..3 { run_f(f_f8_128_bn32, (bn / 32) as u32, tm.div_ceil(128) as u32, 512, d_to_128n32); }
                nv.drv.sync_stream(stream).unwrap();
                let t2 = Instant::now();
                for _ in 0..15 { run_f(f_f8_128_bn32, (bn / 32) as u32, tm.div_ceil(128) as u32, 512, d_to_128n32); }
                nv.drv.sync_stream(stream).unwrap();
                let bn32_128_us = t2.elapsed().as_secs_f64() * 1e6 / 15.0;
                println!(
                    "Wave-8 FP8 {label}: bm64_bn16={base_us:.1} us | bm64_bn32={bn32_64_us:.1} us ({:.2}x, 0ULP) | bm128_bn32={bn32_128_us:.1} us ({:.2}x, 0ULP)",
                    base_us / bn32_64_us, base_us / bn32_128_us
                );
                for p in [d_taq, d_tas, d_to_ref, d_to_64n32, d_to_128n32] {
                    nv.drv.free(p);
                }
            }

            // 8.2) MXFP4 MoE Wave-8 exact 0-ULP on REAL DeepSeek shape (`dim=5120, inter=2304`, `k128=18` non-mult-of-4!)
            //      with `m_rem = 48` (tests both partial BM=32 tile [32+16] AND partial BM=64 tile [48]!)
            {
                let (e_m, e_d, e_i) = (48usize, 5120usize, 2304usize);
                let aq_e: Vec<u8> = (0..e_m * e_d).map(|i| e4m3_vals[(i * 13 + 7) % e4m3_vals.len()]).collect();
                let as_e: Vec<u8> = (0..e_m * (e_d / 32)).map(|i| 125 + ((i * 5) % 4) as u8).collect();
                let ew1q: Vec<u8> = (0..e_i * (e_d / 2)).map(|i| ((i * 7 + 1) % 16) as u8 | ((((i * 11 + 3) % 16) as u8) << 4)).collect();
                let ew1s: Vec<u8> = (0..e_i * (e_d / 32)).map(|i| 125 + ((i * 3) % 4) as u8).collect();
                let ew3q: Vec<u8> = (0..e_i * (e_d / 2)).map(|i| ((i * 5 + 2) % 16) as u8 | ((((i * 9 + 1) % 16) as u8) << 4)).collect();
                let ew3s: Vec<u8> = (0..e_i * (e_d / 32)).map(|i| 125 + ((i * 5) % 4) as u8).collect();
                let ew2q: Vec<u8> = (0..e_d * (e_i / 2)).map(|i| ((i * 3 + 5) % 16) as u8 | ((((i * 13 + 2) % 16) as u8) << 4)).collect();
                let ew2s: Vec<u8> = (0..e_d * (e_i / 32)).map(|i| 125 + ((i * 7) % 4) as u8).collect();
                let d_eaq = nv.drv.upload(&aq_e).unwrap();
                let d_eas = nv.drv.upload(&as_e).unwrap();
                let d_w1q = nv.drv.upload(&ew1q).unwrap();
                let d_w1s = nv.drv.upload(&ew1s).unwrap();
                let d_w3q = nv.drv.upload(&ew3q).unwrap();
                let d_w3s = nv.drv.upload(&ew3s).unwrap();
                let d_w2q = nv.drv.upload(&ew2q).unwrap();
                let d_w2s = nv.drv.upload(&ew2s).unwrap();
                let tk = crate::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask {
                    d_w1_q: d_w1q, d_w1_s: d_w1s, d_w3_q: d_w3q, d_w3_s: d_w3s,
                    d_w2_q: d_w2q, d_w2_s: d_w2s, pair_off: 0, pair_cnt: e_m as u32, _pad0: 0, _pad1: 0,
                };
                let d_etk = nv.drv.upload(&[tk]).unwrap();
                let d_etl32 = nv.drv.upload(&[0u32, 1]).unwrap();
                let d_etl64 = nv.drv.upload(&[0u32]).unwrap();
                let e_pt: Vec<u32> = (0..e_m as u32).collect();
                let e_ps: Vec<u32> = vec![0u32; e_m];
                let e_pw: Vec<f32> = (0..e_m).map(|i| 0.1 + 0.01 * (i as f32)).collect();
                let d_ept = nv.drv.upload(&e_pt).unwrap();
                let d_eps = nv.drv.upload(&e_ps).unwrap();
                let d_epw = nv.drv.upload(&e_pw).unwrap();
                let d_mq_ref = nv.drv.alloc(e_m * e_i).unwrap();
                let d_ms_ref = nv.drv.alloc(e_m * (e_i / 32)).unwrap();
                let d_so_ref = nv.drv.alloc(e_m * e_d * 4).unwrap();
                let d_mq_f = nv.drv.alloc(e_m * e_i).unwrap();
                let d_ms_f = nv.drv.alloc(e_m * (e_i / 32)).unwrap();
                let d_so_f = nv.drv.alloc(e_m * e_d * 4).unwrap();
                let d_mq_64 = nv.drv.alloc(e_m * e_i).unwrap();
                let d_ms_64 = nv.drv.alloc(e_m * (e_i / 32)).unwrap();
                let d_so_64 = nv.drv.alloc(e_m * e_d * 4).unwrap();

                let run_moe_pair = |fgu, fdn, dtl, nt: u32, gx_dn: u32, blk_gu: u32, blk_dn: u32, dmq, dms, dso| {
                    let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                        (d_eaq, d_eas, d_etk, dtl, d_ept, d_epw, dmq, dms, nt, e_d as u32, e_i as u32, 7.0f32);
                    let mut p1 = [
                        &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                        &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                        &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                        &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                        &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                        &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(fgu, (e_i / 32) as u32, nt, blk_gu, stream, &mut p1).unwrap(); }
                    let (mut pmq2, mut pms2, mut ptk2, mut ptl2, mut ppt2, mut pps2, mut pso2, mut pnt2, mut pi2, mut pd2, mut ptop) =
                        (dmq, dms, d_etk, dtl, d_ept, d_eps, dso, nt, e_i as u32, e_d as u32, 1u32);
                    let mut p2 = [
                        &mut pmq2 as *mut _ as *mut c_void, &mut pms2 as *mut _ as *mut c_void,
                        &mut ptk2 as *mut _ as *mut c_void, &mut ptl2 as *mut _ as *mut c_void,
                        &mut ppt2 as *mut _ as *mut c_void, &mut pps2 as *mut _ as *mut c_void,
                        &mut pso2 as *mut _ as *mut c_void, &mut pnt2 as *mut _ as *mut c_void,
                        &mut pi2 as *mut _ as *mut c_void, &mut pd2 as *mut _ as *mut c_void,
                        &mut ptop as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(fdn, gx_dn, nt, blk_dn, stream, &mut p2).unwrap(); }
                };
                run_moe_pair(f_gu32_8w, f_dn32, d_etl32, 2, (e_d / 16) as u32, 256, 128, d_mq_ref, d_ms_ref, d_so_ref);
                run_moe_pair(f_gu32_fused, f_dn32_bn32, d_etl32, 2, (e_d / 32) as u32, 256, 256, d_mq_f, d_ms_f, d_so_f);
                run_moe_pair(f_gu64_8w, f_dn64_bn32, d_etl64, 1, (e_d / 32) as u32, 256, 256, d_mq_64, d_ms_64, d_so_64);
                nv.drv.sync_stream(stream).unwrap();

                let (mut hmq_r, mut hmq_f, mut hmq_64) = (vec![0u8; e_m * e_i], vec![0u8; e_m * e_i], vec![0u8; e_m * e_i]);
                let (mut hms_r, mut hms_f, mut hms_64) = (vec![0u8; e_m * (e_i / 32)], vec![0u8; e_m * (e_i / 32)], vec![0u8; e_m * (e_i / 32)]);
                let (mut hso_r, mut hso_f, mut hso_64) = (vec![0f32; e_m * e_d], vec![0f32; e_m * e_d], vec![0f32; e_m * e_d]);
                nv.drv.download(d_mq_ref, &mut hmq_r).unwrap();
                nv.drv.download(d_mq_f, &mut hmq_f).unwrap();
                nv.drv.download(d_mq_64, &mut hmq_64).unwrap();
                nv.drv.download(d_ms_ref, &mut hms_r).unwrap();
                nv.drv.download(d_ms_f, &mut hms_f).unwrap();
                nv.drv.download(d_ms_64, &mut hms_64).unwrap();
                nv.drv.download(d_so_ref, &mut hso_r).unwrap();
                nv.drv.download(d_so_f, &mut hso_f).unwrap();
                nv.drv.download(d_so_64, &mut hso_64).unwrap();
                assert_eq!(hmq_f, hmq_r, "Wave-8 gu_bm32_8w_fused mid_q 0-ULP mismatch (dim=5120, inter=2304, m=48)");
                assert_eq!(hms_f, hms_r, "Wave-8 gu_bm32_8w_fused mid_s 0-ULP mismatch");
                assert_eq!(hmq_64, hmq_r, "Wave-8 gu_bm64_8w mid_q 0-ULP mismatch (dim=5120, inter=2304, m=48)");
                assert_eq!(hms_64, hms_r, "Wave-8 gu_bm64_8w mid_s 0-ULP mismatch");
                let u_dn32 = hso_r.iter().zip(hso_f.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
                let u_dn64 = hso_r.iter().zip(hso_64.iter()).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap();
                assert_eq!(u_dn32, 0, "Wave-8 down_bm32_bn32_8w 0-ULP mismatch (inter=2304 k128=18)");
                assert_eq!(u_dn64, 0, "Wave-8 down_bm64_bn32_8w 0-ULP mismatch (inter=2304 k128=18)");
                println!("Wave-8 MXFP4 MoE 0-ULP (dim=5120, inter=2304, k128=18, m=48): gu_bm32_fused=0, gu_bm64=0, down_bm32_bn32=0, down_bm64_bn32=0!");

                for p in [
                    d_eaq, d_eas, d_w1q, d_w1s, d_w3q, d_w3s, d_w2q, d_w2s, d_etk, d_etl32, d_etl64,
                    d_ept, d_eps, d_epw, d_mq_ref, d_ms_ref, d_so_ref, d_mq_f, d_ms_f, d_so_f, d_mq_64, d_ms_64, d_so_64,
                ] {
                    nv.drv.free(p);
                }
            }

            // 8.3) RTX 5070 DRAM-bound MoE benchmark on 16 DISTINCT experts (301 MB > L2):
            //      (a) 24 tok/exp (decode B=2048 shape): Wave-7 gu32_8w+dn32 vs Wave-8 gu32_fused+dn32_bn32
            //      (b) 48 tok/exp (prefill shape): BM=32 (2 tiles/exp) vs Wave-8 BM=64 (1 tile/exp)
            let run_gu_bench = |func, blk: u32, dtk, dtl, nt: u32, dpt, dpw, dmq, dms| {
                let (mut pa, mut pas, mut ptk, mut ptl, mut ppt, mut ppw, mut pmq, mut pms, mut pnt, mut pk, mut pi, mut plim) =
                    (d_baq, d_bas, dtk, dtl, dpt, dpw, dmq, dms, nt, bk_d as u32, bk_i as u32, 7.0f32);
                let mut p1 = [
                    &mut pa as *mut _ as *mut c_void, &mut pas as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut pnt as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut plim as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, (bk_i / 32) as u32, nt, blk, stream, &mut p1).unwrap(); }
            };
            let run_dn_bench = |func, gx: u32, blk: u32, dtk, dtl, nt: u32, dpt, dps, dmq, dms| {
                let (mut pmq, mut pms, mut ptk, mut ptl, mut ppt, mut pps, mut pso, mut pnt, mut pi, mut pd, mut ptop) =
                    (dmq, dms, dtk, dtl, dpt, dps, d_bso, nt, bk_i as u32, bk_d as u32, 6u32);
                let mut p2 = [
                    &mut pmq as *mut _ as *mut c_void, &mut pms as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut ptl as *mut _ as *mut c_void,
                    &mut ppt as *mut _ as *mut c_void, &mut pps as *mut _ as *mut c_void,
                    &mut pso as *mut _ as *mut c_void, &mut pnt as *mut _ as *mut c_void,
                    &mut pi as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                    &mut ptop as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(func, gx, nt, blk, stream, &mut p2).unwrap(); }
            };

            // (a) 16 x 24 tok
            for _ in 0..3 {
                run_gu_bench(f_gu32_fused, 256, d_btk, d_btl, bk_ne as u32, d_bpt, d_bpw, d_bmq, d_bms);
            }
            nv.drv.sync_stream(stream).unwrap();
            let tgf = Instant::now();
            for _ in 0..15 {
                run_gu_bench(f_gu32_fused, 256, d_btk, d_btl, bk_ne as u32, d_bpt, d_bpw, d_bmq, d_bms);
            }
            nv.drv.sync_stream(stream).unwrap();
            let gu32_f_us = tgf.elapsed().as_secs_f64() * 1e6 / 15.0;

            for _ in 0..3 {
                run_dn_bench(f_dn32_bn32, (bk_d / 32) as u32, 256, d_btk, d_btl, bk_ne as u32, d_bpt, d_bps, d_bmq, d_bms);
            }
            nv.drv.sync_stream(stream).unwrap();
            let tdf = Instant::now();
            for _ in 0..15 {
                run_dn_bench(f_dn32_bn32, (bk_d / 32) as u32, 256, d_btk, d_btl, bk_ne as u32, d_bpt, d_bps, d_bmq, d_bms);
            }
            nv.drv.sync_stream(stream).unwrap();
            let dn32_bn32_us = tdf.elapsed().as_secs_f64() * 1e6 / 15.0;
            let w7_tot = gu32_8_us + dn32_4_us;
            let w8_tot = gu32_f_us + dn32_bn32_us;
            let w8_gbps = (bk_ne * exp_bytes) as f64 / (w8_tot * 1e3);
            println!(
                "Wave-8 MoE 16x24 (301 MB): gu {gu32_8_us:.1} -> {gu32_f_us:.1} us ({:.2}x) | down {dn32_4_us:.1} -> {dn32_bn32_us:.1} us ({:.2}x) | total {w7_tot:.1} -> {w8_tot:.1} us ({:.2}x, {w8_gbps:.1} GB/s)",
                gu32_8_us / gu32_f_us, dn32_4_us / dn32_bn32_us, w7_tot / w8_tot
            );

            // (b) 16 x 48 tok (prefill shape: BM=32 32 tiles vs BM=64 16 tiles!)
            let ppe48 = 48usize;
            let np48 = bk_ne * ppe48;
            let tasks48: Vec<_> = (0..bk_ne).map(|e| {
                let mut t = b_tasks[e];
                t.pair_off = (e * ppe48) as u32;
                t.pair_cnt = ppe48 as u32;
                t
            }).collect();
            let tiles48_32: Vec<u32> = (0..bk_ne as u32).flat_map(|e| [(e << 16) | 0, (e << 16) | 1]).collect();
            let tiles48_64: Vec<u32> = (0..bk_ne as u32).map(|e| e << 16).collect();
            let pt48: Vec<u32> = (0..np48 as u32).map(|i| i % 64).collect();
            let ps48: Vec<u32> = (0..np48 as u32).map(|i| i % 6).collect();
            let pw48: Vec<f32> = vec![0.25f32; np48];
            let d_tk48 = nv.drv.upload(&tasks48).unwrap();
            let d_tl48_32 = nv.drv.upload(&tiles48_32).unwrap();
            let d_tl48_64 = nv.drv.upload(&tiles48_64).unwrap();
            let d_pt48 = nv.drv.upload(&pt48).unwrap();
            let d_ps48 = nv.drv.upload(&ps48).unwrap();
            let d_pw48 = nv.drv.upload(&pw48).unwrap();
            let d_mq48 = nv.drv.alloc(np48 * bk_i).unwrap();
            let d_ms48 = nv.drv.alloc(np48 * (bk_i / 32)).unwrap();

            for _ in 0..3 {
                run_gu_bench(f_gu32_fused, 256, d_tk48, d_tl48_32, (bk_ne * 2) as u32, d_pt48, d_pw48, d_mq48, d_ms48);
                run_dn_bench(f_dn32_bn32, (bk_d / 32) as u32, 256, d_tk48, d_tl48_32, (bk_ne * 2) as u32, d_pt48, d_ps48, d_mq48, d_ms48);
            }
            nv.drv.sync_stream(stream).unwrap();
            let t48_32 = Instant::now();
            for _ in 0..15 {
                run_gu_bench(f_gu32_fused, 256, d_tk48, d_tl48_32, (bk_ne * 2) as u32, d_pt48, d_pw48, d_mq48, d_ms48);
                run_dn_bench(f_dn32_bn32, (bk_d / 32) as u32, 256, d_tk48, d_tl48_32, (bk_ne * 2) as u32, d_pt48, d_ps48, d_mq48, d_ms48);
            }
            nv.drv.sync_stream(stream).unwrap();
            let m48_32_us = t48_32.elapsed().as_secs_f64() * 1e6 / 15.0;

            for _ in 0..3 {
                run_gu_bench(f_gu64_8w, 256, d_tk48, d_tl48_64, bk_ne as u32, d_pt48, d_pw48, d_mq48, d_ms48);
                run_dn_bench(f_dn64_bn32, (bk_d / 32) as u32, 256, d_tk48, d_tl48_64, bk_ne as u32, d_pt48, d_ps48, d_mq48, d_ms48);
            }
            nv.drv.sync_stream(stream).unwrap();
            let t48_64 = Instant::now();
            for _ in 0..15 {
                run_gu_bench(f_gu64_8w, 256, d_tk48, d_tl48_64, bk_ne as u32, d_pt48, d_pw48, d_mq48, d_ms48);
                run_dn_bench(f_dn64_bn32, (bk_d / 32) as u32, 256, d_tk48, d_tl48_64, bk_ne as u32, d_pt48, d_ps48, d_mq48, d_ms48);
            }
            nv.drv.sync_stream(stream).unwrap();
            let m48_64_us = t48_64.elapsed().as_secs_f64() * 1e6 / 15.0;
            println!(
                "Wave-8 MoE 16x48 (prefill, 301 MB): BM=32(fused+bn32)={m48_32_us:.1} us -> BM=64(8w+bn32)={m48_64_us:.1} us ({:.2}x)",
                m48_32_us / m48_64_us
            );
            for p in [d_tk48, d_tl48_32, d_tl48_64, d_pt48, d_ps48, d_pw48, d_mq48, d_ms48] {
                nv.drv.free(p);
            }
        }

        for p in [
            d_aq, d_as, d_wf8, d_ws8, d_wf4, d_ws4, d_ref, d_new1, d_new64, d_baq, d_bas, d_bw, d_bws, d_bo,
            d_me_aq, d_me_as, d_ew1q, d_ew1s, d_ew3q, d_ew3s, d_ew2q, d_ew2s, d_tasks, d_tiles32, d_tiles8,
            d_pt, d_ps, d_pw, d_mq_ref, d_ms_ref, d_so_ref, d_mq_8, d_ms_8, d_so_8, d_mq_32, d_ms_32, d_so_32,
            d_exp_slab, d_btk, d_btl, d_bpt, d_bps, d_bpw, d_bmq, d_bms, d_bso,
        ] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
        nv.drv.unload_module(m_mod);
    }
}
