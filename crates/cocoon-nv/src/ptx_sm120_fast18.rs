//! `cycle3-r78` Frozen-Safe High-Throughput PTX Module (`ptx_sm120_fast18.rs`).
//!
//! Strictly additive module (leaves `ptx_sm120_fast4..fast17` byte-for-byte frozen so all
//! prior evidence hashes remain valid with zero stale findings).
//!
//! Contains two clean, independently tested kernel families:
//!
//! - **Part 1 (`sm86_s8tc_v2` — Ampere `sm_86` 284-TOPS & Ada `sm_89` 660-TOPS K=64 S32-fused INT8-TC prefill):**
//!   - `sm86_f32_to_s8_g64_vec`                           — per-64 F32 -> S8 + F32 scale (`rcp.approx.f32`, 2x fewer scales)
//!   - `sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32`   — 2x `m16n8k32.s32.s8.s8.s32` fused into ONE S32 accum + L2 swizzle
//!   - `sm86_nvfp4_s8tc_v2_swiglu_gu_64x128_k64_2s_f32`   — fused Gate+Up+SwiGLU INT8-TC K=64 S32-fused + L2 swizzle
//!   - `sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32`  — dual-mode slab/ptrtbl INT8-TC MoE GU+SwiGLU K=64 S32-fused
//!   - `sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32` — dual-mode slab/ptrtbl INT8-TC MoE Down K=64 S32-fused
//!
//! - **Part 2 (`sm120_nvfp4_moe_i32` — Exact-`i32` Group-16 `dp4a.s32.s32` GPU MoE == AVX2 `vpmaddubsw+vpmaddwd` CPU MoE):**
//!   - `sm120_f32_to_s8_g16_canon_vec`                    — exact IEEE `div.rn` + `cvt.rni.s32.f32` per-16 F32 -> S8 + F32 scale
//!   - `sm120_nvfp4_moe_ptrtbl_i32_gu_f32`                — 0-ULP bit-identical to CPU `cpu_nvfp4_moe` i32 AVX2 (`cos > 0.9999`)
//!   - `sm120_nvfp4_moe_ptrtbl_i32_down_f32`              — 0-ULP bit-identical to CPU `cpu_nvfp4_moe` i32 AVX2 (`cos > 0.9999`)

use std::fmt::Write as _;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast18.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

// ============================================================================
// PART 1: sm86_s8tc_v2 (K=64 S32-fused INT8-TC + rcp.approx + L2 swizzle)
// ============================================================================

fn emit_e2m1x4_to_s8x4_swar(
    out: &mut String,
    w16_reg: &str,
    q_reg: &str,
    qnz_reg: &str,
    qsgn_reg: &str,
    dst_b32: &str,
) {
    let _ = writeln!(
        out,
        "    xor.b32 %r_ei, {w16_reg}, {qsgn_reg};\n\
         \x20   and.b32 %r_em, %r_ei, 0x7777;\n\
         \x20   prmt.b32 %r_em, %rc_m0, %rc_m1, %r_em;\n\
         \x20   mul.lo.u32 %r_ep, %r_em, {q_reg};\n\
         \x20   prmt.b32 %r_es, %rc_s0, %rc_s1, %r_ei;\n\
         \x20   and.b32 %r_es, %r_es, {qnz_reg};\n\
         \x20   mul.lo.u32 %r_ek, %r_es, 255;\n\
         \x20   xor.b32 %r_ep, %r_ep, %r_ek;\n\
         \x20   add.u32 %r_ep, %r_ep, %r_es;\n\
         \x20   mov.b32 {dst_b32}, %r_ep;"
    );
}

/// Unpack 4 E4M3 group-16 scales across a full K=64 tile using ONE `rcp.approx.f32`
/// (`q0..q3 in [0..10]`, `12 * 10 = 120 <= 127` zero overflow) and ONE combined F32 scale `fs_out`.
fn emit_unpack_4scales_k64_s8_v2(
    out: &mut String,
    cur_s: &str,
    s_boff: usize,
    fs_out: &str,
) {
    let _ = writeln!(
        out,
        "    ld.shared.b32 %sc0, [{cur_s} + {s_boff}];\n\
         \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
         \x20   // @E4M3X2_F16X2 %he0 %hw0\n\
         \x20   // @E4M3X2_F16X2 %he1 %hw1\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw1; cvt.f32.f16 %fs2, %he0; cvt.f32.f16 %fs3, %he1;\n\
         \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
         \x20   abs.f32 %fx2, %fs2; abs.f32 %fx3, %fs3; max.f32 %fx4, %fx2, %fx3;\n\
         \x20   max.f32 %fmx, %fmx, %fx4;\n\
         \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p13 rcp.approx.f32 %finv, %fmx;\n\
         \x20   mul.rn.f32 %finv, %finv, 0f41200000;\n\
         \x20   mul.rn.f32 {fs_out}, %fmx, 0f3D4CCCCD;\n\
         \x20   mul.rn.f32 %fq0, %fx0, %finv; cvt.rni.u32.f32 %q0, %fq0; min.u32 %q0, %q0, 10; setp.ne.u32 %p13, %q0, 0; selp.u32 %qn0, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs0, 0.0; selp.u32 %qs0, 0x8888, 0, %p13;\n\
         \x20   mul.rn.f32 %fq0, %fx1, %finv; cvt.rni.u32.f32 %q1, %fq0; min.u32 %q1, %q1, 10; setp.ne.u32 %p13, %q1, 0; selp.u32 %qn1, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs1, 0.0; selp.u32 %qs1, 0x8888, 0, %p13;\n\
         \x20   mul.rn.f32 %fq0, %fx2, %finv; cvt.rni.u32.f32 %q2, %fq0; min.u32 %q2, %q2, 10; setp.ne.u32 %p13, %q2, 0; selp.u32 %qn2, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs2, 0.0; selp.u32 %qs2, 0x8888, 0, %p13;\n\
         \x20   mul.rn.f32 %fq0, %fx3, %finv; cvt.rni.u32.f32 %q3, %fq0; min.u32 %q3, %q3, 10; setp.ne.u32 %p13, %q3, 0; selp.u32 %qn3, 0x01010101, 0, %p13;\n\
         \x20   setp.lt.f32 %p13, %fs3, 0.0; selp.u32 %qs3, 0x8888, 0, %p13;"
    );
}

fn emit_unpack_w_row_k64_s8(
    out: &mut String,
    cur_w: &str,
    w_boff: usize,
    ma0: &str,
    ma2: &str,
    ma4: &str,
    ma6: &str,
) {
    let w_boff16 = w_boff + 16;
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q0", "%qn0", "%qs0", ma0);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q1", "%qn1", "%qs1", ma2);
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff16}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q2", "%qn2", "%qs2", ma4);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_e2m1x4_to_s8x4_swar(out, "%r38", "%q3", "%qn3", "%qs3", ma6);
}

/// Fused K=64 S32-accum INT8 MMA: executes BOTH `m16n8k32.s32.s8.s8.s32` instructions into ONE
/// `%id0..%id3` S32 accumulator, cutting half-rate XU `cvt.rn.f32.s32` and FP32 `mul+fma` in HALF!
fn emit_s8_k64_mma_accum_v2(
    out: &mut String,
    acc_prefix: &str,
    a: usize,
    x_boff: usize,
    xs_boff: usize,
) {
    let a0 = a;
    let a1 = a + 1;
    let a2 = a + 2;
    let a3 = a + 3;
    let _ = writeln!(
        out,
        "    ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
         \x20   ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
         \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%iz, %iz, %iz, %iz}};\n\
         \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
         \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%id0, %id1, %id2, %id3}};\n\
         \x20   cvt.rn.f32.s32 %fd0, %id0; cvt.rn.f32.s32 %fd1, %id1; cvt.rn.f32.s32 %fd2, %id2; cvt.rn.f32.s32 %fd3, %id3;\n\
         \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 {acc_prefix}{a0}, %fd0, %fx4, {acc_prefix}{a0};\n\
         \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 {acc_prefix}{a1}, %fd1, %fx5, {acc_prefix}{a1};\n\
         \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 {acc_prefix}{a2}, %fd2, %fx4, {acc_prefix}{a2};\n\
         \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 {acc_prefix}{a3}, %fd3, %fx5, {acc_prefix}{a3};"
    );
}

fn emit_s8pf_v2_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p11 bra L_S8PF2_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szs;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         L_S8PF2_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8sw_v2_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
         \x20   add.u64 %rd13, %rd13, %rd_x64;\n\
         \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
         \x20   @!%p11 bra L_S8SW2_CP_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         \x20   @!%p10 bra L_S8SW2_CP_{tag};\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_S8SW2_CP_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8moe_gu_v2_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   @!%p10 bra L_S8MGU2_CPW_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         L_S8MGU2_CPW_{tag}:\n\
         \x20   @!%p11 bra L_S8MGU2_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_S8MGU2_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_s8moe_dn_v2_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p10 bra L_S8MDN2_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   @!%p11 bra L_S8MDN2_CPS_{tag};\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         L_S8MDN2_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part1_sm86_s8tc_v2_ptx() -> String {
    let mut out = String::with_capacity(64_000);

    // 1a. sm86_f32_to_s8_g64_vec (vectorized v4.f32 per-64 F32 -> S8 + F32 scale, zero div.rn!)
    // Grid: (ceil(n_g64 / 8), 1, 1), Block: (128, 1, 1) (8 half-warps = 8 groups of 64/CTA).
    out.push_str(
        "// ============================================================================\n\
         // Part 1a: sm86_f32_to_s8_g64_vec (per-64 F32 -> S8 + F32 scale, rcp.approx)\n\
         // ============================================================================\n\
         .visible .entry sm86_f32_to_s8_g64_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g64\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<12>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g64];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 3; add.u32 %r4, %r4, %r2;\n\
             setp.lt.u32 %p0, %r4, %r0;\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, 0f3C010204; // amax * (1.0 / 127.0)\n\
             @%p1 rcp.approx.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, 0f42FE0000;      // 127.0 / amax\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             and.b32 %ru0, %i0, 0xff;\n\
             and.b32 %r7,  %i1, 0xff; shl.b32 %r7, %r7,  8; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i2, 0xff; shl.b32 %r7, %r7, 16; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i3, 0xff; shl.b32 %r7, %r7, 24; or.b32 %ru0, %ru0, %r7;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             @!%p2 bra L_F2S8G64_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2S8G64_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 1b. sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32 (L2 swizzle GROUP_M=8 + K=64 S32-fused)
    // Grid: (ceil(M/128), ceil(N/128), 1), Block: (256, 1, 1), SMEM: 26,624 B, K % 64 == 0.
    out.push_str(
        "// ============================================================================\n\
         // Part 1b: sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32 (K=64 S32-fused + L2 swz)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_v2_prefill_128m128n_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szs, %r_szxs, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %fa<64>, %fd<4>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             // L2 Tile Swizzle (GROUP_M=8): keep weight tiles resident in L2 across M-groups\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8PF2_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8PF2_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd7, %r24, %r13;\n\
             shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd10, %r19; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd8, %r24, %r25; add.u64 %rd8, %rd2, %rd8;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8pf_v2_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8PF2_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8PF2_COMP;\n",
    );
    emit_s8pf_v2_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8PF2_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..8usize {
            let x_boff = bm * 512;
            let xs_boff = bm * 32;
            let a = (bn * 8 + bm) * 4;
            emit_s8_k64_mma_accum_v2(&mut out, "%fa", a, x_boff, xs_boff);
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8PF2_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8PF2_KL;\n\
         L_S8PF2_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_off = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let m_off = bm * 8;
            let a = (bn * 8 + bm) * 4;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{a0}, %fa{a0}, %fsc2; mul.rn.f32 %fa{a1}, %fa{a1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a2}, %fa{a2}, %fsc2; mul.rn.f32 %fa{a3}, %fa{a3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8PF2_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8PF2_S0_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{a0}, %fa{a0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{a2}, %fa{a2}, %fx0, %fx2;\n\
                 L_S8PF2_S0_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8PF2_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8PF2_S1_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{a1}, %fa{a1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{a3}, %fa{a3}, %fx0, %fx2;\n\
                 L_S8PF2_S1_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8PF2_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8PF2_EXIT:\n    ret;\n}\n\n");

    // 1c. sm86_nvfp4_s8tc_v2_swiglu_gu_64x128_k64_2s_f32 (L2 swizzle GROUP_M=8 + K=64 S32-fused)
    out.push_str(
        "// ============================================================================\n\
         // Part 1c: sm86_nvfp4_s8tc_v2_swiglu_gu_64x128_k64_2s_f32 (K=64 S32-fused + L2 swz)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_v2_swiglu_gu_64x128_k64_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd_x64;\n\
             .reg .f32 %cg<32>, %cu<32>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>, %ft;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             // L2 Tile Swizzle (GROUP_M=8)\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3;\n\
             div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3;\n\
             sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8SW2_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8SW2_EXIT;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd_x64, %r17;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd12, %r19; add.u64 %rd6, %rd6, %rd12; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd12, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd13, %r19; add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd7, %rd1, %rd12; add.u64 %rd8, %rd3, %rd12;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r24, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd12, %r24, %r25;\n\
             add.u64 %rd10, %rd2, %rd12; add.u64 %rd11, %rd4, %rd12;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8sw_v2_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8SW2_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8SW2_COMP;\n",
    );
    emit_s8sw_v2_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8SW2_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wgs", 32, "%fs_h");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        emit_s8_k64_mma_accum_v2(&mut out, "%cg", bm * 4, bm * 512, bm * 32);
    }
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wus", 32, "%fs_h");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        emit_s8_k64_mma_accum_v2(&mut out, "%cu", bm * 4, bm * 512, bm * 32);
    }
    out.push_str(
        "    @!%p12 bra L_S8SW2_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8SW2_KL;\n\
         L_S8SW2_EPI:\n\
             ld.param.u64 %rd14, [p_out];\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8SW2_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8SW2_W_{bm}_DN;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8SW2_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8SW2_EXIT:\n    ret;\n}\n\n");

    // 1d. sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32
    out.push_str(
        "// ============================================================================\n\
         // Part 1d: sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32 (K=64 S32-fused)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_xs[512];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %cg<16>, %cu<16>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>, %ft;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MGU2_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MGU2_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MGU2_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0];\n\
             shr.u32 %r22, %r21, 3;\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_S8MGU2_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MGU2_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MGU2_BOK;\n\
         L_S8MGU2_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MGU2_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_xq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_gw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_uw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gs]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd10, %rd2, %rdt2; add.u64 %rd10, %rd10, %rdt0;\n\
             ld.param.u32 %r20, [p_off_us]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd11, %rd2, %rdt2; add.u64 %rd11, %rd11, %rdt0;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8moe_gu_v2_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MGU2_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MGU2_COMP;\n",
    );
    emit_s8moe_gu_v2_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MGU2_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wgs", 32, "%fs_h");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wg", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU2_GSK_{bm};");
        emit_s8_k64_mma_accum_v2(&mut out, "%cg", bm * 4, bm * 512, bm * 32);
        let _ = writeln!(out, "L_S8MGU2_GSK_{bm}:");
    }
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_wus", 32, "%fs_h");
    emit_unpack_w_row_k64_s8(&mut out, "%r_cur_wu", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU2_USK_{bm};");
        emit_s8_k64_mma_accum_v2(&mut out, "%cu", bm * 4, bm * 512, bm * 32);
        let _ = writeln!(out, "L_S8MGU2_USK_{bm}:");
    }
    out.push_str(
        "    @!%p12 bra L_S8MGU2_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8MGU2_KL;\n\
         L_S8MGU2_EPI:\n\
             ld.param.u64 %rd14, [p_act];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MGU2_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MGU2_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8MGU2_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8MGU2_EXIT:\n    ret;\n}\n\n");

    // 1e. sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32
    out.push_str(
        "// ============================================================================\n\
         // Part 1e: sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32 (K=64 S32-fused)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32(\n\
             .param .u64 p_aq,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_xs[512];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_rw[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %fa<32>, %fd<4>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>, %frw;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MDN2_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MDN2_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MDN2_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %frw, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_rw; add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %frw;\n\
         L_S8MDN2_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MDN2_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MDN2_BOK;\n\
         L_S8MDN2_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MDN2_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; add.u32 %r20, %r20, 2; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_aq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_dw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19; mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128; setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_ds]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_s8moe_dn_v2_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MDN2_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MDN2_COMP;\n",
    );
    emit_s8moe_dn_v2_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MDN2_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unpack_4scales_k64_s8_v2(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_unpack_w_row_k64_s8(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..4usize {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MDN2_SK_{bn}_{bm};");
            emit_s8_k64_mma_accum_v2(&mut out, "%fa", (bn * 4 + bm) * 4, bm * 512, bm * 32);
            let _ = writeln!(out, "L_S8MDN2_SK_{bn}_{bm}:");
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8MDN2_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_S8MDN2_KL;\n\
         L_S8MDN2_EPI:\n\
             ld.param.u64 %rd14, [p_tmp];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_off = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..4usize {
            let m_off = bm * 8;
            let a = (bn * 4 + bm) * 4;
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MDN2_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fx0; mul.rn.f32 %fa{a2}, %fa{a2}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MDN2_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fx0; mul.rn.f32 %fa{a3}, %fa{a3}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8MDN2_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8MDN2_EXIT:\n    ret;\n}\n\n");

    // 1f. sm86_f32_to_s8_g64_moe_tiled:
    // 0-ULP identical to sm86_f32_to_s8_g64_vec, quantizing ONLY active rows in p_bucket_cnt[1024..]
    // for staged-DMA MoE batches (eliminates 4x redundant full-tensor activation quant per layer!).
    // Grid: (I / 64, n_batch_tiles, 1), Block: (128, 1, 1) (8 half-warps of 16 lanes = 8 rows/iter).
    out.push_str(
        "// ============================================================================\n\
         // Part 1f: sm86_f32_to_s8_g64_moe_tiled (0-ULP == sm86_f32_to_s8_g64_vec)\n\
         // ============================================================================\n\
         .visible .entry sm86_f32_to_s8_g64_moe_tiled(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<20>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd7, [p_cnt];\n\
             mov.u32 %r10, %ctaid.y;\n\
             ld.global.nc.u32 %r11, [%rd7 + 3072];\n\
             setp.ge.u32 %p0, %r10, %r11; @%p0 bra L_F2S8MT_EXIT;\n\
             add.u32 %r11, %r10, 1024; cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r11, [%rd8];\n\
             shr.u32 %r12, %r11, 16; and.b32 %r13, %r11, 65535; shl.b32 %r13, %r13, 6;\n\
             cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r14, [%rd8];\n\
             setp.ge.u32 %p0, %r13, %r14; @%p0 bra L_F2S8MT_EXIT;\n\
             sub.u32 %r15, %r14, %r13; min.u32 %r15, %r15, 64;\n\
             mov.u32 %r1, %tid.x;\n\
             ld.param.u64 %rd8, [p_pairs]; ld.param.u32 %r16, [p_max_m];\n\
             mul.wide.u32 %rd9, %r12, %r16; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;\n\
             setp.lt.u32 %p0, %r1, %r15; @!%p0 bra L_F2S8MT_SYNC;\n\
             add.u32 %r17, %r13, %r1; cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             ld.global.nc.u32 %r18, [%rd9];\n\
             shl.b32 %r19, %r1, 2; mov.u32 %r17, s_orow; add.u32 %r17, %r17, %r19;\n\
             st.shared.u32 [%r17], %r18;\n\
         L_F2S8MT_SYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_I]; shr.u32 %r0, %r0, 6; // groups_per_row = I / 64\n\
             shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r8, %ctaid.x; // g_col in 0..I/64\n\
             mov.u32 %r9, 0;\n\
         L_F2S8MT_LP:\n\
             add.u32 %r17, %r9, %r2;\n\
             setp.lt.u32 %p0, %r17, %r15;\n\
             mov.u32 %r18, 0;\n\
             shl.b32 %r19, %r17, 2; mov.u32 %r4, s_orow; add.u32 %r4, %r4, %r19;\n\
             @%p0 ld.shared.u32 %r18, [%r4];\n\
             mad.lo.u32 %r4, %r18, %r0, %r8; // global g64 id\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, 0f3C010204;\n\
             @%p1 rcp.approx.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, 0f42FE0000;\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             and.b32 %ru0, %i0, 0xff;\n\
             and.b32 %r7,  %i1, 0xff; shl.b32 %r7, %r7,  8; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i2, 0xff; shl.b32 %r7, %r7, 16; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i3, 0xff; shl.b32 %r7, %r7, 24; or.b32 %ru0, %ru0, %r7;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             @%p2 st.global.f32 [%rd6], %f8;\n\
             add.u32 %r9, %r9, 8;\n\
             setp.lt.u32 %p3, %r9, %r15; @%p3 bra L_F2S8MT_LP;\n\
         L_F2S8MT_EXIT:\n\
             ret;\n\
         }\n\n",
    );
    out
}

// ============================================================================
// PART 2: Exact-i32 Group-16 dp4a.s32.s32 GPU MoE (0-ULP == AVX2 i32 CPU MoE!)
// ============================================================================
//
// Mathematical contract (0-ULP bit-identical on x86_64 AVX2 and CUDA SM80+):
//   - E2M1_I8[16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12] (= 2 * E2M1).
//   - Group-16 activation quantization:
//       amax = max(|x[16g..+16]|)
//       xs = amax * f32(1/127) (0x3C010204), inv = div.rn.f32(127.0, amax)
//       xq[j] = clamp(rni(x[j] * inv), -127, 127) as i8
//   - Exact i32 dot over group g (16 elements):
//       dot_i32 = sum_{j=0..15} (w_i8[j] as i32) * (xq[16g + j] as i32)   (|dot_i32| <= 24384)
//   - Group contribution:
//       contrib_g = f32(dot_i32) * (e4m3_to_f32(ws[g]) * 0.5f32 * xs[g])
//     Wait: to guarantee 0-ULP order, compute `sc = (e4m3_to_f32(ws[g]) * 0.5f32) * xs[g]`,
//     accumulate `lane_acc = fma.rn.f32(cvt.rn.f32.s32(dot_i32), sc, lane_acc)` across
//     chunks `c = 0..K/512` (32 lanes, lane `t` owns group `c*32 + t`), then reduce 32 lanes
//     via exact `shfl.sync.bfly.b32` (16, 8, 4, 2, 1) tree order!
//   - SiLU * up uses identical `emit_silu_mul_canon_f32` polynomial (`0-ULP == silu_mul_canon_f32`).

fn emit_e2m1x8_to_s8x8(out: &mut String, w_u32: &str, d_lo: &str, d_hi: &str) {
    // Converts 8 E2M1 nibbles packed in `w_u32` into 8 signed i8 weights (= 2 * E2M1, nibble 8 -> 0)
    // packed as 4 bytes in `d_lo` (nibbles 0..3) and 4 bytes in `d_hi` (nibbles 4..7).
    // Uses exact 4-byte prmt lookup tables + two's complement negation (zero cross-byte carry):
    //   %rt_p0 = 0x03020100 (nibs 0..3 -> 0, 1, 2, 3)
    //   %rt_p1 = 0x0C080604 (nibs 4..7 -> 4, 6, 8, 12)
    //   %rt_s0 = 0x80808000 (byte 0 = 0x00 so nib 8 -> 0x00; bytes 1..3 = 0x80 -> nibs 9..11 -> 0xFF)
    //   %rt_s1 = 0x80808080 (bytes 4..7 = 0x80 -> nibs 12..15 -> 0xFF)
    let _ = writeln!(
        out,
        "    and.b32 %r_n, {w_u32}, 0x0000FFFF;\n\
         \x20   and.b32 %r_lo, %r_n, 0x7777;\n\
         \x20   prmt.b32 %r_vp, %rt_p0, %rt_p1, %r_lo;\n\
         \x20   prmt.b32 %r_sm, %rt_s0, %rt_s1, %r_n;\n\
         \x20   and.b32 %r_sm, %r_sm, 0x01010101;\n\
         \x20   mul.lo.u32 %r_vn, %r_sm, 255;\n\
         \x20   xor.b32 %r_vp, %r_vp, %r_vn;\n\
         \x20   add.u32 {d_lo}, %r_vp, %r_sm;\n\
         \x20   shr.u32 %r_n, {w_u32}, 16;\n\
         \x20   and.b32 %r_lo, %r_n, 0x7777;\n\
         \x20   prmt.b32 %r_vp, %rt_p0, %rt_p1, %r_lo;\n\
         \x20   prmt.b32 %r_sm, %rt_s0, %rt_s1, %r_n;\n\
         \x20   and.b32 %r_sm, %r_sm, 0x01010101;\n\
         \x20   mul.lo.u32 %r_vn, %r_sm, 255;\n\
         \x20   xor.b32 %r_vp, %r_vp, %r_vn;\n\
         \x20   add.u32 {d_hi}, %r_vp, %r_sm;"
    );
}

fn emit_silu_mul_canon_f32(out: &mut String, g: &str, u: &str, dst: &str) {
    let _ = writeln!(
        out,
        "    neg.f32 %ft0, {g};\n\
         \x20   max.f32 %ft0, %ft0, 0fC2AE0000; min.f32 %ft0, %ft0, 0f42AE0000;\n\
         \x20   mul.rn.f32 %ft1, %ft0, 0f3FB8AA3B;\n\
         \x20   cvt.rni.s32.f32 %ri_k, %ft1; cvt.rn.f32.s32 %ft2, %ri_k;\n\
         \x20   sub.rn.f32 %ft2, %ft1, %ft2;\n\
         \x20   fma.rn.f32 %ft3, %ft2, 0f3AAF9324, 0f3C1E722A;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3D63578A;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3E75FCC9;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3F317218;\n\
         \x20   fma.rn.f32 %ft3, %ft2, %ft3, 0f3F800000;\n\
         \x20   add.s32 %ri_k, %ri_k, 127; shl.b32 %ri_k, %ri_k, 23; mov.b32 %ft4, %ri_k;\n\
         \x20   mul.rn.f32 %ft3, %ft3, %ft4; add.rn.f32 %ft3, %ft3, 0f3F800000;\n\
         \x20   div.rn.f32 %ft3, 0f3F800000, %ft3;\n\
         \x20   mul.rn.f32 %ft0, {g}, %ft3; mul.rn.f32 {dst}, %ft0, {u};"
    );
}

fn build_part2_i32_dp4a_moe_ptx() -> String {
    let mut out = String::with_capacity(32_000);

    // 2a. sm120_f32_to_s8_g16_canon_vec: exact IEEE-754 group-16 F32 -> S8 + F32 scale.
    // Grid: (ceil(n_g16 / 32), 1, 1), Block: (128, 1, 1) (4 threads per group of 16 -> 32 groups/CTA).
    out.push_str(
        "// ============================================================================\n\
         // Part 2a: sm120_f32_to_s8_g16_canon_vec (exact IEEE per-16 F32 -> S8 + F32 scale)\n\
         // ============================================================================\n\
         .visible .entry sm120_f32_to_s8_g16_canon_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g16\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<12>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g16];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 2; and.b32 %r3, %r1, 3;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r2;\n\
             setp.lt.u32 %p0, %r4, %r0;\n\
             shl.b32 %r5, %r4, 4; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, 0f3C010204;\n\
             @%p1 div.rn.f32 %f9, 0f42FE0000, %f4;\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
             cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
             cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
             cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
             and.b32 %ru0, %i0, 0xff;\n\
             and.b32 %r7,  %i1, 0xff; shl.b32 %r7, %r7,  8; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i2, 0xff; shl.b32 %r7, %r7, 16; or.b32 %ru0, %ru0, %r7;\n\
             and.b32 %r7,  %i3, 0xff; shl.b32 %r7, %r7, 24; or.b32 %ru0, %ru0, %r7;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             @!%p2 bra L_F2S8G16_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2S8G16_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 2b. sm120_nvfp4_moe_ptrtbl_i32_gu_f32:
    // Exact-i32 group-16 dp4a.s32.s32 dual-mode (slab OR ptrtbl) MoE Gate+Up+SwiGLU for M=1..8+.
    // Uses the exact bucket interface (p_bucket_pairs, p_bucket_cnt) as canon_bn8_gu!
    // Grid: (ceil(I / 16), grid_y, 1), Block: (256, 1, 1) -> 8 warps x 2 output rows = 16 rows/CTA.
    // Cooperatively caches the active 512-element K-chunk of x_q (4 KiB) + x_s (1 KiB) into SMEM
    // ONCE per K-step and reuses across all 16 rows x {Gate, Up} (32x reuse, 2x fewer CTAs).
    // 100% 0-ULP bit-identical to CPU `cpu_nvfp4_moe` i32 AVX2 kernel!
    out.push_str(
        "// ============================================================================\n\
         // Part 2b: sm120_nvfp4_moe_ptrtbl_i32_gu_f32 (SMEM 2r/warp, 0-ULP == CPU AVX2)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_i32_gu_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_exp_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_act_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_tok[8];\n\
             .shared .align 16 .u32 s_orow[8];\n\
             .shared .align 16 .b8  s_xq[4096];\n\
             .shared .align 16 .f32 s_xs[256];\n\
             .reg .pred %p<10>;\n\
             .reg .u32 %r<36>, %r_n, %r_lo, %r_vp, %r_vn, %r_sm;\n\
             .reg .u32 %rt_p0, %rt_p1, %rt_n0, %rt_n1, %rt_s0, %rt_s1;\n\
             .reg .u32 %w0, %w1, %d0, %d1, %d2, %d3, %x0, %x1, %x2, %x3, %ws_b;\n\
             .reg .s32 %dot, %ri_k;\n\
             .reg .u64 %rd<16>, %rd_xq, %rd_xs, %rd_base, %rd_gw0, %rd_gs0, %rd_uw0, %rd_us0;\n\
             .reg .u64 %rd_gw, %rd_gs, %rd_uw, %rd_us, %rd_act, %rd_bp, %rd_wrow, %rd_srow, %rd_tmp;\n\
             .reg .f32 %ag<8>, %au<8>, %bg<8>, %bu<8>, %fsc, %fxs, %fws, %fs2g, %fs2u, %fd, %fg, %fu, %ft<6>;\n\
             .reg .b16 %he, %he2;\n\
             .reg .b32 %hw;\n\
             mov.u32 %rt_p0, 0x03020100; mov.u32 %rt_p1, 0x0C080604;\n\
             mov.u32 %rt_n0, 0xFDFEFF00; mov.u32 %rt_n1, 0xF4F8FAFC;\n\
             mov.u32 %rt_s0, 0x80808000; mov.u32 %rt_s1, 0x80808080;\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r13, [p_I]; ld.param.u32 %r24, [p_max_m];\n\
             mov.u32 %r5, %tid.x; shr.u32 %r6, %r5, 5; and.b32 %r7, %r5, 31;\n\
             mov.u32 %r14, %ctaid.x; shl.b32 %r14, %r14, 4; shl.b32 %r30, %r6, 1; add.u32 %r14, %r14, %r30;\n\
             add.u32 %r31, %r14, 1;\n\
             ld.param.u64 %rd0, [p_bucket_cnt];\n\
             mov.u32 %r0, %ctaid.y; add.u32 %r0, %r0, 256;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n\
             ld.global.nc.u32 %r3, [%rd1]; // eid\n\
             setp.eq.u32 %p0, %r3, 0xffffffff; @%p0 bra L_I32GU_EXIT;\n\
             cvt.u64.u32 %rd1, %r3; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n\
             ld.global.nc.u32 %r25, [%rd1]; // total cnt\n\
             setp.eq.u32 %p0, %r25, 0; @%p0 bra L_I32GU_EXIT;\n\
             ld.param.u64 %rd2, [p_exp_ptrs];\n\
             setp.ne.u64 %p0, %rd2, 0; @%p0 bra L_I32GU_TBL;\n\
             ld.param.u64 %rd1, [p_slab]; ld.param.u64 %rd3, [p_stride];\n\
             cvt.u64.u32 %rd_base, %r3; mul.lo.u64 %rd_base, %rd_base, %rd3; add.u64 %rd_base, %rd1, %rd_base;\n\
             bra L_I32GU_BOK;\n\
         L_I32GU_TBL:\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 3; add.u64 %rd3, %rd2, %rd3;\n\
             ld.global.nc.u64 %rd_base, [%rd3];\n\
             setp.eq.u64 %p0, %rd_base, 0; @%p0 bra L_I32GU_EXIT;\n\
         L_I32GU_BOK:\n\
             ld.param.u64 %rd_xq, [p_xq]; ld.param.u64 %rd_xs, [p_xs]; ld.param.u64 %rd_act, [p_act_out];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             mul.lo.u32 %r15, %r3, 3; cvt.u64.u32 %rd3, %r15; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;\n\
             ld.global.nc.f32 %fs2g, [%rd3 + 0]; ld.global.nc.f32 %fs2u, [%rd3 + 4];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             mul.wide.u32 %rd4, %r3, %r24; shl.b64 %rd4, %rd4, 2; add.u64 %rd_bp, %rd3, %rd4;\n\
             sub.u32 %r27, %r13, 1; min.u32 %r28, %r14, %r27;\n\
             shr.u32 %r16, %r12, 1; cvt.u64.u32 %rd_wrow, %r16; mul.wide.u32 %rd4, %r28, %r16;\n\
             ld.param.u32 %r15, [p_off_gw]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_gw0, %rd_base, %rd5; add.u64 %rd_gw0, %rd_gw0, %rd4;\n\
             ld.param.u32 %r15, [p_off_uw]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_uw0, %rd_base, %rd5; add.u64 %rd_uw0, %rd_uw0, %rd4;\n\
             shr.u32 %r17, %r12, 4; cvt.u64.u32 %rd_srow, %r17; mul.wide.u32 %rd4, %r28, %r17;\n\
             ld.param.u32 %r15, [p_off_gs]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_gs0, %rd_base, %rd5; add.u64 %rd_gs0, %rd_gs0, %rd4;\n\
             ld.param.u32 %r15, [p_off_us]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_us0, %rd_base, %rd5; add.u64 %rd_us0, %rd_us0, %rd4;\n\
             shl.b32 %r18, %r7, 3; cvt.u64.u32 %rd6, %r18; add.u64 %rd_gw0, %rd_gw0, %rd6; add.u64 %rd_uw0, %rd_uw0, %rd6;\n\
             cvt.u64.u32 %rd6, %r7; add.u64 %rd_gs0, %rd_gs0, %rd6; add.u64 %rd_us0, %rd_us0, %rd6;\n\
             setp.lt.u32 %p5, %r14, %r13;\n\
             setp.lt.u32 %p6, %r31, %r13;\n\
             // SMEM lane offsets for cooperative load and warp read: s_xq_rd = s_xq + lane*16, s_xs_rd = s_xs + lane*4\n\
             shl.b32 %r32, %r7, 4; mov.u32 %r33, s_xq; add.u32 %r32, %r33, %r32;\n\
             shl.b32 %r33, %r7, 2; mov.u32 %r34, s_xs; add.u32 %r33, %r34, %r33;\n\
             // Cooperative store offset: warp %r6 = token slot 0..7, lane %r7 = group 0..31\n\
             shl.b32 %r34, %r6, 9; add.u32 %r34, %r32, %r34;\n\
             shl.b32 %r35, %r6, 7; add.u32 %r35, %r33, %r35;\n\
             mov.u32 %r26, 0;\n\
         L_I32GU_T0:\n\
             setp.ge.u32 %p0, %r26, %r25; @%p0 bra L_I32GU_EXIT;\n\
             sub.u32 %r4, %r25, %r26; min.u32 %r4, %r4, 8;\n\
             setp.lt.u32 %p1, %r5, %r4; @!%p1 bra L_I32GU_TSYNC;\n\
             add.u32 %r8, %r26, %r5; cvt.u64.u32 %rd4, %r8; shl.b64 %rd4, %rd4, 2; add.u64 %rd5, %rd_bp, %rd4;\n\
             ld.global.nc.u32 %r10, [%rd5];\n\
             shr.u32 %r9, %r10, 3;\n\
             shl.b32 %r8, %r5, 2;\n\
             mov.u32 %r11, s_tok;  add.u32 %r11, %r11, %r8; st.shared.u32 [%r11], %r9;\n\
             mov.u32 %r11, s_orow; add.u32 %r11, %r11, %r8; st.shared.u32 [%r11], %r10;\n\
         L_I32GU_TSYNC:\n\
             bar.sync 0;\n\
             // Precompute per-warp cooperative load token index (warp %r6 loads token %r6 if %r6 < %r4)\n\
             setp.lt.u32 %p7, %r6, %r4;\n\
             mov.u32 %r29, 0;\n\
             shl.b32 %r8, %r6, 2; mov.u32 %r11, s_tok; add.u32 %r11, %r11, %r8;\n\
             @%p7 ld.shared.u32 %r29, [%r11];\n\
             mov.u64 %rd_gw, %rd_gw0; mov.u64 %rd_uw, %rd_uw0;\n\
             mov.u64 %rd_gs, %rd_gs0; mov.u64 %rd_us, %rd_us0;\n",
    );
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    mov.f32 %ag{r}, 0.0; mov.f32 %au{r}, 0.0; mov.f32 %bg{r}, 0.0; mov.f32 %bu{r}, 0.0;"
        );
    }
    out.push_str(
        "    mov.u32 %r19, 0;\n\
         L_I32GU_KL:\n\
             add.u32 %r20, %r19, %r7;\n\
             setp.lt.u32 %p8, %r20, %r17;\n\
             and.pred %p9, %p7, %p8;\n\
             @!%p9 bra L_I32GU_LDSK;\n\
             mul.wide.u32 %rd7, %r29, %r12; shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd8, %r22; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd_xq, %rd7;\n\
             ld.global.nc.v4.u32 {%x0, %x1, %x2, %x3}, [%rd7];\n\
             st.shared.v4.u32 [%r34], {%x0, %x1, %x2, %x3};\n\
             mul.wide.u32 %rd9, %r29, %r17; cvt.u64.u32 %rd10, %r20; add.u64 %rd9, %rd9, %rd10; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_xs, %rd9;\n\
             ld.global.nc.f32 %fxs, [%rd9];\n\
             st.shared.f32 [%r35], %fxs;\n\
         L_I32GU_LDSK:\n\
             bar.sync 0;\n\
             @!%p8 bra L_I32GU_KSTEP;\n\
             @!%p5 bra L_I32GU_R1;\n\
             // --- Row 0 Gate ---\n\
             ld.global.nc.v2.u32 {%w0, %w1}, [%rd_gw];\n\
             ld.global.nc.u8 %ws_b, [%rd_gs];\n\
             cvt.u16.u32 %he, %ws_b;\n\
             // @E4M3X2_F16X2 %he %hw\n\
             mov.b32 {%he, %he2}, %hw; cvt.f32.f16 %fws, %he; mul.rn.f32 %fws, %fws, 0f3F000000;\n",
    );
    emit_e2m1x8_to_s8x8(&mut out, "%w0", "%d0", "%d1");
    emit_e2m1x8_to_s8x8(&mut out, "%w1", "%d2", "%d3");
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32GU_R0G_DN;\n\
             \x20   ld.shared.v4.u32 {{%x0, %x1, %x2, %x3}}, [%r32 + {xoff}];\n\
             \x20   ld.shared.f32 %fxs, [%r33 + {soff}];\n\
             \x20   mov.s32 %dot, 0;\n\
             \x20   dp4a.s32.s32 %dot, %d0, %x0, %dot; dp4a.s32.s32 %dot, %d1, %x1, %dot;\n\
             \x20   dp4a.s32.s32 %dot, %d2, %x2, %dot; dp4a.s32.s32 %dot, %d3, %x3, %dot;\n\
             \x20   cvt.rn.f32.s32 %fd, %dot; mul.rn.f32 %fsc, %fws, %fxs; fma.rn.f32 %ag{r}, %fd, %fsc, %ag{r};",
            xoff = r * 512,
            soff = r * 128
        );
    }
    out.push_str(
        "L_I32GU_R0G_DN:\n\
             // --- Row 0 Up ---\n\
             ld.global.nc.v2.u32 {%w0, %w1}, [%rd_uw];\n\
             ld.global.nc.u8 %ws_b, [%rd_us];\n\
             cvt.u16.u32 %he, %ws_b;\n\
             // @E4M3X2_F16X2 %he %hw\n\
             mov.b32 {%he, %he2}, %hw; cvt.f32.f16 %fws, %he; mul.rn.f32 %fws, %fws, 0f3F000000;\n",
    );
    emit_e2m1x8_to_s8x8(&mut out, "%w0", "%d0", "%d1");
    emit_e2m1x8_to_s8x8(&mut out, "%w1", "%d2", "%d3");
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32GU_R1;\n\
             \x20   ld.shared.v4.u32 {{%x0, %x1, %x2, %x3}}, [%r32 + {xoff}];\n\
             \x20   ld.shared.f32 %fxs, [%r33 + {soff}];\n\
             \x20   mov.s32 %dot, 0;\n\
             \x20   dp4a.s32.s32 %dot, %d0, %x0, %dot; dp4a.s32.s32 %dot, %d1, %x1, %dot;\n\
             \x20   dp4a.s32.s32 %dot, %d2, %x2, %dot; dp4a.s32.s32 %dot, %d3, %x3, %dot;\n\
             \x20   cvt.rn.f32.s32 %fd, %dot; mul.rn.f32 %fsc, %fws, %fxs; fma.rn.f32 %au{r}, %fd, %fsc, %au{r};",
            xoff = r * 512,
            soff = r * 128
        );
    }
    out.push_str(
        "L_I32GU_R1:\n\
             @!%p6 bra L_I32GU_KSTEP;\n\
             // --- Row 1 Gate ---\n\
             add.u64 %rd_tmp, %rd_gw, %rd_wrow; ld.global.nc.v2.u32 {%w0, %w1}, [%rd_tmp];\n\
             add.u64 %rd_tmp, %rd_gs, %rd_srow; ld.global.nc.u8 %ws_b, [%rd_tmp];\n\
             cvt.u16.u32 %he, %ws_b;\n\
             // @E4M3X2_F16X2 %he %hw\n\
             mov.b32 {%he, %he2}, %hw; cvt.f32.f16 %fws, %he; mul.rn.f32 %fws, %fws, 0f3F000000;\n",
    );
    emit_e2m1x8_to_s8x8(&mut out, "%w0", "%d0", "%d1");
    emit_e2m1x8_to_s8x8(&mut out, "%w1", "%d2", "%d3");
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32GU_R1G_DN;\n\
             \x20   ld.shared.v4.u32 {{%x0, %x1, %x2, %x3}}, [%r32 + {xoff}];\n\
             \x20   ld.shared.f32 %fxs, [%r33 + {soff}];\n\
             \x20   mov.s32 %dot, 0;\n\
             \x20   dp4a.s32.s32 %dot, %d0, %x0, %dot; dp4a.s32.s32 %dot, %d1, %x1, %dot;\n\
             \x20   dp4a.s32.s32 %dot, %d2, %x2, %dot; dp4a.s32.s32 %dot, %d3, %x3, %dot;\n\
             \x20   cvt.rn.f32.s32 %fd, %dot; mul.rn.f32 %fsc, %fws, %fxs; fma.rn.f32 %bg{r}, %fd, %fsc, %bg{r};",
            xoff = r * 512,
            soff = r * 128
        );
    }
    out.push_str(
        "L_I32GU_R1G_DN:\n\
             // --- Row 1 Up ---\n\
             add.u64 %rd_tmp, %rd_uw, %rd_wrow; ld.global.nc.v2.u32 {%w0, %w1}, [%rd_tmp];\n\
             add.u64 %rd_tmp, %rd_us, %rd_srow; ld.global.nc.u8 %ws_b, [%rd_tmp];\n\
             cvt.u16.u32 %he, %ws_b;\n\
             // @E4M3X2_F16X2 %he %hw\n\
             mov.b32 {%he, %he2}, %hw; cvt.f32.f16 %fws, %he; mul.rn.f32 %fws, %fws, 0f3F000000;\n",
    );
    emit_e2m1x8_to_s8x8(&mut out, "%w0", "%d0", "%d1");
    emit_e2m1x8_to_s8x8(&mut out, "%w1", "%d2", "%d3");
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32GU_KSTEP;\n\
             \x20   ld.shared.v4.u32 {{%x0, %x1, %x2, %x3}}, [%r32 + {xoff}];\n\
             \x20   ld.shared.f32 %fxs, [%r33 + {soff}];\n\
             \x20   mov.s32 %dot, 0;\n\
             \x20   dp4a.s32.s32 %dot, %d0, %x0, %dot; dp4a.s32.s32 %dot, %d1, %x1, %dot;\n\
             \x20   dp4a.s32.s32 %dot, %d2, %x2, %dot; dp4a.s32.s32 %dot, %d3, %x3, %dot;\n\
             \x20   cvt.rn.f32.s32 %fd, %dot; mul.rn.f32 %fsc, %fws, %fxs; fma.rn.f32 %bu{r}, %fd, %fsc, %bu{r};",
            xoff = r * 512,
            soff = r * 128
        );
    }
    out.push_str(
        "L_I32GU_KSTEP:\n\
             bar.sync 0;\n\
             add.u64 %rd_gw, %rd_gw, 256; add.u64 %rd_uw, %rd_uw, 256;\n\
             add.u64 %rd_gs, %rd_gs,  32; add.u64 %rd_us, %rd_us,  32;\n\
             add.u32 %r19, %r19, 32;\n\
             setp.lt.u32 %p2, %r19, %r17; @%p2 bra L_I32GU_KL;\n\
         L_I32GU_RED:\n\
             @!%p5 bra L_I32GU_TNEXT;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32GU_TNEXT;");
        for off in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %ag{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %ag{r}, %ag{r}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft1, %au{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %au{r}, %au{r}, %ft1;\n\
                 \x20   shfl.sync.bfly.b32 %ft2, %bg{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %bg{r}, %bg{r}, %ft2;\n\
                 \x20   shfl.sync.bfly.b32 %ft3, %bu{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %bu{r}, %bu{r}, %ft3;"
            );
        }
        let _ = writeln!(
            out,
            "    setp.eq.u32 %p4, %r7, 0; @!%p4 bra L_I32GU_NEXT_{r};\n\
             \x20   ld.shared.u32 %r21, [s_orow + {roff}];\n\
             \x20   mul.wide.u32 %rd7, %r21, %r13; cvt.u64.u32 %rd8, %r14; add.u64 %rd7, %rd7, %rd8;\n\
             \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd_act, %rd7;\n\
             \x20   mul.rn.f32 %fg, %ag{r}, %fs2g; mul.rn.f32 %fu, %au{r}, %fs2u;",
            roff = r * 4
        );
        emit_silu_mul_canon_f32(&mut out, "%fg", "%fu", "%ft5");
        let _ = writeln!(
            out,
            "    st.global.f32 [%rd7], %ft5;\n\
             \x20   @!%p6 bra L_I32GU_NEXT_{r};\n\
             \x20   mul.rn.f32 %fg, %bg{r}, %fs2g; mul.rn.f32 %fu, %bu{r}, %fs2u;"
        );
        emit_silu_mul_canon_f32(&mut out, "%fg", "%fu", "%ft5");
        let _ = writeln!(
            out,
            "    st.global.f32 [%rd7 + 4], %ft5;\n\
             L_I32GU_NEXT_{r}:"
        );
    }
    out.push_str(
        "L_I32GU_TNEXT:\n\
             add.u32 %r26, %r26, 8;\n\
             bar.sync 0;\n\
             bra L_I32GU_T0;\n\
         L_I32GU_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 2c. sm120_nvfp4_moe_ptrtbl_i32_down_f32:
    // Exact-i32 group-16 dp4a.s32.s32 dual-mode (slab OR ptrtbl) MoE Down (0-ULP == CPU AVX2 i32 MoE!).
    // Uses the exact bucket interface (p_bucket_pairs, p_bucket_wts, p_bucket_cnt) as canon_w16_down!
    // Grid: (ceil(H / 32), grid_y, 1), Block: (256, 1, 1) -> 8 warps x 4 rows = 32 rows/CTA (4x fewer CTAs!).
    // Cooperatively caches the 512-element K-chunk of a_q (4 KiB) + a_s (1 KiB) into SMEM ONCE per K-step
    // and reuses across all 32 output rows (32x activation reuse, 0-ULP identical to CPU AVX2!).
    out.push_str(
        "// ============================================================================\n\
         // Part 2c: sm120_nvfp4_moe_ptrtbl_i32_down_f32 (SMEM 4r/warp, 0-ULP == CPU AVX2)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_i32_down_f32(\n\
             .param .u64 p_aq,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_exp_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_tmp_out,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_orow[8];\n\
             .shared .align 16 .f32 s_wt[8];\n\
             .shared .align 16 .b8  s_aq[4096];\n\
             .shared .align 16 .f32 s_as[256];\n\
             .reg .pred %p<12>;\n\
             .reg .u32 %r<36>, %r_n, %r_lo, %r_vp, %r_vn, %r_sm;\n\
             .reg .u32 %rt_p0, %rt_p1, %rt_n0, %rt_n1, %rt_s0, %rt_s1;\n\
             .reg .u32 %w0, %w1, %d0, %d1, %d2, %d3, %x0, %x1, %x2, %x3, %ws_b;\n\
             .reg .s32 %dot, %ri_k;\n\
             .reg .u64 %rd<16>, %rd_aq, %rd_as, %rd_base, %rd_dw0, %rd_ds0, %rd_dw, %rd_ds, %rd_tmp, %rd_bp, %rd_bw;\n\
             .reg .u64 %rd_wrow, %rd_srow, %rd_wp, %rd_sp;\n\
             .reg .f32 %a0_<8>, %a1_<8>, %a2_<8>, %a3_<8>, %fsc, %fxs, %fws, %fs2d, %fd, %fwt, %ft<4>;\n\
             .reg .b16 %he, %he2;\n\
             .reg .b32 %hw;\n\
             mov.u32 %rt_p0, 0x03020100; mov.u32 %rt_p1, 0x0C080604;\n\
             mov.u32 %rt_n0, 0xFDFEFF00; mov.u32 %rt_n1, 0xF4F8FAFC;\n\
             mov.u32 %rt_s0, 0x80808000; mov.u32 %rt_s1, 0x80808080;\n\
             ld.param.u32 %r13, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r24, [p_max_m];\n\
             mov.u32 %r5, %tid.x; shr.u32 %r6, %r5, 5; and.b32 %r7, %r5, 31;\n\
             mov.u32 %r14, %ctaid.x; shl.b32 %r14, %r14, 5; shl.b32 %r30, %r6, 2; add.u32 %r14, %r14, %r30;\n\
             ld.param.u64 %rd0, [p_bucket_cnt];\n\
             mov.u32 %r0, %ctaid.y; add.u32 %r0, %r0, 256;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n\
             ld.global.nc.u32 %r3, [%rd1]; // eid\n\
             setp.eq.u32 %p0, %r3, 0xffffffff; @%p0 bra L_I32DN_EXIT;\n\
             cvt.u64.u32 %rd1, %r3; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;\n\
             ld.global.nc.u32 %r25, [%rd1]; // total cnt\n\
             setp.eq.u32 %p0, %r25, 0; @%p0 bra L_I32DN_EXIT;\n\
             ld.param.u64 %rd2, [p_exp_ptrs];\n\
             setp.ne.u64 %p0, %rd2, 0; @%p0 bra L_I32DN_TBL;\n\
             ld.param.u64 %rd1, [p_slab]; ld.param.u64 %rd3, [p_stride];\n\
             cvt.u64.u32 %rd_base, %r3; mul.lo.u64 %rd_base, %rd_base, %rd3; add.u64 %rd_base, %rd1, %rd_base;\n\
             bra L_I32DN_BOK;\n\
         L_I32DN_TBL:\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 3; add.u64 %rd3, %rd2, %rd3;\n\
             ld.global.nc.u64 %rd_base, [%rd3];\n\
             setp.eq.u64 %p0, %rd_base, 0; @%p0 bra L_I32DN_EXIT;\n\
         L_I32DN_BOK:\n\
             ld.param.u64 %rd_aq, [p_aq]; ld.param.u64 %rd_as, [p_as]; ld.param.u64 %rd_tmp, [p_tmp_out];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             mul.lo.u32 %r15, %r3, 3; add.u32 %r15, %r15, 2; cvt.u64.u32 %rd3, %r15; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd2, %rd3;\n\
             ld.global.nc.f32 %fs2d, [%rd3];\n\
             ld.param.u64 %rd3, [p_bucket_pairs]; ld.param.u64 %rd1, [p_bucket_wts];\n\
             mul.wide.u32 %rd4, %r3, %r24; shl.b64 %rd4, %rd4, 2;\n\
             add.u64 %rd_bp, %rd3, %rd4; add.u64 %rd_bw, %rd1, %rd4;\n\
             sub.u32 %r27, %r13, 1; min.u32 %r28, %r14, %r27;\n\
             shr.u32 %r16, %r12, 1; cvt.u64.u32 %rd_wrow, %r16; mul.wide.u32 %rd4, %r28, %r16;\n\
             ld.param.u32 %r15, [p_off_dw]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_dw0, %rd_base, %rd5; add.u64 %rd_dw0, %rd_dw0, %rd4;\n\
             shr.u32 %r17, %r12, 4; cvt.u64.u32 %rd_srow, %r17; mul.wide.u32 %rd4, %r28, %r17;\n\
             ld.param.u32 %r15, [p_off_ds]; cvt.u64.u32 %rd5, %r15; add.u64 %rd_ds0, %rd_base, %rd5; add.u64 %rd_ds0, %rd_ds0, %rd4;\n\
             shl.b32 %r18, %r7, 3; cvt.u64.u32 %rd6, %r18; add.u64 %rd_dw0, %rd_dw0, %rd6;\n\
             cvt.u64.u32 %rd6, %r7; add.u64 %rd_ds0, %rd_ds0, %rd6;\n\
             add.u32 %r31, %r14, 0; setp.lt.u32 %p5, %r31, %r13;\n\
             add.u32 %r31, %r14, 1; setp.lt.u32 %p6, %r31, %r13;\n\
             add.u32 %r31, %r14, 2; setp.lt.u32 %p10, %r31, %r13;\n\
             add.u32 %r31, %r14, 3; setp.lt.u32 %p11, %r31, %r13;\n\
             shl.b32 %r32, %r7, 4; mov.u32 %r33, s_aq; add.u32 %r32, %r33, %r32;\n\
             shl.b32 %r33, %r7, 2; mov.u32 %r34, s_as; add.u32 %r33, %r34, %r33;\n\
             shl.b32 %r34, %r6, 9; add.u32 %r34, %r32, %r34;\n\
             shl.b32 %r35, %r6, 7; add.u32 %r35, %r33, %r35;\n\
             mov.u32 %r26, 0;\n\
         L_I32DN_T0:\n\
             setp.ge.u32 %p0, %r26, %r25; @%p0 bra L_I32DN_EXIT;\n\
             sub.u32 %r4, %r25, %r26; min.u32 %r4, %r4, 8;\n\
             setp.lt.u32 %p1, %r5, %r4; @!%p1 bra L_I32DN_TSYNC;\n\
             add.u32 %r8, %r26, %r5; cvt.u64.u32 %rd4, %r8; shl.b64 %rd4, %rd4, 2;\n\
             add.u64 %rd5, %rd_bp, %rd4; ld.global.nc.u32 %r9,  [%rd5];\n\
             add.u64 %rd5, %rd_bw, %rd4; ld.global.nc.f32 %fwt, [%rd5];\n\
             shl.b32 %r8, %r5, 2;\n\
             mov.u32 %r11, s_orow; add.u32 %r11, %r11, %r8; st.shared.u32 [%r11], %r9;\n\
             mov.u32 %r11, s_wt;   add.u32 %r11, %r11, %r8; st.shared.f32 [%r11], %fwt;\n\
         L_I32DN_TSYNC:\n\
             bar.sync 0;\n\
             setp.lt.u32 %p7, %r6, %r4;\n\
             mov.u32 %r29, 0;\n\
             shl.b32 %r8, %r6, 2; mov.u32 %r11, s_orow; add.u32 %r11, %r11, %r8;\n\
             @%p7 ld.shared.u32 %r29, [%r11];\n\
             mov.u64 %rd_dw, %rd_dw0; mov.u64 %rd_ds, %rd_ds0;\n",
    );
    for r in 0..8 {
        let _ = writeln!(
            out,
            "    mov.f32 %a0_{r}, 0.0; mov.f32 %a1_{r}, 0.0; mov.f32 %a2_{r}, 0.0; mov.f32 %a3_{r}, 0.0;"
        );
    }
    out.push_str(
        "    mov.u32 %r19, 0;\n\
         L_I32DN_KL:\n\
             add.u32 %r20, %r19, %r7;\n\
             setp.lt.u32 %p8, %r20, %r17;\n\
             and.pred %p9, %p7, %p8;\n\
             @!%p9 bra L_I32DN_LDSK;\n\
             mul.wide.u32 %rd7, %r29, %r12; shl.b32 %r22, %r20, 4; cvt.u64.u32 %rd8, %r22; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd_aq, %rd7;\n\
             ld.global.nc.v4.u32 {%x0, %x1, %x2, %x3}, [%rd7];\n\
             st.shared.v4.u32 [%r34], {%x0, %x1, %x2, %x3};\n\
             mul.wide.u32 %rd9, %r29, %r17; cvt.u64.u32 %rd10, %r20; add.u64 %rd9, %rd9, %rd10; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_as, %rd9;\n\
             ld.global.nc.f32 %fxs, [%rd9];\n\
             st.shared.f32 [%r35], %fxs;\n\
         L_I32DN_LDSK:\n\
             bar.sync 0;\n\
             @!%p8 bra L_I32DN_KSTEP;\n\
             mov.u64 %rd_wp, %rd_dw; mov.u64 %rd_sp, %rd_ds;\n",
    );
    let row_preds = ["%p5", "%p6", "%p10", "%p11"];
    for nr in 0..4usize {
        let rp = row_preds[nr];
        let next_lbl = if nr < 3 {
            format!("L_I32DN_R{}", nr + 1)
        } else {
            "L_I32DN_KSTEP".to_string()
        };
        let _ = writeln!(
            out,
            "L_I32DN_R{nr}:\n\
             \x20   @!{rp} bra L_I32DN_KSTEP;\n\
             \x20   ld.global.nc.v2.u32 {{%w0, %w1}}, [%rd_wp];\n\
             \x20   ld.global.nc.u8 %ws_b, [%rd_sp];\n\
             \x20   cvt.u16.u32 %he, %ws_b;\n\
             \x20   // @E4M3X2_F16X2 %he %hw\n\
             \x20   mov.b32 {{%he, %he2}}, %hw; cvt.f32.f16 %fws, %he; mul.rn.f32 %fws, %fws, 0f3F000000;"
        );
        emit_e2m1x8_to_s8x8(&mut out, "%w0", "%d0", "%d1");
        emit_e2m1x8_to_s8x8(&mut out, "%w1", "%d2", "%d3");
        for r in 0..8 {
            let _ = writeln!(
                out,
                "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32DN_R{nr}_ADV;\n\
                 \x20   ld.shared.v4.u32 {{%x0, %x1, %x2, %x3}}, [%r32 + {xoff}];\n\
                 \x20   ld.shared.f32 %fxs, [%r33 + {soff}];\n\
                 \x20   mov.s32 %dot, 0;\n\
                 \x20   dp4a.s32.s32 %dot, %d0, %x0, %dot; dp4a.s32.s32 %dot, %d1, %x1, %dot;\n\
                 \x20   dp4a.s32.s32 %dot, %d2, %x2, %dot; dp4a.s32.s32 %dot, %d3, %x3, %dot;\n\
                 \x20   cvt.rn.f32.s32 %fd, %dot; mul.rn.f32 %fsc, %fws, %fxs; fma.rn.f32 %a{nr}_{r}, %fd, %fsc, %a{nr}_{r};",
                xoff = r * 512,
                soff = r * 128
            );
        }
        if nr < 3 {
            let _ = writeln!(
                out,
                "L_I32DN_R{nr}_ADV:\n\
                 \x20   add.u64 %rd_wp, %rd_wp, %rd_wrow; add.u64 %rd_sp, %rd_sp, %rd_srow;"
            );
        } else {
            let _ = writeln!(out, "L_I32DN_R{nr}_ADV:");
        }
        let _ = next_lbl;
    }
    out.push_str(
        "L_I32DN_KSTEP:\n\
             bar.sync 0;\n\
             add.u64 %rd_dw, %rd_dw, 256; add.u64 %rd_ds, %rd_ds, 32;\n\
             add.u32 %r19, %r19, 32;\n\
             setp.lt.u32 %p2, %r19, %r17; @%p2 bra L_I32DN_KL;\n\
         L_I32DN_RED:\n\
             @!%p5 bra L_I32DN_TNEXT;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    setp.lt.u32 %p3, {r}, %r4; @!%p3 bra L_I32DN_TNEXT;");
        for off in [16, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %a0_{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %a0_{r}, %a0_{r}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft1, %a1_{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %a1_{r}, %a1_{r}, %ft1;\n\
                 \x20   shfl.sync.bfly.b32 %ft2, %a2_{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %a2_{r}, %a2_{r}, %ft2;\n\
                 \x20   shfl.sync.bfly.b32 %ft3, %a3_{r}, {off}, 0x1f, 0xffffffff; add.rn.f32 %a3_{r}, %a3_{r}, %ft3;"
            );
        }
        let _ = writeln!(
            out,
            "    setp.eq.u32 %p4, %r7, 0; @!%p4 bra L_I32DN_NEXT_{r};\n\
             \x20   ld.shared.u32 %r21, [s_orow + {roff}];\n\
             \x20   ld.shared.f32 %fwt, [s_wt   + {roff}];\n\
             \x20   mul.wide.u32 %rd7, %r21, %r13; cvt.u64.u32 %rd8, %r14; add.u64 %rd7, %rd7, %rd8;\n\
             \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd_tmp, %rd7;\n\
             \x20   mul.rn.f32 %ft0, %a0_{r}, %fs2d; mul.rn.f32 %ft0, %ft0, %fwt; st.global.f32 [%rd7 +  0], %ft0;\n\
             \x20   mul.rn.f32 %ft1, %a1_{r}, %fs2d; mul.rn.f32 %ft1, %ft1, %fwt; @%p6  st.global.f32 [%rd7 +  4], %ft1;\n\
             \x20   mul.rn.f32 %ft2, %a2_{r}, %fs2d; mul.rn.f32 %ft2, %ft2, %fwt; @%p10 st.global.f32 [%rd7 +  8], %ft2;\n\
             \x20   mul.rn.f32 %ft3, %a3_{r}, %fs2d; mul.rn.f32 %ft3, %ft3, %fwt; @%p11 st.global.f32 [%rd7 + 12], %ft3;\n\
             L_I32DN_NEXT_{r}:",
            roff = r * 4
        );
    }
    out.push_str(
        "L_I32DN_TNEXT:\n\
             add.u32 %r26, %r26, 8;\n\
             bar.sync 0;\n\
             bra L_I32DN_T0;\n\
         L_I32DN_EXIT:\n\
             ret;\n\
         }\n\n",
    );
    out
}

/// Part 3: SM80-safe 3-pass deterministic MoE bucket + tile compaction (`bucket_cnt[768]` & `[1024..]`).
/// Unlocks full-VRAM and staged-DMA tiled MoE prefill on Ampere (`sm_80`/`sm_86`) where `mod_v115_fast`
/// (`sm_89+`) is absent. Pure integer `.u32` PTX, zero global atomics, 0-ULP identical ascending order.
fn build_part3_sm80_moe_bucket_ptx() -> String {
    let mut out = String::with_capacity(12_000);
    out.push_str(
        "// ============================================================================\n\
         // Part 3: SM80-safe 3-Pass Deterministic MoE Bucket + Tile Compaction\n\
         // ============================================================================\n\
         .visible .entry sm80_moe_bucket_p1_hist_f32(\n\
             .param .u64 p_eids,\n\
             .param .u64 p_part,\n\
             .param .u32 p_n_pairs\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_cnt[256];\n\
             .reg .pred %p<4>;\n\
             .reg .u32  %r<12>;\n\
             .reg .u64  %rd<8>;\n\
             ld.param.u64 %rd0, [p_eids];\n\
             ld.param.u64 %rd1, [p_part];\n\
             ld.param.u32 %r0,  [p_n_pairs];\n\
             mov.u32 %r1, %ctaid.x;\n\
             mov.u32 %r2, %tid.x;\n\
             mov.u64 %rd2, s_cnt; cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;\n\
             mov.u32 %r3, 0;\n\
             st.shared.u32 [%rd4], %r3;\n\
             bar.sync 0;\n\
             shl.b32 %r4, %r1, 9;\n\
             add.u32 %r5, %r4, %r2;\n\
             setp.lt.u32 %p0, %r5, %r0;\n\
             @!%p0 bra L_SM80_P1_J1;\n\
             cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.u32 %r6, [%rd5];\n\
             cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             atom.shared.add.u32 %r7, [%rd6], 1;\n\
         L_SM80_P1_J1:\n\
             add.u32 %r5, %r5, 256;\n\
             setp.lt.u32 %p1, %r5, %r0;\n\
             @!%p1 bra L_SM80_P1_OUT;\n\
             cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.u32 %r6, [%rd5];\n\
             cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             atom.shared.add.u32 %r7, [%rd6], 1;\n\
         L_SM80_P1_OUT:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r8, [%rd4];\n\
             shl.b32 %r9, %r1, 8; add.u32 %r9, %r9, %r2;\n\
             cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;\n\
             st.global.u32 [%rd7], %r8;\n\
             ret;\n\
         }\n\n\
         .visible .entry sm80_moe_bucket_p2_scan_tiles_f32(\n\
             .param .u64 p_part,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u32 p_P\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_act[264];\n\
             .shared .align 16 .u32 s_ws[16];\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<26>;\n\
             .reg .u64  %rd<12>;\n\
             ld.param.u64 %rd10, [p_part];\n\
             ld.param.u64 %rd0,  [p_bucket_cnt];\n\
             ld.param.u32 %r23,  [p_P];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r4, %r0, 5;\n\
             and.b32 %r5, %r0, 31;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;\n\
             add.u64 %rd2, %rd0, %rd1;\n\
             add.u64 %rd11, %rd10, %rd1;\n\
             mov.u32 %r1, 0;\n\
             mov.u32 %r24, 0;\n\
         L_SM80_P2_SCAN:\n\
             setp.ge.u32 %p0, %r24, %r23;\n\
             @%p0 bra L_SM80_P2_SCAN_DONE;\n\
             ld.global.u32 %r25, [%rd11];\n\
             st.global.u32 [%rd11], %r1;\n\
             add.u32 %r1, %r1, %r25;\n\
             add.u64 %rd11, %rd11, 1024;\n\
             add.u32 %r24, %r24, 1;\n\
             bra L_SM80_P2_SCAN;\n\
         L_SM80_P2_SCAN_DONE:\n\
             st.global.u32 [%rd2], %r1;\n\
             mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1;\n\
             mov.u32 %r2, 0xffffffff;\n\
             st.shared.u32 [%rd4], %r2;\n\
             setp.gt.u32 %p0, %r1, 0;\n\
             vote.sync.ballot.b32 %r2, %p0, 0xffffffff;\n\
             popc.b32 %r3, %r2;\n\
             mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1;\n\
             and.b32 %r6, %r2, %r6;\n\
             popc.b32 %r6, %r6;\n\
             setp.eq.u32 %p1, %r5, 0;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             @%p1 st.shared.u32 [%rd5], %r3;\n\
             bar.sync 0;\n\
             mov.u32 %r7, 0;\n\
             mov.u32 %r8, 0;\n\
         L_SM80_P2_WSUM:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_SM80_P2_SCAT;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             ld.shared.u32 %r9, [%rd5];\n\
             add.u32 %r7, %r7, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_SM80_P2_WSUM;\n\
         L_SM80_P2_SCAT:\n\
             add.u32 %r7, %r7, %r6;\n\
             @!%p0 bra L_SM80_P2_WR1;\n\
             cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             st.shared.u32 [%rd6], %r0;\n\
         L_SM80_P2_WR1:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r9, [%rd4];\n\
             st.global.u32 [%rd2 + 1024], %r9;\n\
             mov.u32 %r10, %r1;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p4, %r5, 31;\n\
             mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r10;\n\
             bar.sync 0;\n\
             mov.u32 %r12, 0;\n\
             mov.u32 %r8, 0;\n\
         L_SM80_P2_CWS:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_SM80_P2_CWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8];\n\
             add.u32 %r12, %r12, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_SM80_P2_CWS;\n\
         L_SM80_P2_CWD:\n\
             sub.u32 %r13, %r10, %r1;\n\
             add.u32 %r13, %r13, %r12;\n\
             st.global.u32 [%rd2 + 2048], %r13;\n\
             add.u32 %r14, %r1, 63; shr.u32 %r14, %r14, 6;\n\
             mov.u32 %r15, %r14;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             bar.sync 0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r15;\n\
             bar.sync 0;\n\
             mov.u32 %r16, 0;\n\
             mov.u32 %r8, 0;\n\
         L_SM80_P2_TWS:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_SM80_P2_TWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8];\n\
             add.u32 %r16, %r16, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_SM80_P2_TWS;\n\
         L_SM80_P2_TWD:\n\
             sub.u32 %r17, %r15, %r14;\n\
             add.u32 %r17, %r17, %r16;\n\
             setp.eq.u32 %p5, %r0, 255;\n\
             add.u32 %r18, %r17, %r14;\n\
             @%p5 st.global.u32 [%rd0 + 3072], %r18;\n\
             shl.b32 %r19, %r0, 16;\n\
             add.u64 %rd9, %rd0, 4096;\n\
             mov.u32 %r20, 0;\n\
         L_SM80_P2_EMIT:\n\
             setp.ge.u32 %p2, %r20, %r14;\n\
             @%p2 bra L_SM80_P2_EXIT;\n\
             add.u32 %r21, %r17, %r20;\n\
             or.b32  %r22, %r19, %r20;\n\
             cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;\n\
             st.global.u32 [%rd8], %r22;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_SM80_P2_EMIT;\n\
         L_SM80_P2_EXIT:\n\
             ret;\n\
         }\n\n\
         .visible .entry sm80_moe_bucket_p3_scatter_f32(\n\
             .param .u64 p_eids,\n\
             .param .u64 p_weights,\n\
             .param .u64 p_part,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u32 p_n_pairs,\n\
             .param .u32 p_max_m,\n\
             .param .u32 p_P\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_eid[512];\n\
             .shared .align 16 .f32 s_wt[512];\n\
             .reg .pred %p<8>;\n\
             .reg .u32  %r<26>;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %f<2>;\n\
             ld.param.u64 %rd0, [p_eids];\n\
             ld.param.u64 %rd1, [p_weights];\n\
             ld.param.u64 %rd2, [p_part];\n\
             ld.param.u64 %rd3, [p_bucket_cnt];\n\
             ld.param.u64 %rd4, [p_bucket_pairs];\n\
             ld.param.u64 %rd5, [p_bucket_wts];\n\
             ld.param.u32 %r0,  [p_n_pairs];\n\
             ld.param.u32 %r1,  [p_max_m];\n\
             ld.param.u32 %r2,  [p_P];\n\
             mov.u32 %r3, %ctaid.x;\n\
             mov.u32 %r4, %tid.x;\n\
             shl.b32 %r5, %r3, 9;\n\
             sub.u32 %r6, %r0, %r5; min.u32 %r6, %r6, 512;\n\
             mov.u64 %rd6, s_eid;\n\
             mov.u64 %rd7, s_wt;\n\
             add.u32 %r7, %r5, %r4;\n\
             setp.lt.u32 %p0, %r7, %r0;\n\
             @!%p0 bra L_SM80_P3_L1;\n\
             cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd0, %rd8; ld.global.u32 %r8, [%rd9];\n\
             add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];\n\
             cvt.u64.u32 %rd10, %r4; add.u64 %rd11, %rd6, %rd10; st.shared.u8 [%rd11], %r8;\n\
             shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;\n\
         L_SM80_P3_L1:\n\
             add.u32 %r7, %r7, 256;\n\
             setp.lt.u32 %p1, %r7, %r0;\n\
             @!%p1 bra L_SM80_P3_OFF;\n\
             cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd0, %rd8; ld.global.u32 %r8, [%rd9];\n\
             add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];\n\
             add.u32 %r9, %r4, 256;\n\
             cvt.u64.u32 %rd10, %r9; add.u64 %rd11, %rd6, %rd10; st.shared.u8 [%rd11], %r8;\n\
             shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;\n\
         L_SM80_P3_OFF:\n\
             shl.b32 %r10, %r3, 8; add.u32 %r10, %r10, %r4;\n\
             cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.u32 %r11, [%rd8];\n\
             add.u32 %r12, %r3, 1;\n\
             setp.lt.u32 %p2, %r12, %r2;\n\
             @%p2 bra L_SM80_P3_NXT_P;\n\
             cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;\n\
             ld.global.u32 %r13, [%rd9];\n\
             bra L_SM80_P3_SYNC;\n\
         L_SM80_P3_NXT_P:\n\
             ld.global.u32 %r13, [%rd8 + 1024];\n\
         L_SM80_P3_SYNC:\n\
             bar.sync 0;\n\
             sub.u32 %r14, %r13, %r11;\n\
             setp.eq.u32 %p3, %r14, 0;\n\
             @%p3 bra L_SM80_P3_EXIT;\n\
             mul.wide.u32 %rd12, %r4, %r1; cvt.u64.u32 %rd8, %r11; add.u64 %rd12, %rd12, %rd8; shl.b64 %rd12, %rd12, 2;\n\
             add.u64 %rd13, %rd4, %rd12;\n\
             add.u64 %rd14, %rd5, %rd12;\n\
             mov.u32 %r15, 0;\n\
         L_SM80_P3_LOOP:\n\
             setp.ge.u32 %p4, %r15, %r6;\n\
             @%p4 bra L_SM80_P3_EXIT;\n\
             cvt.u64.u32 %rd8, %r15; add.u64 %rd9, %rd6, %rd8;\n\
             ld.shared.u32 %r16, [%rd9];\n\
             and.b32 %r17, %r16, 255;\n\
             shr.u32 %r18, %r16, 8;  and.b32 %r18, %r18, 255;\n\
             shr.u32 %r19, %r16, 16; and.b32 %r19, %r19, 255;\n\
             shr.u32 %r20, %r16, 24;\n\
             setp.eq.u32 %p0, %r17, %r4;\n\
             setp.eq.u32 %p1, %r18, %r4;\n\
             setp.eq.u32 %p2, %r19, %r4;\n\
             setp.eq.u32 %p3, %r20, %r4;\n\
             or.pred %p5, %p0, %p1; or.pred %p6, %p2, %p3; or.pred %p5, %p5, %p6;\n\
             @!%p5 bra L_SM80_P3_NEXT;\n\
             shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd7, %rd10;\n\
             @!%p0 bra L_SM80_P3_H1;\n\
             add.u32 %r21, %r5, %r15;\n\
             ld.shared.f32 %f0, [%rd10 + 0];\n\
             st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;\n\
             add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;\n\
         L_SM80_P3_H1:\n\
             @!%p1 bra L_SM80_P3_H2;\n\
             add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 1;\n\
             ld.shared.f32 %f0, [%rd10 + 4];\n\
             st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;\n\
             add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;\n\
         L_SM80_P3_H2:\n\
             @!%p2 bra L_SM80_P3_H3;\n\
             add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 2;\n\
             ld.shared.f32 %f0, [%rd10 + 8];\n\
             st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;\n\
             add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;\n\
         L_SM80_P3_H3:\n\
             @!%p3 bra L_SM80_P3_CHKREM;\n\
             add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 3;\n\
             ld.shared.f32 %f0, [%rd10 + 12];\n\
             st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;\n\
             add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;\n\
         L_SM80_P3_CHKREM:\n\
             setp.eq.u32 %p7, %r14, 0;\n\
             @%p7 bra L_SM80_P3_EXIT;\n\
         L_SM80_P3_NEXT:\n\
             add.u32 %r15, %r15, 4;\n\
             bra L_SM80_P3_LOOP;\n\
         L_SM80_P3_EXIT:\n\
             ret;\n\
         }\n\n",
    );
    out
}

/// Part 4 (`sm_89+` only): `sm89_f32_to_fp8_g64_moe_tiled` — 0-ULP bit-identical to
/// `sm89_f32_to_fp8_g64_vec`, quantizing ONLY the active rows in `p_bucket_cnt[1024..]`
/// so staged-DMA MoE batches on Blackwell (`sm_120`) skip 4x redundant full-tensor quant!
fn build_part4_sm89_fp8_moe_tiled_quant_ptx() -> String {
    let mut out = String::with_capacity(4096);
    out.push_str(
        "// ============================================================================\n\
         // Part 4: sm89_f32_to_fp8_g64_moe_tiled (0-ULP == sm89_f32_to_fp8_g64_vec)\n\
         // ============================================================================\n\
         .visible .entry sm89_f32_to_fp8_g64_moe_tiled(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u32 %r<20>, %ru0;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd7, [p_cnt];\n\
             mov.u32 %r10, %ctaid.y;\n\
             ld.global.nc.u32 %r11, [%rd7 + 3072];\n\
             setp.ge.u32 %p0, %r10, %r11; @%p0 bra L_F2F8MT_EXIT;\n\
             add.u32 %r11, %r10, 1024; cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r11, [%rd8];\n\
             shr.u32 %r12, %r11, 16; and.b32 %r13, %r11, 65535; shl.b32 %r13, %r13, 6;\n\
             cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r14, [%rd8];\n\
             setp.ge.u32 %p0, %r13, %r14; @%p0 bra L_F2F8MT_EXIT;\n\
             sub.u32 %r15, %r14, %r13; min.u32 %r15, %r15, 64;\n\
             mov.u32 %r1, %tid.x;\n\
             ld.param.u64 %rd8, [p_pairs]; ld.param.u32 %r16, [p_max_m];\n\
             mul.wide.u32 %rd9, %r12, %r16; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;\n\
             setp.lt.u32 %p0, %r1, %r15; @!%p0 bra L_F2F8MT_SYNC;\n\
             add.u32 %r17, %r13, %r1; cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             ld.global.nc.u32 %r18, [%rd9];\n\
             shl.b32 %r19, %r1, 2; mov.u32 %r17, s_orow; add.u32 %r17, %r17, %r19;\n\
             st.shared.u32 [%r17], %r18;\n\
         L_F2F8MT_SYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_I]; shr.u32 %r0, %r0, 6;\n\
             shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r8, %ctaid.x;\n\
             mov.u32 %r9, 0;\n\
         L_F2F8MT_LP:\n\
             add.u32 %r17, %r9, %r2;\n\
             setp.lt.u32 %p0, %r17, %r15;\n\
             mov.u32 %r18, 0;\n\
             shl.b32 %r19, %r17, 2; mov.u32 %r4, s_orow; add.u32 %r4, %r4, %r19;\n\
             @%p0 ld.shared.u32 %r18, [%r4];\n\
             mad.lo.u32 %r4, %r18, %r0, %r8;\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 div.rn.f32 %f8, %f4, 0f43E00000;\n\
             @%p1 div.rn.f32 %f9, 0f43E00000, %f4;\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %ru0, {%he0, %he1};\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             @%p2 st.global.f32 [%rd6], %f8;\n\
             add.u32 %r9, %r9, 8;\n\
             setp.lt.u32 %p3, %r9, %r15; @%p3 bra L_F2F8MT_LP;\n\
         L_F2F8MT_EXIT:\n\
             ret;\n\
         }\n\n",
    );
    out
}

/// Part 5 (`sm_89+` Ada & Blackwell): Full-rate `.f16.e4m3.e4m3.f16` W4A8 FP8-TC MoE Prefill!
///   - `sm89_f32_to_fp8_g64_f16acc_vec`                         - F32 -> FP8-E4M3 in [-32, 32] (no div)
///   - `sm89_f32_to_fp8_g64_f16acc_moe_tiled`                   - tiled active-only quant (0-ULP == vec)
///   - `sm89_nvfp4_fp8tc_f16acc_moe_gu_bn64_k64_2s_tiled_f32`   - 2x TC rate GU+SwiGLU (slab == ptrtbl 0-ULP)
///   - `sm89_nvfp4_fp8tc_f16acc_moe_down_bn128_k64_2s_tiled_f32`- 2x TC rate Down (slab == ptrtbl 0-ULP)
/// Max K=64 dot magnitude = 64 * (6*4) * 32 = 49,152 < 65,504 (mathematically impossible to overflow FP16),
/// accumulated in F32 across K=64 blocks. Replaces half-rate `.f32` FP8 MMA and 32-cycle `div.rn.f32`.
fn emit_f16acc_e2m1x4_to_e4m3x4(out: &mut String, w16_reg: &str, qh_reg: &str, dst_b32: &str) {
    let _ = writeln!(
        out,
        "    // @SM120_E2M1X4_F16X2 {w16_reg} %hw0 %hw1\n\
         \x20   mul.rn.f16x2 %hw0, %hw0, {qh_reg};\n\
         \x20   mul.rn.f16x2 %hw1, %hw1, {qh_reg};\n\
         \x20   cvt.rn.satfinite.e4m3x2.f16x2 %he0, %hw0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f16x2 %he1, %hw1;\n\
         \x20   mov.b32 {dst_b32}, {{%he0, %he1}};"
    );
}

fn emit_f16acc_unpack_4scales_k64(out: &mut String, cur_s: &str, s_boff: usize, fs_out: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.b32 %sc0, [{cur_s} + {s_boff}];\n\
         \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hw0, %he0;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hw1, %he1;\n\
         \x20   abs.f16x2 %q0, %hw0; abs.f16x2 %q1, %hw1; max.f16x2 %q0, %q0, %q1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %q0; cvt.f32.f16 %fx0, %he0; cvt.f32.f16 %fx1, %he1;\n\
         \x20   max.f32 %fmx, %fx0, %fx1;\n\
         \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p13 rcp.approx.ftz.f32 %finv, %fmx;\n\
         \x20   mul.rn.f32 %finv, %finv, 0f40800000;\n\
         \x20   mul.rn.f32 {fs_out}, %fmx, 0f3E800000;\n\
         \x20   cvt.rn.f16.f32 %hq0, %finv; mov.b32 %q0, {{%hq0, %hq0}};\n\
         \x20   mul.rn.f16x2 %hw0, %hw0, %q0; mul.rn.f16x2 %hw1, %hw1, %q0;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw0; mov.b32 %q0, {{%he0, %he0}}; mov.b32 %q1, {{%he1, %he1}};\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw1; mov.b32 %q2, {{%he0, %he0}}; mov.b32 %q3, {{%he1, %he1}};"
    );
}

fn emit_f16acc_unpack_w_row_k64(
    out: &mut String,
    cur_w: &str,
    w_boff: usize,
    ma0: &str,
    ma2: &str,
    ma4: &str,
    ma6: &str,
) {
    let w_boff16 = w_boff + 16;
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_f16acc_e2m1x4_to_e4m3x4(out, "%r38", "%q0", ma0);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_f16acc_e2m1x4_to_e4m3x4(out, "%r38", "%q1", ma2);
    let _ = writeln!(
        out,
        "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff16}];\n\
         \x20   prmt.b32 %r38, %u0, %u1, %r45;"
    );
    emit_f16acc_e2m1x4_to_e4m3x4(out, "%r38", "%q2", ma4);
    let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
    emit_f16acc_e2m1x4_to_e4m3x4(out, "%r38", "%q3", ma6);
}

fn emit_f16acc_moe_gu_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   @!%p10 bra L_F8HGU_CPW_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 11;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         L_F8HGU_CPW_{tag}:\n\
         \x20   @!%p11 bra L_F8HGU_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9,  %rd12; add.u32 %r42, %r_sxs_st,  %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         L_F8HGU_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_f16acc_moe_dn_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12;\n\
         \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40;\n\
         \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
         \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
         \x20   @!%p10 bra L_F8HDN_CPS_{tag};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9;\n\
         \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
         \x20   @!%p11 bra L_F8HDN_CPS_{tag};\n\
         \x20   shl.b32 %r41, {stg_reg}, 8;\n\
         \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
         \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
         L_F8HDN_CPS_{tag}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part5_sm89_fp8tc_f16acc_moe_ptx() -> String {
    let mut out = String::with_capacity(40_000);
    // 5a. sm89_f32_to_fp8_g64_f16acc_vec: [-32, 32] E4M3 with rcp.approx (zero div.rn.f32)
    out.push_str(
        "// ============================================================================\n\
         // Part 5a: sm89_f32_to_fp8_g64_f16acc_vec ([-32, 32] FP8-E4M3, zero div)\n\
         // ============================================================================\n\
         .visible .entry sm89_f32_to_fp8_g64_f16acc_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g64\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u32 %r<10>, %ru0;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g64];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 3; add.u32 %r4, %r4, %r2;\n\
             setp.lt.u32 %p0, %r4, %r0;\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, 0f3D000000;\n\
             @%p1 rcp.approx.ftz.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, 0f42000000;\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %ru0, {%he0, %he1};\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             @!%p2 bra L_F2F8HV_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f8;\n\
         L_F2F8HV_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // Part 5b: sm89_f32_to_fp8_g64_f16acc_moe_tiled (0-ULP == f16acc_vec)\n\
         // ============================================================================\n\
         .visible .entry sm89_f32_to_fp8_g64_f16acc_moe_tiled(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<4>;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .u32 %r<20>, %ru0;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<10>;\n\
             ld.param.u64 %rd7, [p_cnt];\n\
             mov.u32 %r10, %ctaid.y;\n\
             ld.global.nc.u32 %r11, [%rd7 + 3072];\n\
             setp.ge.u32 %p0, %r10, %r11; @%p0 bra L_F2F8HMT_EXIT;\n\
             add.u32 %r11, %r10, 1024; cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r11, [%rd8];\n\
             shr.u32 %r12, %r11, 16; and.b32 %r13, %r11, 65535; shl.b32 %r13, %r13, 6;\n\
             cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r14, [%rd8];\n\
             setp.ge.u32 %p0, %r13, %r14; @%p0 bra L_F2F8HMT_EXIT;\n\
             sub.u32 %r15, %r14, %r13; min.u32 %r15, %r15, 64;\n\
             mov.u32 %r1, %tid.x;\n\
             ld.param.u64 %rd8, [p_pairs]; ld.param.u32 %r16, [p_max_m];\n\
             mul.wide.u32 %rd9, %r12, %r16; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;\n\
             setp.lt.u32 %p0, %r1, %r15; @!%p0 bra L_F2F8HMT_SYNC;\n\
             add.u32 %r17, %r13, %r1; cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             ld.global.nc.u32 %r18, [%rd9];\n\
             shl.b32 %r19, %r1, 2; mov.u32 %r17, s_orow; add.u32 %r17, %r17, %r19;\n\
             st.shared.u32 [%r17], %r18;\n\
         L_F2F8HMT_SYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_I]; shr.u32 %r0, %r0, 6;\n\
             shr.u32 %r2, %r1, 4; and.b32 %r3, %r1, 15;\n\
             mov.u32 %r8, %ctaid.x;\n\
             mov.u32 %r9, 0;\n\
         L_F2F8HMT_LP:\n\
             add.u32 %r17, %r9, %r2;\n\
             setp.lt.u32 %p0, %r17, %r15;\n\
             mov.u32 %r18, 0;\n\
             shl.b32 %r19, %r17, 2; mov.u32 %r4, s_orow; add.u32 %r4, %r4, %r19;\n\
             @%p0 ld.shared.u32 %r18, [%r4];\n\
             mad.lo.u32 %r4, %r18, %r0, %r8;\n\
             shl.b32 %r5, %r4, 6; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p0 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];\n\
             abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;\n\
             abs.f32 %f6, %f2; abs.f32 %f7, %f3; max.f32 %f6, %f6, %f7;\n\
             max.f32 %f4, %f4, %f6;\n\
             shfl.sync.bfly.b32 %f5, %f4, 8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;\n\
             setp.gt.f32 %p1, %f4, 0.0;\n\
             mov.f32 %f8, 0.0; mov.f32 %f9, 0.0;\n\
             @%p1 mul.rn.f32 %f8, %f4, 0f3D000000;\n\
             @%p1 rcp.approx.ftz.f32 %f9, %f4;\n\
             mul.rn.f32 %f9, %f9, 0f42000000;\n\
             mul.rn.f32 %f0, %f0, %f9; mul.rn.f32 %f1, %f1, %f9;\n\
             mul.rn.f32 %f2, %f2, %f9; mul.rn.f32 %f3, %f3, %f9;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;\n\
             mov.b32 %ru0, {%he0, %he1};\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             @%p0 st.global.u32 [%rd5], %ru0;\n\
             setp.eq.u32 %p2, %r3, 0; and.pred %p2, %p2, %p0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             @%p2 st.global.f32 [%rd6], %f8;\n\
             add.u32 %r9, %r9, 8;\n\
             setp.lt.u32 %p3, %r9, %r15; @%p3 bra L_F2F8HMT_LP;\n\
         L_F2F8HMT_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // 5c. sm89_nvfp4_fp8tc_f16acc_moe_gu_bn64_k64_2s_tiled_f32
    out.push_str(
        "// ============================================================================\n\
         // Part 5c: sm89_nvfp4_fp8tc_f16acc_moe_gu_bn64_k64_2s_tiled_f32 (2x FP8-TC)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_f16acc_moe_gu_bn64_k64_2s_tiled_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_xs[512];\n\
             .shared .align 16 .b8  s_wg[4096];\n\
             .shared .align 16 .b8  s_wu[4096];\n\
             .shared .align 16 .b8  s_wgs[512];\n\
             .shared .align 16 .b8  s_wus[512];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %cg<16>, %cu<16>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fmx, %finv, %fsx0, %fsx1, %ft;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %hd<2>, %hz0, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             mov.b32 %hz0, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_F8HGU_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16;\n\
             and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_F8HGU_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_F8HGU_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0];\n\
             shr.u32 %r22, %r21, 3;\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_F8HGU_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_F8HGU_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_F8HGU_BOK;\n\
         L_F8HGU_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_F8HGU_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_xq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_gw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_uw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gs]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd10, %rd2, %rdt2; add.u64 %rd10, %rd10, %rdt0;\n\
             ld.param.u32 %r20, [p_off_us]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd11, %rd2, %rdt2; add.u64 %rd11, %rd11, %rdt0;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_xs;  add.u32 %r_sxs_st,  %r22, %r20;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r27, %r26, %r3; shl.b32 %r27, %r27, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r27;\n\
             shl.b32 %r27, %r4, 1; add.u32 %r27, %r26, %r27; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r27;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_f16acc_moe_gu_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8HGU_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8HGU_COMP;\n",
    );
    emit_f16acc_moe_gu_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8HGU_COMP:\n\
             @!%p_bm0 bra L_F8HGU_ADV;\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_wgs", 8 * 4, "%fs_h");
    emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_wg", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8HGU_UP;");
        }
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%hz0, %hz0}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%hd0, %hd1}};\n\
             \x20   mov.b32 {{%he0, %he1}}, %hd0; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
             \x20   mov.b32 {{%he0, %he1}}, %hd1; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cg{}, %fd0, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cg{}, %fd1, %fx5, %cg{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cg{}, %fd2, %fx4, %cg{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cg{}, %fd3, %fx5, %cg{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str("L_F8HGU_UP:\n");
    emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_wus", 8 * 4, "%fs_h");
    emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_wu", 8 * 32, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..4usize {
        let x_boff = bm * 512;
        let xs_boff = bm * 32;
        let a = bm * 4;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8HGU_ADV;");
        }
        let _ = writeln!(
            out,
            "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%hz0, %hz0}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%hd0, %hd1}};\n\
             \x20   mov.b32 {{%he0, %he1}}, %hd0; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
             \x20   mov.b32 {{%he0, %he1}}, %hd1; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
             \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %cu{}, %fd0, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %cu{}, %fd1, %fx5, %cu{};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %cu{}, %fd2, %fx4, %cu{};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %cu{}, %fd3, %fx5, %cu{};",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str(
        "L_F8HGU_ADV:\n\
             @!%p12 bra L_F8HGU_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8HGU_KL;\n\
         L_F8HGU_EPI:\n\
             @!%p_bm0 bra L_F8HGU_EXIT;\n\
             ld.param.u64 %rd14, [p_act];\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             shl.b32 %r36, %r35, 5;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8HGU_EXIT;");
        }
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8HGU_E{bm}_R1;\n\
             \x20   mov.u32 %r41, s_orow; shl.b32 %r42, %r40, 2; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
             \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             L_F8HGU_E{bm}_R1:\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8HGU_E{bm}_DN;\n\
             \x20   mov.u32 %r41, s_orow; shl.b32 %r42, %r40, 2; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
             \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_F8HGU_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_F8HGU_EXIT:\n    ret;\n}\n\n");

    // 5d. sm89_nvfp4_fp8tc_f16acc_moe_down_bn128_k64_2s_tiled_f32
    out.push_str(
        "// ============================================================================\n\
         // Part 5d: sm89_nvfp4_fp8tc_f16acc_moe_down_bn128_k64_2s_tiled_f32 (2x FP8-TC)\n\
         // ============================================================================\n\
         .visible .entry sm89_nvfp4_fp8tc_f16acc_moe_down_bn128_k64_2s_tiled_f32(\n\
             .param .u64 p_aq,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_xs[512];\n\
             .shared .align 16 .b8  s_w[8192];\n\
             .shared .align 16 .b8  s_s[1024];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_wt[64];\n\
             .reg .pred %p<16>, %p_bm<4>;\n\
             .reg .u32 %r<48>, %rt<3>, %r_szx, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u64 %rd<16>, %rdt<4>;\n\
             .reg .f32 %fa<32>, %fd<4>, %fx<6>, %fsc2, %fwt, %fs_g, %fs_h, %fmx, %finv, %fsx0, %fsx1;\n\
             .reg .b16 %he0, %he1, %hq0;\n\
             .reg .b32 %ma<8>, %mb<2>, %hd<2>, %hz0, %sc0, %hw<2>, %q<4>, %u<4>;\n\
             mov.b32 %hz0, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_F8HDN_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16;\n\
             and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_F8HDN_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_F8HDN_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_wt;   add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %fwt;\n\
         L_F8HDN_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_F8HDN_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_F8HDN_BOK;\n\
         L_F8HDN_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_F8HDN_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0 + 8];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26,  8; setp.lt.u32 %p_bm1, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             add.u32 %r27, %r26, 24; setp.lt.u32 %p_bm3, %r27, %r10;\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_aq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_dw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19; mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128; setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_ds]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 5; add.u32 %r27, %r26, %r3; shl.b32 %r27, %r27, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r27;\n\
             shl.b32 %r27, %r4, 1; add.u32 %r27, %r26, %r27; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r27;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_f16acc_moe_dn_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_F8HDN_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_F8HDN_COMP;\n",
    );
    emit_f16acc_moe_dn_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_F8HDN_COMP:\n\
             @!%p_bm0 bra L_F8HDN_ADV;\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_f16acc_unpack_4scales_k64(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_f16acc_unpack_w_row_k64(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..4usize {
            let x_boff = bm * 512;
            let xs_boff = bm * 32;
            let a = (bn * 4 + bm) * 4;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8HDN_BN{bn}_DN;");
            }
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%hz0, %hz0}};\n\
                 \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%hd0, %hd1}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%hd0, %hd1}};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hd0; cvt.f32.f16 %fd0, %he0; cvt.f32.f16 %fd1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hd1; cvt.f32.f16 %fd2, %he0; cvt.f32.f16 %fd3, %he1;\n\
                 \x20   ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
                 \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %fa{}, %fd0, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %fa{}, %fd1, %fx5, %fa{};\n\
                 \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %fa{}, %fd2, %fx4, %fa{};\n\
                 \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %fa{}, %fd3, %fx5, %fa{};",
                a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
            );
        }
        let _ = writeln!(out, "L_F8HDN_BN{bn}_DN:");
    }
    out.push_str(
        "L_F8HDN_ADV:\n\
             @!%p12 bra L_F8HDN_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_F8HDN_KL;\n\
         L_F8HDN_EPI:\n\
             @!%p_bm0 bra L_F8HDN_EXIT;\n\
             ld.param.u64 %rd14, [p_tmp];\n\
             shl.b32 %r36, %r35, 5;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_add = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_add}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..4usize {
            let a = (bn * 4 + bm) * 4;
            let m_off = bm * 8;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_F8HDN_END_{bn};");
            }
            let _ = writeln!(
                out,
                "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_F8HDN_E{bn}_{bm}_R1;\n\
                 \x20   shl.b32 %r42, %r40, 2;\n\
                 \x20   mov.u32 %r41, s_orow; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
                 \x20   mov.u32 %r41, s_wt;   add.u32 %r41, %r41, %r42; ld.shared.f32 %fwt, [%r41];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fwt; mul.rn.f32 %fa{a2}, %fa{a2}, %fwt;\n\
                 \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 L_F8HDN_E{bn}_{bm}_R1:\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_F8HDN_E{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r42, %r40, 2;\n\
                 \x20   mov.u32 %r41, s_orow; add.u32 %r41, %r41, %r42; ld.shared.u32 %rt0, [%r41];\n\
                 \x20   mov.u32 %r41, s_wt;   add.u32 %r41, %r41, %r42; ld.shared.f32 %fwt, [%r41];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fwt; mul.rn.f32 %fa{a3}, %fa{a3}, %fwt;\n\
                 \x20   mul.wide.u32 %rd12, %rt0, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_F8HDN_E{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
        let _ = writeln!(out, "L_F8HDN_END_{bn}:");
    }
    out.push_str("L_F8HDN_EXIT:\n    ret;\n}\n\n");
    out
}

/// Build `ptx_sm120_fast18.rs` PTX for any SM80+ target (`sm_80`, `sm_86`, `sm_89`, `sm_120a`, `sm_121a`).
pub fn build_fast18_ptx(cc_major: u32, cc_minor: u32, target_arch: &str) -> String {
    let mut raw = build_part1_sm86_s8tc_v2_ptx();
    raw.push_str(&build_part2_i32_dp4a_moe_ptx());
    raw.push_str(&build_part3_sm80_moe_bucket_ptx());
    let force_sm80 = std::env::var("COCOON_FORCE_SM80_FP8").ok().as_deref() == Some("1");
    let has_hw_e4m3 = (cc_major > 8 || (cc_major == 8 && cc_minor >= 9)) && !force_sm80;
    let has_hw_e2m1 = cc_major >= 12 && !force_sm80;
    if has_hw_e4m3 {
        raw.push_str(&build_part4_sm89_fp8_moe_tiled_quant_ptx());
        raw.push_str(&build_part5_sm89_fp8tc_f16acc_moe_ptx());
    }
    let ptx_ver = if cc_major >= 12 {
        "8.7"
    } else if cc_major == 8 && cc_minor == 9 {
        "8.4"
    } else {
        "8.0"
    };
    let mut pre = String::with_capacity(raw.len() + 32_768);
    let _ = writeln!(pre, ".version {ptx_ver}\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            if has_hw_e4m3 {
                let t: Vec<&str> = rest.split_whitespace().collect();
                debug_assert_eq!(t.len(), 2);
                let _ = writeln!(pre, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
                continue;
            }
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            if has_hw_e2m1 {
                let _ = writeln!(
                    pre,
                    "    {{\n\
                     \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                     \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {};\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {}, %_b0;\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {}, %_b1;\n\
                     \x20   }}",
                    t[0], t[1], t[2]
                );
            } else {
                let _ = writeln!(
                    pre,
                    "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                    t[0], t[1], t[2]
                );
            }
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    if has_hw_e2m1 {
        pre
    } else {
        crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
    }
}
