//! Arena B V27 Domination Suite (`ptx_sm120_fast27.rs`, `cycle3-r99`).
//!
//! Strictly additive PTX module (`ptx_sm120_fast1..26` stay frozen, never loaded on Hopper):
//!
//! Part 1 — Native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) 3-Stage `ldmatrix` MXF4 Prefill
//! (0-ULP bit-identical to `ptx_sm120_fast24`, `40.5 KiB` SMEM < 48 KiB, single `bar.sync 0` per K-tile,
//! `cp.async(kt+2)` issued before all 16 MMAs, `ldmatrix.m8n8.x4` / `x2` zero bank conflicts):
//!   1a. `sm120_mxf4_swiglu_gu_64x64_k128_3s_ldm_qout_f32`
//!   1b. `sm120_mxf4_prefill_128n64m_k128_3s_ldm_u32_f32`
//!
//! Part 2 — Portable SM80+ (`sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`) 3-Stage Coalesced `zstc`
//! HMMA Decode Suite (0-ULP bit-identical to `ptx_sm120_fast17` Part 5 `zstc_coal` and `fast15`,
//! keeping 2 `cp.async` tiles in flight at all times via `wait_group 1` + single `bar.sync 0`):
//!   2a. `sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32`    (6,912 B SMEM, high occupancy on Ampere sm_86)
//!   2b. `sm86_nvfp4_zstc_dec_bm8_bn16_sk4_3s_f32`   (13,824 B SMEM)
//!   2c. `sm86_nvfp4_zstc_swiglu_bm8_bn8_sk4_3s_f32` (13,824 B SMEM, fused Gate+Up+SwiGLU)
//!   2d. `sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32`(13,824 B SMEM, fused 2/3-mat M=1..8)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast27.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

// ============================================================================
// Part 1: Blackwell sm_120a / sm_121a 3-Stage ldmatrix MXF4 Prefill (PTX 8.7)
// ============================================================================

fn emit_quant_e2m1_nibble(out: &mut String, f_in: &str, q_out: &str) {
    let _ = writeln!(
        out,
        "    abs.f32 %fa, {f_in};\n\
         \x20   setp.ge.f32 %pq, %fa, 0.25; selp.u32 {q_out}, 1, 0, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 0.75; selp.u32 {q_out}, 2, {q_out}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.25; selp.u32 {q_out}, 3, {q_out}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.75; selp.u32 {q_out}, 4, {q_out}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 2.50; selp.u32 {q_out}, 5, {q_out}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 3.50; selp.u32 {q_out}, 6, {q_out}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 5.00; selp.u32 {q_out}, 7, {q_out}, %pq;\n\
         \x20   mov.b32 %rsb, {f_in}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \x20   or.b32 {q_out}, {q_out}, %rsb;"
    );
}

fn emit_swiglu64_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r35, {kt_reg}, 6; cvt.u64.u32 %rd14, %r35;\n\
         \x20   shl.b32 %r36, {kt_reg}, 3; cvt.u64.u32 %rd15, %r36;\n\
         \x20   shl.b32 %r33, {stg_reg}, 12;\n\
         \x20   add.u32 %r34, %r_sx_st, %r33;\n\
         \x20   add.u64 %rd16, %rd7, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szx;\n\
         \x20   add.u32 %r34, %r_swg_st, %r33;\n\
         \x20   add.u64 %rd16, %rd8, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   add.u32 %r34, %r_swu_st, %r33;\n\
         \x20   add.u64 %rd16, %rd9, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   shl.b32 %r33, {stg_reg}, 9;\n\
         \x20   add.u32 %r34, %r_sxs_st, %r33;\n\
         \x20   add.u64 %rd16, %rd10, %rd15;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szxs;\n\
         \x20   add.u32 %r34, %r_swgs_st, %r33;\n\
         \x20   add.u64 %rd16, %rd11, %rd15;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   add.u32 %r34, %r_swus_st, %r33;\n\
         \x20   add.u64 %rd16, %rd12, %rd15;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_prefill_swiglu_row_qout(out: &mut String, v_lo: &str, v_hi: &str, row_reg: &str, p_valid: &str, lbl: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f32 {v_lo}, {v_lo}, %fboost; mul.rn.f32 {v_hi}, {v_hi}, %fboost;\n\
         \x20   abs.f32 %fmax, {v_lo}; abs.f32 %ft, {v_hi}; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 16, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fsq, %hs0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv, %fsq;\n\
         \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 {v_lo}, {v_lo}, %finv; mul.rn.f32 {v_hi}, {v_hi}, %finv;"
    );
    emit_quant_e2m1_nibble(out, v_lo, "%q0");
    emit_quant_e2m1_nibble(out, v_hi, "%q2");
    let _ = writeln!(
        out,
        "    shfl.sync.down.b32 %qt0, %q0,  4, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0,  4; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2,  4, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2,  4; or.b32 %q2, %q2, %qt2;\n\
         \x20   shfl.sync.down.b32 %qt0, %q0,  8, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0,  8; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2,  8, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2,  8; or.b32 %q2, %q2, %qt2;\n\
         \x20   shfl.sync.down.b32 %qt0, %q0, 16, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0, 16; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2, 16, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2, 16; or.b32 %q2, %q2, %qt2;\n\
         \x20   and.pred %p_wrow, %p_r30, {p_valid};\n\
         \x20   @!%p_wrow bra L_QO64_3S_{lbl};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_ihalf;\n\
         \x20   cvt.u64.u32 %rd15, %r_nghalf; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxq, %rd14;\n\
         \x20   st.global.v2.u32 [%rd14], {{%q0, %q2}};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_is;\n\
         \x20   cvt.u64.u32 %rd15, %r_ngs; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxs, %rd14;\n\
         \x20   cvt.u32.u16 %qt0, %he0;\n\
         \x20   st.global.u8 [%rd14], %qt0;\n\
         L_QO64_3S_{lbl}:"
    );
}

fn emit_inc_mod3(out: &mut String, reg: &str, tmp: &str, pred: &str) {
    let _ = writeln!(
        out,
        "    add.u32 {tmp}, {reg}, 1; setp.eq.u32 {pred}, {tmp}, 3; selp.u32 {reg}, 0, {tmp}, {pred};"
    );
}

/// 1a. `sm120_mxf4_swiglu_gu_64x64_k128_3s_ldm_qout_f32`:
/// 64M x 64I x 128K 3-stage ring-buffered `cp.async.cg` + `ldmatrix.m8n8.x4/x2` fused SwiGLU+QOut.
fn emit_prefill_swiglu64_3s_ldm_qout_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1a. sm120_mxf4_swiglu_gu_64x64_k128_3s_ldm_qout_f32 (3-stage + ldmatrix)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x64_k128_3s_ldm_qout_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_oxq, .param .u64 p_oxs, .param .f32 p_boost,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8  s_x[12288];\n\
             .shared .align 64 .b8  s_wg[12288];\n\
             .shared .align 64 .b8  s_wu[12288];\n\
             .shared .align 16 .u32 s_xs[384];\n\
             .shared .align 16 .u32 s_wgs[384];\n\
             .shared .align 16 .u32 s_wus[384];\n\
             .reg .pred %p<10>, %p_t0, %p_tws, %p_r30, %p_wrow, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hf0;\n\
             .reg .u32  %r<46>, %r_szw, %r_szx, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_lwg0, %r_lwg1, %r_lwu0, %r_lwu1, %r_lx0, %r_lx1;\n\
             .reg .u32  %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_a0, %r_a1, %r_b0, %r_cur_xs, %r_cur_wgs, %r_cur_wus;\n\
             .reg .u32  %r_ihalf, %r_is, %r_nghalf, %r_ngs, %q0, %q2, %qt0, %qt2, %rsb;\n\
             .reg .u64  %rd<18>, %rd_oxq, %rd_oxs;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %fboost, %fzero, %fmax, %ft, %fa, %fsc, %fsq, %finv;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             setp.lt.u32 %p_tws, %r0, 64;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd17, %r39;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd17; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd16, %r18, %r13; add.u64 %rd16, %rd16, %rd17;\n\
             add.u64 %rd8, %rd2, %rd16; add.u64 %rd9, %rd4, %rd16;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd16, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd16; add.u64 %rd12, %rd5, %rd16;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u32 %r23, s_wg; add.u32 %r_swg_st, %r23, %r22;\n\
             mov.u32 %r24, s_wu; add.u32 %r_swu_st, %r24, %r22;\n\
             mov.u32 %r25, s_x;  add.u32 %r_sx_st,  %r25, %r22;\n\
             shl.b32 %r26, %r0, 3;\n\
             mov.u32 %r27, s_xs;  add.u32 %r_sxs_st,  %r27, %r26;\n\
             mov.u32 %r28, s_wgs; add.u32 %r_swgs_st, %r28, %r26;\n\
             mov.u32 %r29, s_wus; add.u32 %r_swus_st, %r29, %r26;\n\
             // Precompute ldmatrix.m8n8.x4 addresses for s_wg and s_wu (ksub=0 and ksub=1)\n\
             shr.u32 %r30, %r2, 3; and.b32 %r31, %r2, 7;\n\
             and.b32 %r33, %r30, 1; shl.b32 %r33, %r33, 3; or.b32 %r33, %r33, %r31;\n\
             add.u32 %r33, %r7, %r33;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3;\n\
             shr.u32 %r35, %r30, 1; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lwg0, %r23, %r33; add.u32 %r_lwg1, %r23, %r34;\n\
             add.u32 %r_lwu0, %r24, %r33; add.u32 %r_lwu1, %r24, %r34;\n\
             // Precompute ldmatrix.m8n8.x2 addresses for s_x (bm=0..3 stride +512 preserves swizzle)\n\
             and.b32 %r35, %r30, 1; add.u32 %r33, %r8, %r31;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lx0, %r25, %r33; add.u32 %r_lx1, %r25, %r34;\n\
             // Scale read bases\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r31, %r30, 3; add.u32 %r_sxs_rd, %r27, %r31;\n\
             add.u32 %r30, %r7, %r3; add.u32 %r26, %r30, 8; selp.u32 %r31, %r30, %r26, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r31; add.u32 %r_swus_rd, %r29, %r31;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWQ3S_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_swiglu64_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWQ3S_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_swiglu64_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MSWQ3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_MSWQ3S_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWQ3S_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MSWQ3S_COMP;\n",
    );
    emit_swiglu64_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_MSWQ3S_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 12;\n\
         \x20   shl.b32 %r44, %r_sc,  9;\n\
         \x20   add.u32 %r_cur_xs,  %r_sxs_rd,  %r44;\n\
         \x20   add.u32 %r_cur_wgs, %r_swgs_rd, %r44;\n\
         \x20   add.u32 %r_cur_wus, %r_swus_rd, %r44;\n",
    );
    for ksub in 0..2usize {
        let (lwg, lwu, lx) = if ksub == 0 {
            ("%r_lwg0", "%r_lwu0", "%r_lx0")
        } else {
            ("%r_lwg1", "%r_lwu1", "%r_lx1")
        };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lwg}, %r43; add.u32 %r_a1, {lwu}, %r43; add.u32 %r_b0, {lx}, %r43;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a1];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];"
        );
        for bm in 0..4usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_cur_xs + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3,
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    emit_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_MSWQ3S_LOOP;\n\
         L_MSWQ3S_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7;\n\
         \x20   setp.lt.u32 %p4, %r28, %r11;\n\
         \x20   setp.eq.u32 %p5, %r3, 0;\n\
         \x20   and.pred %p_r30, %p4, %p5;\n\
         \x20   shr.u32 %r_ihalf, %r11, 1; shr.u32 %r_is, %r11, 4;\n\
         \x20   shr.u32 %r_nghalf, %r28, 1; shr.u32 %r_ngs, %r28, 4;\n\
         \x20   mov.f32 %fzero, 0.0;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let ci = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{ci}, %cg{ci}, %fs2g; mul.rn.f32 %cu{ci}, %cu{ci}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{ci}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{ci}, %cg{ci}, %ft; mul.rn.f32 %cg{ci}, %cg{ci}, %cu{ci};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;"
        );
        emit_prefill_swiglu_row_qout(out, &format!("%cg{}", c), &format!("%cg{}", c + 2), "%r30", "%p6", &format!("R0_{bm}"));
        let _ = writeln!(
            out,
            "    add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;"
        );
        emit_prefill_swiglu_row_qout(out, &format!("%cg{}", c + 1), &format!("%cg{}", c + 3), "%r30", "%p7", &format!("R1_{bm}"));
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_dense64_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;  add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd14], 16, %r_szw0;\n\
         \x20   add.u64 %rd14, %rd10, %rd12;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd14], 16, %r_szw1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12;\n\
         \x20   add.u64 %rd14, %rd7, %rd12;  add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36], [%rd14], 16, %r_szx;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd14, %rd8, %rd13;  add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;\n\
         \x20   add.u64 %rd14, %rd9, %rd13;  add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 1b. `sm120_mxf4_prefill_128n64m_k128_3s_ldm_u32_f32`:
/// 128N x 64M x 128K 3-stage ring-buffered `cp.async.cg` + `ldmatrix.m8n8.x4/x2` dense prefill GEMM.
fn emit_prefill_dense128n64m_3s_ldm_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1b. sm120_mxf4_prefill_128n64m_k128_3s_ldm_u32_f32 (3-stage + ldmatrix)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_128n64m_k128_3s_ldm_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8  s_w[24576];\n\
             .shared .align 64 .b8  s_x[12288];\n\
             .shared .align 16 .u32 s_ws[768];\n\
             .shared .align 16 .u32 s_xs[384];\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws, %p_txs;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<46>, %r_szw0, %r_szw1, %r_szx, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_lw0, %r_lw1, %r_lx0, %r_lx1, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<32>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd10, %r18, %r13; add.u64 %rd10, %rd10, %rd15; add.u64 %rd10, %rd2, %rd10;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p_tws, %r0, 128; setp.lt.u32 %p_txs, %r0, 64;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd8, %r20, %r14; add.u64 %rd8, %rd3, %rd8;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u32 %r23, s_w;  add.u32 %r_sw_st, %r23, %r22;\n\
             mov.u32 %r24, s_x;  add.u32 %r_sx_st, %r24, %r22;\n\
             shl.b32 %r25, %r0, 3;\n\
             mov.u32 %r26, s_ws; add.u32 %r_sws_st, %r26, %r25;\n\
             mov.u32 %r27, s_xs; add.u32 %r_sxs_st, %r27, %r25;\n\
             // Precompute ldmatrix.m8n8.x4 bases for s_w (+1024 = +16 rows preserves swizzle)\n\
             shr.u32 %r28, %r2, 3; and.b32 %r29, %r2, 7;\n\
             and.b32 %r30, %r28, 1; shl.b32 %r30, %r30, 3; or.b32 %r30, %r30, %r29;\n\
             add.u32 %r30, %r7, %r30;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3;\n\
             shr.u32 %r33, %r28, 1; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lw0, %r23, %r30; add.u32 %r_lw1, %r23, %r31;\n\
             // Precompute ldmatrix.m8n8.x2 bases for s_x (bm=0..3 stride +512 preserves swizzle)\n\
             and.b32 %r33, %r28, 1; add.u32 %r30, %r8, %r29;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lx0, %r24, %r30; add.u32 %r_lx1, %r24, %r31;\n\
             // Scale read bases\n\
             add.u32 %r28, %r8, %r3; shl.b32 %r29, %r28, 3; add.u32 %r_sxs_rd, %r27, %r29;\n\
             add.u32 %r28, %r7, %r3; add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_sws_rd, %r26, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MP3S_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_dense64_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MP3S_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_dense64_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MP3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_MP3S_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MP3S_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MP3S_COMP;\n",
    );
    emit_dense64_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_MP3S_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 13;\n\
         \x20   shl.b32 %r44, %r_sc, 12;\n\
         \x20   shl.b32 %r35, %r_sc, 10; add.u32 %r_sws_cur, %r_sws_rd, %r35;\n\
         \x20   shl.b32 %r35, %r_sc,  9; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 {
            ("%r_lw0", "%r_lx0")
        } else {
            ("%r_lw1", "%r_lx1")
        };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r43; add.u32 %r_b0, {lx}, %r44;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0 +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a0 + 1024];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_sws_cur + {}];",
            128 + kb_s
        );
        for bm in 0..4usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let c1 = (4 + bm) * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_sxs_cur + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
                c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3
            );
        }
    }
    emit_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_MP3S_LOOP;\n\
         L_MP3S_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MP3SE_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c0}; @%p5 st.global.f32 [%rd12 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c1}; @%p5 st.global.f32 [%rd12 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c,
                c1 = c + 1,
                c2 = c + 2,
                c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n");
}

fn emit_dense128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;  add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd14], 16, %r_szw0;\n\
         \x20   add.u64 %rd14, %rd10, %rd12;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd14], 16, %r_szw1;\n\
         \x20   add.u64 %rd14, %rd7, %rd12;  add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global [%r36 +    0], [%rd14], 16, %r_szx0;\n\
         \x20   add.u64 %rd14, %rd11, %rd12;\n\
         \x20   cp.async.cg.shared.global [%r36 + 4096], [%rd14], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd14, %rd8, %rd13;  add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   add.u64 %rd14, %rd9, %rd13;  add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 1c. `sm120_mxf4_prefill_128x128_k128_3s_ldm_u32_f32`:
/// 128N x 128M x 128K 3-stage dynamic-SMEM (55,296 B) `cp.async.cg` + `ldmatrix.m8n8.x4/x2` dense prefill GEMM.
/// Halves weight DRAM traffic vs 64M while cutting barriers 2->1 and scalar SMEM loads 72->20 per K-tile.
fn emit_prefill_dense128x128_3s_ldm_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1c. sm120_mxf4_prefill_128x128_k128_3s_ldm_u32_f32 (3-stage + ldmatrix, 54 KiB dyn SMEM)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_128x128_k128_3s_ldm_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<46>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_lw0, %r_lw1, %r_lx0, %r_lx1, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<64>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd10, %r18, %r13; add.u64 %rd10, %rd10, %rd15; add.u64 %rd10, %rd2, %rd10;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd11, %r19, %r13; add.u64 %rd11, %rd11, %rd15; add.u64 %rd11, %rd0, %rd11;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd8, %r20, %r14; add.u64 %rd8, %rd3, %rd8;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             // Dynamic SMEM partition: s_w=0 (24576), s_x=24576 (24576), s_ws=49152 (3072), s_xs=52224 (3072)\n\
             mov.u32 %r23, s_dyn; add.u32 %r_sw_st, %r23, %r22;\n\
             add.u32 %r24, %r23, 24576; add.u32 %r_sx_st, %r24, %r22;\n\
             shl.b32 %r25, %r0, 3;\n\
             add.u32 %r26, %r23, 49152; add.u32 %r_sws_st, %r26, %r25;\n\
             add.u32 %r27, %r23, 52224; add.u32 %r_sxs_st, %r27, %r25;\n\
             // Precompute ldmatrix.m8n8.x4 bases for s_w (+1024 = +16 rows preserves swizzle)\n\
             shr.u32 %r28, %r2, 3; and.b32 %r29, %r2, 7;\n\
             and.b32 %r30, %r28, 1; shl.b32 %r30, %r30, 3; or.b32 %r30, %r30, %r29;\n\
             add.u32 %r30, %r7, %r30;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3;\n\
             shr.u32 %r33, %r28, 1; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lw0, %r23, %r30; add.u32 %r_lw1, %r23, %r31;\n\
             // Precompute ldmatrix.m8n8.x2 bases for s_x (bm=0..7 stride +512 preserves swizzle)\n\
             and.b32 %r33, %r28, 1; add.u32 %r30, %r8, %r29;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lx0, %r24, %r30; add.u32 %r_lx1, %r24, %r31;\n\
             // Scale read bases\n\
             add.u32 %r28, %r8, %r3; shl.b32 %r29, %r28, 3; add.u32 %r_sxs_rd, %r27, %r29;\n\
             add.u32 %r28, %r7, %r3; add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_sws_rd, %r26, %r31;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MP128_3S_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_dense128_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MP128_3S_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_dense128_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MP128_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_MP128_3S_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MP128_3S_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MP128_3S_COMP;\n",
    );
    emit_dense128_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_MP128_3S_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 13;\n\
         \x20   shl.b32 %r35, %r_sc, 10; add.u32 %r_sws_cur, %r_sws_rd, %r35; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 {
            ("%r_lw0", "%r_lx0")
        } else {
            ("%r_lw1", "%r_lx1")
        };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r43; add.u32 %r_b0, {lx}, %r43;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0 +    0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a0 + 1024];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_sws_cur + {}];",
            128 + kb_s
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let c1 = (8 + bm) * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_sxs_cur + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3,
                c1, c1 + 1, c1 + 2, c1 + 3, c1, c1 + 1, c1 + 2, c1 + 3
            );
        }
    }
    emit_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_MP128_3S_LOOP;\n\
         L_MP128_3S_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..8usize {
            let c = (an * 8 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MP128_3SE_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c0}; @%p5 st.global.f32 [%rd12 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd12 +  0], %c{c1}; @%p5 st.global.f32 [%rd12 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c,
                c1 = c + 1,
                c2 = c + 2,
                c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n");
}

fn emit_swiglu128_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r35, {kt_reg}, 6; cvt.u64.u32 %rd14, %r35;\n\
         \x20   shl.b32 %r36, {kt_reg}, 3; cvt.u64.u32 %rd15, %r36;\n\
         \x20   shl.b32 %r33, {stg_reg}, 13;\n\
         \x20   add.u32 %r34, %r_sx_st, %r33;\n\
         \x20   add.u64 %rd16, %rd7,  %rd14; cp.async.cg.shared.global [%r34 +    0], [%rd16], 16, %r_szx0;\n\
         \x20   add.u64 %rd16, %rd13, %rd14; cp.async.cg.shared.global [%r34 + 4096], [%rd16], 16, %r_szx1;\n\
         \x20   shl.b32 %r33, {stg_reg}, 12;\n\
         \x20   add.u32 %r34, %r_swg_st, %r33; add.u64 %rd16, %rd8, %rd14; cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   add.u32 %r34, %r_swu_st, %r33; add.u64 %rd16, %rd9, %rd14; cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   shl.b32 %r33, {stg_reg}, 10;\n\
         \x20   add.u32 %r34, %r_sxs_st, %r33; add.u64 %rd16, %rd10, %rd15; @%p_txs cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szxs;\n\
         \x20   shl.b32 %r33, {stg_reg}, 9;\n\
         \x20   add.u32 %r34, %r_swgs_st, %r33; add.u64 %rd16, %rd11, %rd15; @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   add.u32 %r34, %r_swus_st, %r33; add.u64 %rd16, %rd12, %rd15; @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 1d. `sm120_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32`:
/// 128M x 64I x 128K 3-stage dynamic-SMEM (55,296 B) `cp.async.cg` + `ldmatrix.m8n8.x4/x2` fused SwiGLU+QOut.
fn emit_prefill_swiglu128_3s_ldm_qout_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1d. sm120_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32 (3-stage + ldmatrix, 54 KiB dyn SMEM)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_oxq, .param .u64 p_oxs, .param .f32 p_boost,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<10>, %p_t0, %p_tws, %p_txs, %p_r30, %p_wrow, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hf0;\n\
             .reg .u32  %r<46>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_lwg0, %r_lwg1, %r_lwu0, %r_lwu1, %r_lx0, %r_lx1;\n\
             .reg .u32  %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_a0, %r_a1, %r_b0, %r_cur_xs, %r_cur_wgs, %r_cur_wus;\n\
             .reg .u32  %r_ihalf, %r_is, %r_nghalf, %r_ngs, %q0, %q2, %qt0, %qt2, %rsb;\n\
             .reg .u64  %rd<18>, %rd_oxq, %rd_oxs;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %fboost, %fzero, %fmax, %ft, %fa, %fsc, %fsq, %finv;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             setp.lt.u32 %p_tws, %r0, 64; setp.lt.u32 %p_txs, %r0, 128;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd17, %r39;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd17; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd13, %r19, %r13; add.u64 %rd13, %rd13, %rd17; add.u64 %rd13, %rd0, %rd13;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd16, %r18, %r13; add.u64 %rd16, %rd16, %rd17;\n\
             add.u64 %rd8, %rd2, %rd16; add.u64 %rd9, %rd4, %rd16;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd16, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd16; add.u64 %rd12, %rd5, %rd16;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             // Dynamic SMEM: s_x=0 (24576), s_wg=24576 (12288), s_wu=36864 (12288), s_xs=49152 (3072), s_wgs=52224 (1536), s_wus=53760 (1536)\n\
             mov.u32 %r25, s_dyn; add.u32 %r_sx_st,  %r25, %r22;\n\
             add.u32 %r23, %r25, 24576; add.u32 %r_swg_st, %r23, %r22;\n\
             add.u32 %r24, %r25, 36864; add.u32 %r_swu_st, %r24, %r22;\n\
             shl.b32 %r26, %r0, 3;\n\
             add.u32 %r27, %r25, 49152; add.u32 %r_sxs_st,  %r27, %r26;\n\
             add.u32 %r28, %r25, 52224; add.u32 %r_swgs_st, %r28, %r26;\n\
             add.u32 %r29, %r25, 53760; add.u32 %r_swus_st, %r29, %r26;\n\
             shr.u32 %r30, %r2, 3; and.b32 %r31, %r2, 7;\n\
             and.b32 %r33, %r30, 1; shl.b32 %r33, %r33, 3; or.b32 %r33, %r33, %r31;\n\
             add.u32 %r33, %r7, %r33;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3;\n\
             shr.u32 %r35, %r30, 1; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lwg0, %r23, %r33; add.u32 %r_lwg1, %r23, %r34;\n\
             add.u32 %r_lwu0, %r24, %r33; add.u32 %r_lwu1, %r24, %r34;\n\
             and.b32 %r35, %r30, 1; add.u32 %r33, %r8, %r31;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lx0, %r25, %r33; add.u32 %r_lx1, %r25, %r34;\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r31, %r30, 3; add.u32 %r_sxs_rd, %r27, %r31;\n\
             add.u32 %r30, %r7, %r3; add.u32 %r26, %r30, 8; selp.u32 %r31, %r30, %r26, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r31; add.u32 %r_swus_rd, %r29, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWQ128_3S_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_swiglu128_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWQ128_3S_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_swiglu128_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MSWQ128_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_MSWQ128_3S_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWQ128_3S_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MSWQ128_3S_COMP;\n",
    );
    emit_swiglu128_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_MSWQ128_3S_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 12;\n\
         \x20   shl.b32 %r44, %r_sc, 13;\n\
         \x20   shl.b32 %r35, %r_sc, 10; add.u32 %r_cur_xs, %r_sxs_rd, %r35;\n\
         \x20   shl.b32 %r35, %r_sc,  9; add.u32 %r_cur_wgs, %r_swgs_rd, %r35; add.u32 %r_cur_wus, %r_swus_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lwg, lwu, lx) = if ksub == 0 {
            ("%r_lwg0", "%r_lwu0", "%r_lx0")
        } else {
            ("%r_lwg1", "%r_lwu1", "%r_lx1")
        };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lwg}, %r43; add.u32 %r_a1, {lwu}, %r43; add.u32 %r_b0, {lx}, %r44;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a1];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_cur_xs + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a4, %a5, %a6, %a7}}, {{%b0, %b1}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa1, {{0, 0}}, %sfb, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3,
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    emit_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_MSWQ128_3S_LOOP;\n\
         L_MSWQ128_3S_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7;\n\
         \x20   setp.lt.u32 %p4, %r28, %r11;\n\
         \x20   setp.eq.u32 %p5, %r3, 0;\n\
         \x20   and.pred %p_r30, %p4, %p5;\n\
         \x20   shr.u32 %r_ihalf, %r11, 1; shr.u32 %r_is, %r11, 4;\n\
         \x20   shr.u32 %r_nghalf, %r28, 1; shr.u32 %r_ngs, %r28, 4;\n\
         \x20   mov.f32 %fzero, 0.0;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let ci = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{ci}, %cg{ci}, %fs2g; mul.rn.f32 %cu{ci}, %cu{ci}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{ci}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{ci}, %cg{ci}, %ft; mul.rn.f32 %cg{ci}, %cg{ci}, %cu{ci};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;"
        );
        emit_prefill_swiglu_row_qout(out, &format!("%cg{}", c), &format!("%cg{}", c + 2), "%r30", "%p6", &format!("M128_R0_{bm}"));
        let _ = writeln!(
            out,
            "    add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;"
        );
        emit_prefill_swiglu_row_qout(out, &format!("%cg{}", c + 1), &format!("%cg{}", c + 3), "%r30", "%p7", &format!("M128_R1_{bm}"));
    }
    out.push_str("    ret;\n}\n\n");
}

pub fn build_native_blackwell_ptx(arch: &str) -> String {
    let mut out = String::with_capacity(64 * 1024);
    let _ = writeln!(out, ".version 8.7\n.target {arch}\n.address_size 64\n\n.extern .shared .align 64 .b8 s_dyn[];\n");
    emit_prefill_swiglu64_3s_ldm_qout_kernel(&mut out);
    emit_prefill_dense128n64m_3s_ldm_kernel(&mut out);
    emit_prefill_dense128x128_3s_ldm_kernel(&mut out);
    emit_prefill_swiglu128_3s_ldm_qout_kernel(&mut out);
    out
}

// ============================================================================
// Part 2: 3-Stage Coalesced zstc HMMA Decode Suite (SM80/86/89/120/121)
//         0-ULP bit-identical to ptx_sm120_fast17 Part 5 & fast15
// ============================================================================

fn emit_zstc3s_bn8_substeps_w(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { sca0 } else { sca1 };
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;"
        );
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_zstc3s_bn8_substeps_xb(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { sca0 } else { sca1 };
        let xb0 = sub * 2;
        let xb1 = xb0 + 1;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        }
    }
}

fn emit_zstc3s_bn16_substeps_w(out: &mut String, acc: &str, wa_base: usize, wb_base: usize) {
    for sub in 0..8usize {
        let wa = format!("%rw{}", wa_base + (sub >> 1));
        let wb = format!("%rw{}", wb_base + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;"
        );
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_zstc3s_preload_xb16(out: &mut String, lbl_done: &str) {
    out.push_str(
        "    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
         \x20   mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
         \x20   mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
         \x20   mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n",
    );
    let _ = writeln!(out, "    @!%pr0 bra {lbl_done};");
    for sub in 0..8usize {
        let off = sub * 16;
        let b0 = sub * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    let _ = writeln!(out, "{lbl_done}:");
}

fn emit_zstc3s_sk4_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v2.f32 {{{d0}, {d1}}}, [{ptr} +   0];\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 256];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 512];\n\
         \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [{ptr} + 768];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;"
    );
}

fn emit_zstc3s_sk4_reduce_v4(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
    );
}

fn emit_zstc3s_bn8_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str, lbl_cmt: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r32, {kt_reg}, 8; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   shl.b32 %r33, {stg_reg}, 11; add.u32 %r33, %r_sw_st, %r33;\n\
         \x20   cp.async.cg.shared.global [%r33], [%rd20], 16, %r_szw;\n\
         \x20   @!%p_ls bra {lbl_cmt};\n\
         \x20   shl.b32 %r32, {kt_reg}, 5; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd6, %rd20;\n\
         \x20   shl.b32 %r33, {stg_reg}, 8; add.u32 %r33, %r_ss_st, %r33;\n\
         \x20   cp.async.ca.shared.global [%r33], [%rd20], 4, %r_szs;\n\
         {lbl_cmt}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_zstc3s_bn16_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r32, {kt_reg}, 8; cvt.u64.u32 %rd20, %r32;\n\
         \x20   shl.b32 %r33, {stg_reg}, 12; add.u32 %r33, %r_sw_st, %r33;\n\
         \x20   add.u64 %rd21, %rd5,  %rd20; cp.async.cg.shared.global [%r33 +    0], [%rd21], 16, %r_szw0;\n\
         \x20   add.u64 %rd21, %rd17, %rd20; cp.async.cg.shared.global [%r33 + 2048], [%rd21], 16, %r_szw1;\n\
         \x20   shl.b32 %r32, {kt_reg}, 5; cvt.u64.u32 %rd20, %r32; add.u64 %rd20, %rd6, %rd20;\n\
         \x20   shl.b32 %r33, {stg_reg}, 9; add.u32 %r33, %r_ss_st, %r33;\n\
         \x20   cp.async.ca.shared.global [%r33], [%rd20], 4, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_zstc3s_swiglu_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str, lbl_cmt: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r32, {kt_reg}, 8; cvt.u64.u32 %rd20, %r32;\n\
         \x20   shl.b32 %r33, {stg_reg}, 11;\n\
         \x20   add.u32 %r38, %r_swg_st, %r33; add.u64 %rd19, %rd5,  %rd20; cp.async.cg.shared.global [%r38], [%rd19], 16, %r_szw;\n\
         \x20   add.u32 %r38, %r_swu_st, %r33; add.u64 %rd19, %rd25, %rd20; cp.async.cg.shared.global [%r38], [%rd19], 16, %r_szw;\n\
         \x20   @!%p_ls bra {lbl_cmt};\n\
         \x20   shl.b32 %r32, {kt_reg}, 5; cvt.u64.u32 %rd20, %r32;\n\
         \x20   shl.b32 %r33, {stg_reg}, 8;\n\
         \x20   add.u32 %r38, %r_ssg_st, %r33; add.u64 %rd19, %rd6,  %rd20; cp.async.ca.shared.global [%r38], [%rd19], 4, %r_szs;\n\
         \x20   add.u32 %r38, %r_ssu_st, %r33; add.u64 %rd19, %rd26, %rd20; cp.async.ca.shared.global [%r38], [%rd19], 4, %r_szs;\n\
         {lbl_cmt}:\n\
         \x20   cp.async.commit_group;"
    );
}

fn build_part2_zstc3s_raw_ptx() -> String {
    let mut out = String::with_capacity(56_000);

    // 2a. sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32 (K % 512 == 0, SMEM 6,912 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 2a: sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32 (3-stage cp.async, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_zstc_dec_bm8_bn8_sk4_3s_f32(\n\
             .param .u64 p_x,\n\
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
             .shared .align 16 .b8 s_w[6144];\n\
             .shared .align 16 .b8 s_s[768];\n\
             .reg .pred %p<14>, %pr0, %p_ls;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<48>, %rw<4>, %rt<3>, %r_szw, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd, %r_sc, %r_sn;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D8_3S_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd5, %r16, %r13;\n\
             shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             setp.lt.u32 %p_ls, %r0, 64;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D8_3S_RED;\n\
             mov.u32 %r_sc, 0;\n",
    );
    emit_zstc3s_bn8_cp_async(&mut out, "%r25", "%r_sc", "L_D8_3S_P0C");
    out.push_str(
        "    setp.le.u32 %p1, %r15, 1; @%p1 bra L_D8_3S_INIT;\n\
         \x20   mov.u32 %r30, 1; mov.u32 %r31, 1;\n",
    );
    emit_zstc3s_bn8_cp_async(&mut out, "%r30", "%r31", "L_D8_3S_P1C");
    out.push_str(
        "L_D8_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_D8_3S_KL:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D8_3S_RED;\n\
         \x20   add.u32 %r30, %r25, 1; setp.lt.u32 %p1, %r30, %r15;\n\
         \x20   @%p1 cp.async.wait_group 1; @!%p1 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r30, %r25, 2; setp.ge.u32 %p1, %r30, %r15; @%p1 bra L_D8_3S_COMP;\n",
    );
    emit_zstc3s_bn8_cp_async(&mut out, "%r30", "%r_sn", "L_D8_3S_LC");
    out.push_str(
        "L_D8_3S_COMP:\n\
         \x20   shl.b32 %r35, %r_sc, 11; add.u32 %r35, %r_sw_rd, %r35;\n\
         \x20   ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35];\n\
         \x20   shl.b32 %r35, %r_sc, 8; add.u32 %r35, %r_ss_rd, %r35;\n\
         \x20   ld.shared.b16 %hsa, [%r35];\n\
         \x20   shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
         \x20   cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc3s_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, "%sca0", "%sca1");
    emit_inc_mod3(&mut out, "%r_sc", "%r31", "%p1");
    emit_inc_mod3(&mut out, "%r_sn", "%r31", "%p1");
    out.push_str(
        "    add.u32 %r25, %r25, 1;\n\
         \x20   bra L_D8_3S_KL;\n\
         L_D8_3S_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r26, s_w;\n\
         \x20   shl.b32 %r27, %r1, 8; shl.b32 %r28, %r2, 3; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
         \x20   st.shared.v2.f32 [%r27], {%fa0, %fa1};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D8_3S_EXIT;\n\
         \x20   add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc3s_sk4_reduce_v2(&mut out, "%r27", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20   setp.ne.u64 %p5, %rd4, 0;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D8_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_D8_3S_S0;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         L_D8_3S_S0:\n\
         \x20   @%p9 st.global.f32 [%rd11], %fa0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D8_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_D8_3S_S1;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         L_D8_3S_S1:\n\
         \x20   @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_D8_3S_EXIT:\n\
         \x20   ret;\n}\n\n",
    );

    // 2b. sm86_nvfp4_zstc_dec_bm8_bn16_sk4_3s_f32 (K % 512 == 0, SMEM 13,824 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 2b: sm86_nvfp4_zstc_dec_bm8_bn16_sk4_3s_f32 (3-stage cp.async, BN=16)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_zstc_dec_bm8_bn16_sk4_3s_f32(\n\
             .param .u64 p_x,\n\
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
             .shared .align 16 .b8 s_w[12288];\n\
             .shared .align 16 .b8 s_s[1536];\n\
             .reg .pred %p<14>, %pr0;\n\
             .reg .b16  %hsa0, %hsb0;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw0, %r_szw1, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd, %r_sc, %r_sn;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D16_3S_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shr.u32 %r13, %r12, 1; shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd5, %r16, %r13; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             add.u32 %r16, %r5, %r14; add.u32 %r16, %r16, 8; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd17, %r16, %r13; add.u64 %rd17, %rd17, %rd8; add.u64 %rd17, %rd1, %rd17;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D16_3S_RED;\n\
             mov.u32 %r_sc, 0;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r25", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p1, %r15, 1; @%p1 bra L_D16_3S_INIT;\n\
         \x20   mov.u32 %r30, 1; mov.u32 %r31, 1;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r30", "%r31");
    out.push_str(
        "L_D16_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_D16_3S_KL:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D16_3S_RED;\n\
         \x20   add.u32 %r30, %r25, 1; setp.lt.u32 %p1, %r30, %r15;\n\
         \x20   @%p1 cp.async.wait_group 1; @!%p1 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r30, %r25, 2; setp.ge.u32 %p1, %r30, %r15; @%p1 bra L_D16_3S_COMP;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r30", "%r_sn");
    out.push_str(
        "L_D16_3S_COMP:\n\
         \x20   shl.b32 %r35, %r_sc, 12; add.u32 %r35, %r_sw_rd, %r35;\n\
         \x20   ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35 +    0];\n\
         \x20   ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r35 + 2048];\n\
         \x20   shl.b32 %r35, %r_sc, 9; add.u32 %r35, %r_ss_rd, %r35;\n\
         \x20   ld.shared.b16 %hsa0, [%r35 +   0];\n\
         \x20   ld.shared.b16 %hsb0, [%r35 + 256];\n\
         \x20   shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
         \x20   cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   // @E4M3X2_F16X2 %hsa0 %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   // @E4M3X2_F16X2 %hsb0 %scb\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc3s_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    emit_inc_mod3(&mut out, "%r_sc", "%r31", "%p1");
    emit_inc_mod3(&mut out, "%r_sn", "%r31", "%p1");
    out.push_str(
        "    add.u32 %r25, %r25, 1;\n\
         \x20   bra L_D16_3S_KL;\n\
         L_D16_3S_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r26, s_w;\n\
         \x20   shl.b32 %r27, %r1, 9; shl.b32 %r28, %r2, 4; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
         \x20   st.shared.v4.f32 [%r27], {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D16_3S_EXIT;\n\
         \x20   add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc3s_sk4_reduce_v4(&mut out, "%r27", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20   mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
         \x20   setp.ne.u64 %p5, %rd4, 0;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D16_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_D16_3S_S0;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_D16_3S_S0:\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D16_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_D16_3S_S1;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_D16_3S_S1:\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D16_3S_EXIT:\n\
         \x20   ret;\n}\n\n",
    );

    // 2c. sm86_nvfp4_zstc_swiglu_bm8_bn8_sk4_3s_f32 (K % 512 == 0, p_wsc == 0, SMEM 13,824 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 2c: sm86_nvfp4_zstc_swiglu_bm8_bn8_sk4_3s_f32 (3-stage cp.async, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_zstc_swiglu_bm8_bn8_sk4_3s_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u64 p_wsc,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_wg[6144];\n\
             .shared .align 16 .b8 s_wu[6144];\n\
             .shared .align 16 .b8 s_sg[768];\n\
             .shared .align 16 .b8 s_su[768];\n\
             .reg .pred %p<14>, %pr0, %p_ls;\n\
             .reg .b16  %hsg, %hsu;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw, %r_szs, %r_swg_st, %r_swu_st, %r_ssg_st, %r_ssu_st, %r_swg_rd, %r_swu_rd, %r_ssg_rd, %r_ssu_rd, %r_sc, %r_sn;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<4>, %ft<2>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SW_3S_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_SW_3S_EXIT;\n\
             ld.param.u64 %rd1,  [p_wg]; ld.param.u64 %rd2,  [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3,  [p_out];\n\
             add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd14, %r16, %r13;\n\
             shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5,  %rd1,  %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_wg; add.u32 %r_swg_st, %r18, %r17;\n\
             mov.u32 %r18, s_wu; add.u32 %r_swu_st, %r18, %r17;\n\
             setp.lt.u32 %p_ls, %r0, 64;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd15, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6,  %rd2,  %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_sg; add.u32 %r_ssg_st, %r18, %r17;\n\
             mov.u32 %r18, s_su; add.u32 %r_ssu_st, %r18, %r17;\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_wg; add.u32 %r_swg_rd, %r18, %r17;\n\
             mov.u32 %r18, s_wu; add.u32 %r_swu_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_sg; add.u32 %r_ssg_rd, %r18, %r17;\n\
             mov.u32 %r18, s_su; add.u32 %r_ssu_rd, %r18, %r17;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SW_3S_RED;\n\
             mov.u32 %r_sc, 0;\n",
    );
    emit_zstc3s_swiglu_cp_async(&mut out, "%r25", "%r_sc", "L_SW_3S_P0C");
    out.push_str(
        "    setp.le.u32 %p1, %r15, 1; @%p1 bra L_SW_3S_INIT;\n\
         \x20   mov.u32 %r30, 1; mov.u32 %r31, 1;\n",
    );
    emit_zstc3s_swiglu_cp_async(&mut out, "%r30", "%r31", "L_SW_3S_P1C");
    out.push_str(
        "L_SW_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_SW_3S_KL:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SW_3S_RED;\n\
         \x20   add.u32 %r30, %r25, 1; setp.lt.u32 %p1, %r30, %r15;\n\
         \x20   @%p1 cp.async.wait_group 1; @!%p1 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r30, %r25, 2; setp.ge.u32 %p1, %r30, %r15; @%p1 bra L_SW_3S_COMP;\n",
    );
    emit_zstc3s_swiglu_cp_async(&mut out, "%r30", "%r_sn", "L_SW_3S_LC");
    out.push_str(
        "L_SW_3S_COMP:\n\
         \x20   shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
         \x20   cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_zstc3s_preload_xb16(&mut out, "L_SW_3S_XOK");
    out.push_str(
        "    shl.b32 %r35, %r_sc, 11; add.u32 %r38, %r_swg_rd, %r35;\n\
         \x20   ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r38];\n\
         \x20   shl.b32 %r39, %r_sc, 8; add.u32 %r38, %r_ssg_rd, %r39;\n\
         \x20   ld.shared.b16 %hsg, [%r38];\n\
         \x20   // @E4M3X2_F16X2 %hsg %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc3s_bn8_substeps_xb(&mut out, "{%fg0, %fg1, %fg2, %fg3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    add.u32 %r38, %r_swu_rd, %r35;\n\
         \x20   ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r38];\n\
         \x20   add.u32 %r38, %r_ssu_rd, %r39;\n\
         \x20   ld.shared.b16 %hsu, [%r38];\n\
         \x20   // @E4M3X2_F16X2 %hsu %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc3s_bn8_substeps_xb(&mut out, "{%fu0, %fu1, %fu2, %fu3}", 4, "%sca0", "%sca1");
    emit_inc_mod3(&mut out, "%r_sc", "%r31", "%p1");
    emit_inc_mod3(&mut out, "%r_sn", "%r31", "%p1");
    out.push_str(
        "    add.u32 %r25, %r25, 1;\n\
         \x20   bra L_SW_3S_KL;\n\
         L_SW_3S_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r26, s_wg;\n\
         \x20   shl.b32 %r27, %r1, 8; shl.b32 %r28, %r2, 3; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
         \x20   st.shared.v2.f32 [%r27 +    0], {%fg0, %fg1};\n\
         \x20   st.shared.v2.f32 [%r27 + 1024], {%fu0, %fu1};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SW_3S_EXIT;\n\
         \x20   add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc3s_sk4_reduce_v2(&mut out, "%r27", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
         \x20   add.u32 %r27, %r27, 1024;\n",
    );
    emit_zstc3s_sk4_reduce_v2(&mut out, "%r27", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
         \x20   mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
         \x20   mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SW_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SW_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg1;\n\
         L_SW_3S_EXIT:\n\
         \x20   ret;\n}\n\n",
    );

    // 2d. sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32 (K % 512 == 0, M=1..8, SMEM 13,824 B)
    out.push_str(
        "// ============================================================================\n\
         // Part 2d: sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32 (3-stage cp.async, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm86_nvfp4_zstc_multi3_bm8_bn16_sk4_3s_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_s20, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_s21, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_s22, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_w[12288];\n\
             .shared .align 16 .b8 s_s[1536];\n\
             .reg .pred %p<14>, %pr0;\n\
             .reg .b16  %hsa0, %hsb0;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_szw0, %r_szw1, %r_szs, %r_sw_st, %r_ss_st, %r_sw_rd, %r_ss_rd, %r_sc, %r_sn;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r38, [p_nb0]; ld.param.u32 %r39, [p_nb1];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3_3S_EXIT;\n\
             mov.u32 %r40, %ctaid.x; add.u32 %r41, %r38, %r39;\n\
             setp.lt.u32 %p11, %r40, %r38; @%p11 bra L_M3_3S_S0;\n\
             setp.lt.u32 %p12, %r40, %r41; @%p12 bra L_M3_3S_S1;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_s22]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r40, %r41; shl.b32 %r5, %r5, 4; bra L_M3_3S_GO;\n\
         L_M3_3S_S0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_s20]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r40, 4; bra L_M3_3S_GO;\n\
         L_M3_3S_S1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_s21]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r40, %r38; shl.b32 %r5, %r5, 4;\n\
         L_M3_3S_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             sub.u32 %r37, %r11, 1;\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shr.u32 %r13, %r12, 1; shl.b32 %r17, %r15, 4; cvt.u64.u32 %rd8, %r17;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd5, %r16, %r13; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             add.u32 %r16, %r5, %r14; add.u32 %r16, %r16, 8; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             min.u32 %r16, %r16, %r37; mul.wide.u32 %rd17, %r16, %r13; add.u64 %rd17, %rd17, %rd8; add.u64 %rd17, %rd1, %rd17;\n\
             xor.b32 %r17, %r15, %r14; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r14, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_st, %r18, %r17;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             add.u32 %r16, %r5, %r14; setp.lt.u32 %p1, %r16, %r11; selp.u32 %r_szs, 4, 0, %p1;\n\
             min.u32 %r16, %r16, %r37;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rd6, %r16, %r13;\n\
             shl.b32 %r17, %r15, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r14, 5; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_st, %r18, %r17;\n\
             shl.b32 %r17, %r1, 2; or.b32 %r17, %r17, %r4; xor.b32 %r17, %r17, %r3;\n\
             shl.b32 %r17, %r17, 4; shl.b32 %r18, %r3, 8; add.u32 %r17, %r17, %r18;\n\
             mov.u32 %r18, s_w; add.u32 %r_sw_rd, %r18, %r17;\n\
             shl.b32 %r17, %r3, 5; shl.b32 %r18, %r1, 3; add.u32 %r17, %r17, %r18;\n\
             shl.b32 %r18, %r4, 1; add.u32 %r17, %r17, %r18; mov.u32 %r18, s_s; add.u32 %r_ss_rd, %r18, %r17;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, 0;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3_3S_RED;\n\
             mov.u32 %r_sc, 0;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r25", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p1, %r15, 1; @%p1 bra L_M3_3S_INIT;\n\
         \x20   mov.u32 %r30, 1; mov.u32 %r31, 1;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r30", "%r31");
    out.push_str(
        "L_M3_3S_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_M3_3S_KL:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3_3S_RED;\n\
         \x20   add.u32 %r30, %r25, 1; setp.lt.u32 %p1, %r30, %r15;\n\
         \x20   @%p1 cp.async.wait_group 1; @!%p1 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r30, %r25, 2; setp.ge.u32 %p1, %r30, %r15; @%p1 bra L_M3_3S_COMP;\n",
    );
    emit_zstc3s_bn16_cp_async(&mut out, "%r30", "%r_sn");
    out.push_str(
        "L_M3_3S_COMP:\n\
         \x20   shl.b32 %r35, %r_sc, 12; add.u32 %r35, %r_sw_rd, %r35;\n\
         \x20   ld.shared.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%r35 +    0];\n\
         \x20   ld.shared.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%r35 + 2048];\n\
         \x20   shl.b32 %r35, %r_sc, 9; add.u32 %r35, %r_ss_rd, %r35;\n\
         \x20   ld.shared.b16 %hsa0, [%r35 +   0];\n\
         \x20   ld.shared.b16 %hsb0, [%r35 + 256];\n\
         \x20   shl.b32 %r35, %r25, 2; or.b32 %r35, %r35, %r1;\n\
         \x20   cvt.u64.u32 %rd24, %r35; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   // @E4M3X2_F16X2 %hsa0 %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   // @E4M3X2_F16X2 %hsb0 %scb\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc3s_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    emit_inc_mod3(&mut out, "%r_sc", "%r31", "%p1");
    emit_inc_mod3(&mut out, "%r_sn", "%r31", "%p1");
    out.push_str(
        "    add.u32 %r25, %r25, 1;\n\
         \x20   bra L_M3_3S_KL;\n\
         L_M3_3S_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r26, s_w;\n\
         \x20   shl.b32 %r27, %r1, 9; shl.b32 %r28, %r2, 4; add.u32 %r27, %r27, %r28; add.u32 %r27, %r26, %r27;\n\
         \x20   st.shared.v4.f32 [%r27], {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3_3S_EXIT;\n\
         \x20   add.u32 %r27, %r26, %r28;\n",
    );
    emit_zstc3s_sk4_reduce_v4(&mut out, "%r27", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20   mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3_3S_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M3_3S_EXIT:\n\
         \x20   ret;\n}\n\n",
    );
    out
}

/// Build 3-stage `zstc` PTX for any SM80+ non-Hopper GPU (`sm_80`/`sm_86`/`sm_89`/`sm_120a`/`sm_121a`).
pub fn build_zstc3s_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_part2_zstc3s_raw_ptx();
    if cc_major >= 12 {
        let arch = if cc_minor == 1 { "sm_121a" } else { "sm_120a" };
        let mut out = String::with_capacity(raw.len() + 32_768);
        let _ = writeln!(out, ".version 8.7\n.target {arch}\n.address_size 64\n");
        for line in raw.lines() {
            let trim = line.trim();
            if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
                let t: Vec<&str> = rest.split_whitespace().collect();
                debug_assert_eq!(t.len(), 2);
                let _ = writeln!(out, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
                continue;
            }
            if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
                let t: Vec<&str> = rest.split_whitespace().collect();
                debug_assert_eq!(t.len(), 3);
                let (src, dlo, dhi) = (t[0], t[1], t[2]);
                let _ = writeln!(
                    out,
                    "    {{\n\
                     \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                     \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                     \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                     \x20   }}"
                );
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        return out;
    }
    let mut pre = String::with_capacity(raw.len() + 16_384);
    if cc_major == 8 && cc_minor == 9 {
        pre.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n");
    } else {
        pre.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    }
    for line in raw.lines() {
        let trim = line.trim();
        if cc_major == 8 && cc_minor == 9 {
            if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
                let t: Vec<&str> = rest.split_whitespace().collect();
                debug_assert_eq!(t.len(), 2);
                let _ = writeln!(pre, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
                continue;
            }
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
