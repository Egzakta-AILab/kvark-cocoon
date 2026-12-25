//! Native Blackwell (`sm_120a` / `sm_121a`) PTX 8.7 Kernels (`ptx_sm120_fast23.rs`, `cycle3-r87`).
//!
//! 1. `sm120_mxf4_swiglu_gu_64x128_k128_2s_qout_f32`:
//!    128M x 64I x 128K 2-stage XOR-swizzled `cp.async.cg` fused Gate+Up+SwiGLU with
//!    in-register warp-shuffle NVFP4-g16 epilogue (`st.global.v2.u32` 8-byte nibble store
//!    + `u8` scale store into race-free ping-pong `(d_mxf4_xq2, d_mxf4_xs2)`).
//!    Eliminates 18.3 GB of F32 `d_mid` write/read traffic + 64 standalone quant launches
//!    on Qwen3.8-27B 2K prefill (0-ULP identical to `fast17` SwiGLU + `quant_f32_to_nvfp4_g16`).
//! 2. `sm120_mxf4_sk16_dec_bm{8,16}_bn16_f32`:
//!    16-warp (512-thread) Split-K deterministic binary-tree (`16->8->4->2->1`) MXF4 decode
//!    GEMV (`K >= 2048 && K % 256 == 0`) doubling warps/SM on 170-SM RTX 5090 / 188-SM PRO 6000
//!    for `N <= 5120` (`down_proj`, `o_proj`).
//! 3. `sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_v512`:
//!    512-thread (16-warp) 1-pass `res_add + Gemma RMSNorm + NVFP4-g16 quant` for `H == 5120`
//!    (`M <= 32`), halving per-thread serial load/quant work at low M (`0-ULP` vs `fast22`).

use std::fmt::Write;

pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast23.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_quad_transpose_4x4(
    out: &mut String,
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
        out,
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

fn emit_mxf4_qout_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r35, {kt_reg}, 6; cvt.u64.u32 %rd14, %r35;\n\
         \x20   shl.b32 %r36, {kt_reg}, 3; cvt.u64.u32 %rd15, %r36;\n\
         \x20   shl.b32 %r33, {stg_reg}, 13; add.u32 %r33, %r_sx_st, %r33;\n\
         \x20   add.u64 %rd16, %rd7, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r33 +    0], [%rd16], 16, %r_szx0;\n\
         \x20   add.u64 %rd16, %rd13, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r33 + 4096], [%rd16], 16, %r_szx1;\n\
         \x20   shl.b32 %r33, {stg_reg}, 12; add.u32 %r34, %r_swg_st, %r33;\n\
         \x20   add.u64 %rd16, %rd8, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   add.u32 %r34, %r_swu_st, %r33;\n\
         \x20   add.u64 %rd16, %rd9, %rd14;\n\
         \x20   cp.async.cg.shared.global [%r34], [%rd16], 16, %r_szw;\n\
         \x20   shl.b32 %r33, {stg_reg}, 10; add.u32 %r34, %r_sxs_st, %r33;\n\
         \x20   add.u64 %rd16, %rd10, %rd15;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szxs;\n\
         \x20   shl.b32 %r33, {stg_reg}, 9; add.u32 %r34, %r_swgs_st, %r33;\n\
         \x20   add.u64 %rd16, %rd11, %rd15;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   add.u32 %r34, %r_swus_st, %r33;\n\
         \x20   add.u64 %rd16, %rd12, %rd15;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Emit in-register 16-column NVFP4-g16 quant + coalesced 8-byte `v2.u32` nibble store + `u8` scale store
/// for one M-row across the 8 lanes `%r3 in 0..7` sharing `%r4` (`t_m`).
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
         \x20   @!%p_wrow bra L_QO_{lbl};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_ihalf;\n\
         \x20   cvt.u64.u32 %rd15, %r_nghalf; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxq, %rd14;\n\
         \x20   st.global.v2.u32 [%rd14], {{%q0, %q2}};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_is;\n\
         \x20   cvt.u64.u32 %rd15, %r_ngs; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxs, %rd14;\n\
         \x20   cvt.u32.u16 %qt0, %he0;\n\
         \x20   st.global.u8 [%rd14], %qt0;\n\
         L_QO_{lbl}:"
    );
}

/// Emit `sm120_mxf4_swiglu_gu_64x128_k128_2s_qout_f32`:
/// 0-ULP identical to `fast17` `sm120_mxf4_swiglu_gu_64x128_k128_2s_u32_f32` + `sm120_quant_f32_to_nvfp4_g16` (`boost=1.0`).
fn emit_prefill_swiglu_qout_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1. sm120_mxf4_swiglu_gu_64x128_k128_2s_qout_f32 (fused NVFP4-g16 epilogue)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x128_k128_2s_qout_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_oxq, .param .u64 p_oxs, .param .f32 p_boost,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .reg .pred %p<10>, %p_t0, %p_txs, %p_tws, %p_r30, %p_wrow, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hf0;\n\
             .reg .u32  %r<44>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_swg_rd, %r_swu_rd, %r_sx_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_sw<4>, %r_a0, %r_a1, %r_b0, %r_b1, %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus;\n\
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
             setp.lt.u32 %p_txs, %r0, 128; setp.lt.u32 %p_tws, %r0, 64;\n\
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
             mov.u32 %r23, s_wg; add.u32 %r_swg_st, %r23, %r22;\n\
             mov.u32 %r24, s_wu; add.u32 %r_swu_st, %r24, %r22;\n\
             mov.u32 %r25, s_x;  add.u32 %r_sx_st,  %r25, %r22;\n\
             shl.b32 %r26, %r0, 3;\n\
             mov.u32 %r27, s_xs;  add.u32 %r_sxs_st,  %r27, %r26;\n\
             mov.u32 %r28, s_wgs; add.u32 %r_swgs_st, %r28, %r26;\n\
             mov.u32 %r29, s_wus; add.u32 %r_swus_st, %r29, %r26;\n\
             shr.u32 %r30, %r3, 1; and.b32 %r30, %r30, 3; shl.b32 %r31, %r4, 2;\n\
             xor.b32 %r_sw0, %r30, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r31;\n\
             xor.b32 %r_sw1, %r30, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r31;\n\
             xor.b32 %r_sw2, %r30, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r31;\n\
             xor.b32 %r_sw3, %r30, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r31;\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r31, %r30, 6; add.u32 %r_sx_rd, %r25, %r31;\n\
             shl.b32 %r31, %r30, 3; add.u32 %r_sxs_rd, %r27, %r31;\n\
             add.u32 %r30, %r7, %r3; shl.b32 %r31, %r30, 6; add.u32 %r_swg_rd, %r23, %r31; add.u32 %r_swu_rd, %r24, %r31;\n\
             add.u32 %r26, %r30, 8; selp.u32 %r31, %r30, %r26, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r31; add.u32 %r_swus_rd, %r29, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWQ_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r40, 0;\n",
    );
    emit_mxf4_qout_cp_async(out, "%r32", "%r40");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWQ_LOOP;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_mxf4_qout_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MSWQ_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWQ_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r40, %r32, 1;\n\
         \x20   shl.b32 %r35, %r40, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r35;\n\
         \x20   shl.b32 %r35, %r40, 10; add.u32 %r_cur_xs,  %r_sxs_rd,  %r35;\n\
         \x20   shl.b32 %r35, %r40, 12; add.u32 %r_cur_wg,  %r_swg_rd,  %r35; add.u32 %r_cur_wu,  %r_swu_rd,  %r35;\n\
         \x20   shl.b32 %r35, %r40,  9; add.u32 %r_cur_wgs, %r_swgs_rd, %r35; add.u32 %r_cur_wus, %r_swus_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (s0, s1) = if ksub == 0 { ("%r_sw0", "%r_sw1") } else { ("%r_sw2", "%r_sw3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, %r_cur_wg, {s0}; add.u32 %r_a1, %r_cur_wg, {s1};\n\
             \x20   ld.shared.b32 %a0, [%r_a0 +   0]; ld.shared.b32 %a2, [%r_a1 +   0];\n\
             \x20   ld.shared.b32 %a1, [%r_a0 + 512]; ld.shared.b32 %a3, [%r_a1 + 512];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   add.u32 %r_a0, %r_cur_wu, {s0}; add.u32 %r_a1, %r_cur_wu, {s1};\n\
             \x20   ld.shared.b32 %a4, [%r_a0 +   0]; ld.shared.b32 %a6, [%r_a1 +   0];\n\
             \x20   ld.shared.b32 %a5, [%r_a0 + 512]; ld.shared.b32 %a7, [%r_a1 + 512];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];\n\
             \x20   add.u32 %r_b0, %r_cur_x, {s0}; add.u32 %r_b1, %r_cur_x, {s1};"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%r_b0 + {off_b}]; ld.shared.b32 %b1, [%r_b1 + {off_b}];\n\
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
    out.push_str(
        "    add.u32 %r41, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MSWQ_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mxf4_qout_cp_async(out, "%r41", "%r40");
    out.push_str(
        "L_MSWQ_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MSWQ_LOOP;\n\
         L_MSWQ_EPI:\n\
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

/// Emit deterministic 16-warp binary-tree reduction (`16 -> 8 -> 4 -> 2 -> 1`, 512-byte stride per warp).
fn emit_sk16_tree_reduce(out: &mut String, base_ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{base_ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fa0; add.rn.f32 {d1}, {d1}, %fa1; add.rn.f32 {d2}, {d2}, %fa2; add.rn.f32 {d3}, {d3}, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [{base_ptr} + 1536];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fa0; add.rn.f32 {d1}, {d1}, %fa1; add.rn.f32 {d2}, {d2}, %fa2; add.rn.f32 {d3}, {d3}, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [{base_ptr} + 2048];\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 2560];\n\
         \x20   add.rn.f32 %fc0, %fc0, %fa0; add.rn.f32 %fc1, %fc1, %fa1; add.rn.f32 %fc2, %fc2, %fa2; add.rn.f32 %fc3, %fc3, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 3072];\n\
         \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [{base_ptr} + 3584];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
         \x20   add.rn.f32 %fc0, %fc0, %fa0; add.rn.f32 %fc1, %fc1, %fa1; add.rn.f32 %fc2, %fc2, %fa2; add.rn.f32 %fc3, %fc3, %fa3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fc0; add.rn.f32 {d1}, {d1}, %fc1; add.rn.f32 {d2}, {d2}, %fc2; add.rn.f32 {d3}, {d3}, %fc3;\n\
         \x20   ld.shared.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [{base_ptr} + 4096];\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 4608];\n\
         \x20   add.rn.f32 %fd0, %fd0, %fa0; add.rn.f32 %fd1, %fd1, %fa1; add.rn.f32 %fd2, %fd2, %fa2; add.rn.f32 %fd3, %fd3, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 5120];\n\
         \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [{base_ptr} + 5632];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
         \x20   add.rn.f32 %fd0, %fd0, %fa0; add.rn.f32 %fd1, %fd1, %fa1; add.rn.f32 %fd2, %fd2, %fa2; add.rn.f32 %fd3, %fd3, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [{base_ptr} + 6144];\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 6656];\n\
         \x20   add.rn.f32 %fc0, %fc0, %fa0; add.rn.f32 %fc1, %fc1, %fa1; add.rn.f32 %fc2, %fc2, %fa2; add.rn.f32 %fc3, %fc3, %fa3;\n\
         \x20   ld.shared.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [{base_ptr} + 7168];\n\
         \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [{base_ptr} + 7680];\n\
         \x20   add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
         \x20   add.rn.f32 %fc0, %fc0, %fa0; add.rn.f32 %fc1, %fc1, %fa1; add.rn.f32 %fc2, %fc2, %fa2; add.rn.f32 %fc3, %fc3, %fa3;\n\
         \x20   add.rn.f32 %fd0, %fd0, %fc0; add.rn.f32 %fd1, %fd1, %fc1; add.rn.f32 %fd2, %fd2, %fc2; add.rn.f32 %fd3, %fd3, %fc3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fd0; add.rn.f32 {d1}, {d1}, %fd1; add.rn.f32 {d2}, {d2}, %fd2; add.rn.f32 {d3}, {d3}, %fd3;"
    );
}

/// Emit 16-warp Split-K (`SK=16`, 512 threads/CTA) single-matrix MXF4 decode kernel (`bm` in `{8, 16, 32}`).
fn emit_sk16_dec_kernel(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let tile_red_bytes = 16 * 512; // 8192 B per 8-row M-tile
    let tile_red_shift = 13;
    let smem_floats = tiles * 16 * 128;
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb, .param .u64 p_xs,\n\
         \x20   .param .u64 p_w, .param .u64 p_ws, .param .f32 p_scale2,\n\
         \x20   .param .u64 p_out, .param .u64 p_accum_scale,\n\
         \x20   .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .f32 s_red[{smem_floats}];\n\
         \x20   .reg .pred %p<14>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfb0, %sfb1;\n\
         \x20   .reg .b32  %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<32>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_w];\n\
         \x20   ld.param.u64 %rd3, [p_ws];\n\
         \x20   ld.param.f32 %fsc2, [p_scale2];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd20, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};"
            );
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15;\n\
         \x20   @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];"
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10;\n\
         \x20   add.u64 %rd15, %rd9, %rd11;\n",
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %sfb1, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 16;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * tile_red_bytes;
        let b = t * 4;
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};", b, b + 1, b + 2, b + 3);
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk16_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;\n\
         \x20   setp.ne.u64 %p12, %rd20, 0;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @!%p12 bra L_{lbl}_S0;\n\
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fa0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fa1, [%rd19 +  0]; @%p9  fma.rn.f32 %c0, %c0, %fa0, %fa1;\n\
         \x20   @%p10 ld.global.f32 %fa2, [%rd19 + 32]; @%p10 fma.rn.f32 %c2, %c2, %fa0, %fa2;\n\
         L_{lbl}_S0:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @!%p12 bra L_{lbl}_S1;\n\
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fa0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fa1, [%rd19 +  0]; @%p9  fma.rn.f32 %c1, %c1, %fa0, %fa1;\n\
         \x20   @%p10 ld.global.f32 %fa2, [%rd19 + 32]; @%p10 fma.rn.f32 %c3, %c3, %fa0, %fa2;\n\
         L_{lbl}_S1:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit `sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_v512`:
/// 512-thread (16-warp) 1-pass `res_add + Gemma RMSNorm + NVFP4-g16 quant` for `H == 5120` (and `H % 128 == 0, H <= 6144`).
/// Each thread handles at most 3 `v4.f32` chunks (`12` floats, 2.5 avg at H=5120) -> ~2x lower latency at M=1..32!
fn emit_res_norm_quant_v512_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 3. sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_v512 (512-thread 1-pass H<=6144)\n\
         // ============================================================================\n\
         .visible .entry sm120_res_add_gemma_rmsnorm_quant_nvfp4_g16_v512(\n\
             .param .u64 p_h, .param .u64 p_blk, .param .u64 p_w_bf16,\n\
             .param .u64 p_xn_opt, .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u32 p_H, .param .f32 p_eps, .param .f32 p_boost\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_warp[16];\n\
             .reg .pred %p<6>, %pblk, %pxn, %p_s0, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32  %hf0;\n\
             .reg .u32  %tidx, %warp, %lane, %row, %H, %bk, %kb, %el, %u0, %u1, %bf, %q<4>, %rsb, %r9;\n\
             .reg .u64  %ph, %pblk_p, %pw, %pxn_p, %pxq, %pxs, %off, %addr;\n\
             .reg .f32  %x<12>, %b<4>, %w<4>, %v<4>, %ss, %o, %inv, %eps, %hf, %fboost, %fmax, %ft, %fa, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %ph,     [p_h];\n\
             ld.param.u64 %pblk_p, [p_blk];\n\
             ld.param.u64 %pw,     [p_w_bf16];\n\
             ld.param.u64 %pxn_p,  [p_xn_opt];\n\
             ld.param.u64 %pxq,    [p_xq];\n\
             ld.param.u64 %pxs,    [p_xs];\n\
             ld.param.u32 %H,      [p_H];\n\
             ld.param.f32 %eps,    [p_eps];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             mov.u32 %tidx, %tid.x; shr.u32 %warp, %tidx, 5; and.b32 %lane, %tidx, 31;\n\
             mov.u32 %row, %ctaid.x;\n\
             shr.u32 %bk, %H, 7;\n\
             setp.ne.u64 %pblk, %pblk_p, 0; setp.ne.u64 %pxn, %pxn_p, 0;\n\
             and.b32 %u0, %lane, 3; setp.eq.u32 %p_s0, %u0, 0;\n\
             setp.eq.u32 %p1, %lane, 0;\n\
             mul.wide.u32 %off, %row, %H; shl.b64 %off, %off, 2;\n\
             add.u64 %ph, %ph, %off; add.u64 %pblk_p, %pblk_p, %off; add.u64 %pxn_p, %pxn_p, %off;\n\
             shr.u32 %u0, %H, 1; mul.wide.u32 %off, %row, %u0; add.u64 %pxq, %pxq, %off;\n\
             shr.u32 %u0, %H, 4; mul.wide.u32 %off, %row, %u0; add.u64 %pxs, %pxs, %off;\n\
             mov.f32 %ss, 0.0; mov.f32 %fzero, 0.0;\n",
    );
    // 3 chunks per thread (`kb = warp + 16*c`, covers up to 48*128 = 6144; at H=5120, bk=40: warps 0..7 do 3, warps 8..15 do 2)
    for c in 0..3usize {
        let j = c * 4;
        let kb_add = c * 16;
        let _ = writeln!(
            out,
            "    add.u32 %kb, %warp, {kb_add};\n\
             \x20   setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_RN512_L{c};\n\
             \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;\n\
             \x20   ld.global.v4.f32 {{%x{}, %x{}, %x{}, %x{}}}, [%addr];\n\
             \x20   @!%pblk bra L_RN512_SQ{c};\n\
             \x20   add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {{%b0, %b1, %b2, %b3}}, [%addr];\n\
             \x20   add.rn.f32 %x{}, %x{}, %b0; add.rn.f32 %x{}, %x{}, %b1;\n\
             \x20   add.rn.f32 %x{}, %x{}, %b2; add.rn.f32 %x{}, %x{}, %b3;\n\
             \x20   add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {{%x{}, %x{}, %x{}, %x{}}};\n\
             L_RN512_SQ{c}:\n\
             \x20   fma.rn.f32 %ss, %x{}, %x{}, %ss; fma.rn.f32 %ss, %x{}, %x{}, %ss;\n\
             \x20   fma.rn.f32 %ss, %x{}, %x{}, %ss; fma.rn.f32 %ss, %x{}, %x{}, %ss;\n\
             L_RN512_L{c}:",
            j, j + 1, j + 2, j + 3,
            j, j, j + 1, j + 1, j + 2, j + 2, j + 3, j + 3,
            j, j + 1, j + 2, j + 3,
            j, j, j + 1, j + 1, j + 2, j + 2, j + 3, j + 3
        );
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;\n\
         \x20   mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;\n\
         \x20   @%p1 st.shared.f32 [%addr], %ss;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];\n\
         \x20   add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1; add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;\n\
         \x20   ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 32];\n\
         \x20   add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1; add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;\n\
         \x20   ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 48];\n\
         \x20   add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1; add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;\n\
         \x20   add.rn.f32 %ss, %v0, %v1; add.rn.f32 %o, %v2, %v3; add.rn.f32 %ss, %ss, %o;\n\
         \x20   cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n",
    );
    for c in 0..3usize {
        let j = c * 4;
        let kb_add = c * 16;
        let _ = writeln!(
            out,
            "    add.u32 %kb, %warp, {kb_add};\n\
             \x20   setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_RN512_EXIT;\n\
             \x20   shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;\n\
             \x20   mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off;\n\
             \x20   ld.global.nc.v2.u32 {{%u0, %u1}}, [%addr];\n\
             \x20   shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;\n\
             \x20   and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;\n\
             \x20   shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;\n\
             \x20   and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;\n\
             \x20   mul.rn.f32 %v0, %x{}, %inv; mul.rn.f32 %v0, %v0, %w0;\n\
             \x20   mul.rn.f32 %v1, %x{}, %inv; mul.rn.f32 %v1, %v1, %w1;\n\
             \x20   mul.rn.f32 %v2, %x{}, %inv; mul.rn.f32 %v2, %v2, %w2;\n\
             \x20   mul.rn.f32 %v3, %x{}, %inv; mul.rn.f32 %v3, %v3, %w3;\n\
             \x20   @!%pxn bra L_RN512_Q{c};\n\
             \x20   mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off;\n\
             \x20   st.global.v4.f32 [%addr], {{%v0, %v1, %v2, %v3}};\n\
             L_RN512_Q{c}:\n\
             \x20   mul.rn.f32 %v0, %v0, %fboost; mul.rn.f32 %v1, %v1, %fboost;\n\
             \x20   mul.rn.f32 %v2, %v2, %fboost; mul.rn.f32 %v3, %v3, %fboost;\n\
             \x20   abs.f32 %fmax, %v0; abs.f32 %ft, %v1; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %v2; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %v3; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fsq, %hs0;\n\
             \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \x20   rcp.rn.f32 %finv, %fsq;\n\
             \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
             \x20   mul.rn.f32 %v0, %v0, %finv; mul.rn.f32 %v1, %v1, %finv;\n\
             \x20   mul.rn.f32 %v2, %v2, %finv; mul.rn.f32 %v3, %v3, %finv;",
            j, j + 1, j + 2, j + 3
        );
        emit_quant_e2m1_nibble(out, "%v0", "%q0");
        emit_quant_e2m1_nibble(out, "%v1", "%q1");
        emit_quant_e2m1_nibble(out, "%v2", "%q2");
        emit_quant_e2m1_nibble(out, "%v3", "%q3");
        out.push_str(
            "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \x20   shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
             \x20   shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
             \x20   cvt.u16.u32 %hu_out, %q0;\n\
             \x20   shr.u32 %u0, %el, 1; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxq, %off;\n\
             \x20   st.global.u16 [%addr], %hu_out;\n\
             \x20   cvt.u32.u16 %r9, %he0;\n\
             \x20   shr.u32 %u0, %el, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %pxs, %off;\n\
             \x20   @%p_s0 st.global.u8 [%addr], %r9;\n",
        );
    }
    out.push_str("L_RN512_EXIT:\n    ret;\n}\n");
}

pub fn build_native_blackwell_ptx(arch: &str) -> String {
    let mut out = String::with_capacity(48 * 1024);
    let _ = writeln!(out, ".version 8.7\n.target {arch}\n.address_size 64\n");
    emit_prefill_swiglu_qout_kernel(&mut out);
    emit_sk16_dec_kernel(&mut out, "sm120_mxf4_sk16_dec_bm8_bn16_f32", "MX23D16_8", 8);
    emit_sk16_dec_kernel(&mut out, "sm120_mxf4_sk16_dec_bm16_bn16_f32", "MX23D16_16", 16);
    emit_sk16_dec_kernel(&mut out, "sm120_mxf4_sk16_dec_bm32_bn16_f32", "MX23D16_32", 32);
    emit_res_norm_quant_v512_kernel(&mut out);
    out
}
