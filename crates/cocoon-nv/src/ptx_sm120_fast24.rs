//! Native Blackwell (`sm_120a` / `sm_121a`) PTX 8.7 Kernels (`ptx_sm120_fast24.rs`, `cycle3-r88`).
//!
//! High-occupancy 64M half-tile MXF4 prefill kernels targeting 3 CTAs/SM (`~72-76` regs/thread,
//! `27 KiB` SMEM/CTA with `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100`):
//! 1. `sm120_mxf4_swiglu_gu_64x64_k128_2s_qout_f32`:
//!    64M x 64I x 128K 2-stage XOR-swizzled `cp.async.cg` fused Gate+Up+SwiGLU with in-register
//!    warp-shuffle NVFP4-g16 epilogue into `(d_mxf4_xq2, d_mxf4_xs2)`.
//!    Halves accumulator registers (`32` vs `64`) and cuts SMEM from `37 KiB` to `27 KiB`
//!    (`3x` CTA/SM occupancy vs `fast23`), 0-ULP bit-identical to `fast23` `qout` and `fast17 + quant`.
//! 2. `sm120_mxf4_prefill_128n64m_k128_2s_u32_f32`:
//!    128N x 64M x 128K 2-stage XOR-swizzled `cp.async.cg` dense prefill GEMM.
//!    Halves accumulator registers (`32` vs `64`) and cuts SMEM from `36 KiB` to `27 KiB`
//!    (`3` CTAs/SM vs `1-2`), 0-ULP bit-identical to `fast17` `128x128_k128_2s_u32_f32`.

use std::fmt::Write;

pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast24.rs")
        .replace("\r\n", "\n")
        .into_bytes()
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
         \x20   @!%p_wrow bra L_QO64_{lbl};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_ihalf;\n\
         \x20   cvt.u64.u32 %rd15, %r_nghalf; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxq, %rd14;\n\
         \x20   st.global.v2.u32 [%rd14], {{%q0, %q2}};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_is;\n\
         \x20   cvt.u64.u32 %rd15, %r_ngs; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxs, %rd14;\n\
         \x20   cvt.u32.u16 %qt0, %he0;\n\
         \x20   st.global.u8 [%rd14], %qt0;\n\
         L_QO64_{lbl}:"
    );
}

/// Emit `sm120_mxf4_swiglu_gu_64x64_k128_2s_qout_f32`:
/// 64M x 64I x 128K high-occupancy (3 CTAs/SM) fused SwiGLU + NVFP4-g16 epilogue.
fn emit_prefill_swiglu64_qout_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 1. sm120_mxf4_swiglu_gu_64x64_k128_2s_qout_f32 (3-CTA/SM fused SwiGLU+QOut)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x64_k128_2s_qout_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_oxq, .param .u64 p_oxs, .param .f32 p_boost,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .reg .pred %p<10>, %p_t0, %p_tws, %p_r30, %p_wrow, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hf0;\n\
             .reg .u32  %r<44>, %r_szw, %r_szx, %r_szws, %r_szxs;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_swg_rd, %r_swu_rd, %r_sx_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_sw<4>, %r_a0, %r_a1, %r_b0, %r_b1, %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus;\n\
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
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWQ64_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r40, 0;\n",
    );
    emit_swiglu64_cp_async(out, "%r32", "%r40");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWQ64_LOOP;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_swiglu64_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MSWQ64_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWQ64_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r40, %r32, 1;\n\
         \x20   shl.b32 %r35, %r40, 12; add.u32 %r_cur_x,   %r_sx_rd,   %r35; add.u32 %r_cur_wg, %r_swg_rd, %r35; add.u32 %r_cur_wu, %r_swu_rd, %r35;\n\
         \x20   shl.b32 %r35, %r40,  9; add.u32 %r_cur_xs,  %r_sxs_rd,  %r35; add.u32 %r_cur_wgs, %r_swgs_rd, %r35; add.u32 %r_cur_wus, %r_swus_rd, %r35;\n",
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
        for bm in 0..4usize {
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
         \x20   setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MSWQ64_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_swiglu64_cp_async(out, "%r41", "%r40");
    out.push_str(
        "L_MSWQ64_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MSWQ64_LOOP;\n\
         L_MSWQ64_EPI:\n\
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

/// Emit `sm120_mxf4_prefill_128n64m_k128_2s_u32_f32`:
/// 128N x 64M x 128K high-occupancy (3 CTAs/SM) dense prefill GEMM, 0-ULP == fast17 128x128.
fn emit_prefill_dense128n64m_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 2. sm120_mxf4_prefill_128n64m_k128_2s_u32_f32 (3-CTA/SM dense prefill)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_128n64m_k128_2s_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws, %p_txs;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw0, %r_szw1, %r_szx, %r_szws, %r_szxs;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sw_rd, %r_sx_rd, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_sw<4>, %r_a0, %r_a1, %r_b0, %r_b1, %r_sw_cur, %r_sx_cur, %r_sws_cur, %r_sxs_cur;\n\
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
             shr.u32 %r28, %r3, 1; and.b32 %r28, %r28, 3; shl.b32 %r29, %r4, 2;\n\
             xor.b32 %r_sw0, %r28, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r29;\n\
             xor.b32 %r_sw1, %r28, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r29;\n\
             xor.b32 %r_sw2, %r28, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r29;\n\
             xor.b32 %r_sw3, %r28, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r29;\n\
             add.u32 %r28, %r8, %r3; shl.b32 %r29, %r28, 6; add.u32 %r_sx_rd, %r24, %r29;\n\
             shl.b32 %r29, %r28, 3; add.u32 %r_sxs_rd, %r27, %r29;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; add.u32 %r_sw_rd, %r23, %r29;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3; add.u32 %r_sws_rd, %r26, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MP64_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r40, 0;\n",
    );
    emit_dense64_cp_async(out, "%r32", "%r40");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MP64_LOOP;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_dense64_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_MP64_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MP64_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r40, %r32, 1;\n\
         \x20   shl.b32 %r35, %r40, 13; add.u32 %r_sw_cur, %r_sw_rd, %r35;\n\
         \x20   shl.b32 %r35, %r40, 12; add.u32 %r_sx_cur, %r_sx_rd, %r35;\n\
         \x20   shl.b32 %r35, %r40, 10; add.u32 %r_sws_cur, %r_sws_rd, %r35;\n\
         \x20   shl.b32 %r35, %r40,  9; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (s0, s1) = if ksub == 0 { ("%r_sw0", "%r_sw1") } else { ("%r_sw2", "%r_sw3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, %r_sw_cur, {s0}; add.u32 %r_a1, %r_sw_cur, {s1};\n\
             \x20   add.u32 %r_b0, %r_sx_cur, {s0}; add.u32 %r_b1, %r_sx_cur, {s1};\n\
             \x20   ld.shared.b32 %a0, [%r_a0 +    0]; ld.shared.b32 %a2, [%r_a1 +    0];\n\
             \x20   ld.shared.b32 %a1, [%r_a0 +  512]; ld.shared.b32 %a3, [%r_a1 +  512];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];\n\
             \x20   ld.shared.b32 %a4, [%r_a0 + 1024]; ld.shared.b32 %a6, [%r_a1 + 1024];\n\
             \x20   ld.shared.b32 %a5, [%r_a0 + 1536]; ld.shared.b32 %a7, [%r_a1 + 1536];\n\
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
                "    ld.shared.b32 %b0, [%r_b0 + {off_b}]; ld.shared.b32 %b1, [%r_b1 + {off_b}];\n\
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
    out.push_str(
        "    add.u32 %r41, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_MP64_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_dense64_cp_async(out, "%r41", "%r40");
    out.push_str(
        "L_MP64_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MP64_LOOP;\n\
         L_MP64_EPI:\n",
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
            let lbl = format!("MP64E_{an}_{bm}");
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

pub fn build_native_blackwell_ptx(arch: &str) -> String {
    let mut out = String::with_capacity(32 * 1024);
    let _ = writeln!(out, ".version 8.7\n.target {arch}\n.address_size 64\n");
    emit_prefill_swiglu64_qout_kernel(&mut out);
    emit_prefill_dense128n64m_kernel(&mut out);
    out
}
