//! Wave 2 (`w2-r3`): Blackwell-only (`sm_120a` / `sm_121a`) `0-ULP` Qwen4 kernels.
//! Loaded ONLY when `cc_major >= 12` (never on Ampere `sm_86`, Ada `sm_89`, or Hopper `sm_90`),
//! strictly preserving 0-ULP identity on Wave 1 architectures and `0-ULP` bit-identity with
//! the `fast14`/`fast19`/`v115` references on Blackwell.
//!
//! 1. `sm120_w2_s8_row_gemm_64m32n_k128_2s_f32`:
//!    Zero-SK, 4x-higher-AI (`64M x 32N x 128K`, 8 warps = 4 M-warps x 2 N-warps, 2-stage `cp.async`,
//!    `24 KiB` SMEM, `%id<8>` accumulators) INT8-TC GEMM for `hc.down` (`N=256, K=8192`).
//!    `0-ULP` == `sm86_s8_row_gemm_128m128n_k64_2s_f32`.
//! 2. `sm120_w2_hc_post_down_s8row_f32`:
//!    Single-pass fused `q4_hc_post_down` (`silu(down * inv_hc)` + `2*sigmoid(inj * inv_hc)`)
//!    + per-row `F32 -> S8 + F32 scale` (`K=256`, 1 warp/row, zero intermediate DRAM traffic).
//!    `0-ULP` == `q4_hc_post_down_f32` + `sm86_f32_to_s8_row_vec`.
//! 3. `sm120_w2_nvfp4_hc_down_inj_zstc_bm16_bn16_sk8_f32`:
//!    Zero-spill `BM=16` (`16 KiB` SMEM, `%fa<8>`) generalization of `hc_down_inj_zstc_bm8_bn16_sk8`
//!    (replaces spilling `BM=32` while doubling CTA count at `M=32..64`, `0-ULP`).
//! 4. `sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm{8,16}_bn16_qout_f32`:
//!    `BN=16` + zero-spill `BM={8,16}` + optional fused `NVFP4-g16` (`boost=4.0`) epilogue (`0-ULP`).
//! 5. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_sk4_qout_f32`:
//!    Zero-spill `BN=16, BM=8` across all `M=1..64` (392 CTAs at `M=64`) + optional fused `NVFP4-g16` (`0-ULP`).
//! 6. `sm120_w2_q4_rmsnorm_gated_sigmoid_nvfp4_boost_f32`:
//!    Fused GDN head-128 RMSNorm * sigmoid(z) -> `NVFP4-g16` (`boost`) (`0-ULP`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_w2_q4.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
    );
}

fn emit_sk4_tree_reduce_v4(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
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

fn emit_sk4_tree_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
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

fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

fn emit_quant_e2m1_nibble(out: &mut String, val_reg: &str, out_reg: &str) {
    let _ = writeln!(
        out,
        "    abs.f32 %fa_q, {val_reg};\n\
         \x20   setp.ge.f32 %pq, %fa_q, 0.25; selp.u32 {out_reg}, 1, 0, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 0.75; selp.u32 {out_reg}, 2, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 1.25; selp.u32 {out_reg}, 3, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 1.75; selp.u32 {out_reg}, 4, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 2.50; selp.u32 {out_reg}, 5, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 3.50; selp.u32 {out_reg}, 6, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa_q, 5.00; selp.u32 {out_reg}, 7, {out_reg}, %pq;\n\
         \x20   mov.b32 %rsb, {val_reg}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \x20   or.b32 {out_reg}, {out_reg}, %rsb;"
    );
}

fn emit_bn16_row_quant_g16(
    out: &mut String,
    val_lo: &str,
    val_hi: &str,
    row_reg: &str,
    col_base_reg: &str,
    stride_cols_reg: &str,
    pred_write: &str,
) {
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fq0, {val_lo}, %fboost; mul.rn.f32 %fq1, {val_hi}, %fboost;\n\
         \x20   abs.f32 %fmax, %fq0; abs.f32 %ftq, %fq1; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax, 16, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   mul.rn.f32 %fsc_q, %fmax, 0f3E2AAAAB;\n\
         \x20   mov.f32 %fzero_q, 0.0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he_q, %fzero_q, %fsc_q;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf_q, %he_q;\n\
         \x20   mov.b32 {{%hs_q0, %hs_q1}}, %hf_q;\n\
         \x20   cvt.f32.f16 %fsq, %hs_q0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv_q, %fsq;\n\
         \x20   selp.f32 %finv_q, %finv_q, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 %fq0, %fq0, %finv_q; mul.rn.f32 %fq1, %fq1, %finv_q;"
    );
    emit_quant_e2m1_nibble(out, "%fq0", "%qn0");
    emit_quant_e2m1_nibble(out, "%fq1", "%qn1");
    let _ = writeln!(
        out,
        "    shfl.sync.down.b32 %qnt, %qn0,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shr.u32 %rq0, {stride_cols_reg}, 1; mul.wide.u32 %rd_q0, {row_reg}, %rq0;\n\
         \x20   shr.u32 %rq1, {col_base_reg}, 1; cvt.u64.u32 %rd_q1, %rq1; add.u64 %rd_q0, %rd_q0, %rd_q1; add.u64 %rd_q0, %rd_oxq, %rd_q0;\n\
         \x20   @{pred_write} st.global.v2.u32 [%rd_q0], {{%qn0, %qn1}};\n\
         \x20   shr.u32 %rq0, {stride_cols_reg}, 4; mul.wide.u32 %rd_q0, {row_reg}, %rq0;\n\
         \x20   shr.u32 %rq1, {col_base_reg}, 4; cvt.u64.u32 %rd_q1, %rq1; add.u64 %rd_q0, %rd_q0, %rd_q1; add.u64 %rd_q0, %rd_oxs, %rd_q0;\n\
         \x20   cvt.u32.u16 %rq2, %he_q;\n\
         \x20   @{pred_write} st.global.u8 [%rd_q0], %rq2;"
    );
}

/// 1. `sm120_w2_s8_row_gemm_64m32n_k128_2s_f32`
/// Grid: `(ceil(M/64), ceil(N/32), 1)`, Block: `(256, 1, 1)`. Requires `K % 128 == 0`.
/// Zero SK reduction, 4 M-warps (16M) x 2 N-warps (16N), 2-stage `cp.async.cg`, `24 KiB` SMEM, `%id<8>`.
fn emit_s8_row_gemm_64m32n(out: &mut String) {
    let emit_cp = |o: &mut String, kt: &str, sx_stg: &str, sw_stg: &str| {
        let _ = writeln!(
            o,
            "    shl.b32 %r33, {kt}, 7; cvt.u64.u32 %rd10, %r33;\n\
             \x20   add.u32 %r34, %r_sx_st, {sx_stg};\n\
             \x20   add.u64 %rd11, %rd6, %rd10;\n\
             \x20   cp.async.cg.shared.global.L2::256B [%r34 +    0], [%rd11], 16, %r_szx0;\n\
             \x20   add.u64 %rd11, %rd11, %rd_x32;\n\
             \x20   cp.async.cg.shared.global.L2::256B [%r34 + 4096], [%rd11], 16, %r_szx1;\n\
             \x20   add.u32 %r34, %r_sw_st, {sw_stg};\n\
             \x20   add.u64 %rd11, %rd7, %rd10;\n\
             \x20   cp.async.cg.shared.global.L2::256B [%r34], [%rd11], 16, %r_szw;\n\
             \x20   cp.async.commit_group;"
        );
    };

    out.push_str(
        "// ============================================================================\n\
         // 1. sm120_w2_s8_row_gemm_64m32n_k128_2s_f32 (high-AI zero-SK 0-ULP INT8-TC)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_s8_row_gemm_64m32n_k128_2s_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wq,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_out_stride\n\
         )\n\
         {\n\
             .shared .align 64 .b8 s_x[16384];\n\
             .shared .align 64 .b8 s_w[8192];\n\
             .reg .pred %p<14>;\n\
             .reg .u32 %r<46>, %r_szx0, %r_szx1, %r_szw, %r_sx_st, %r_sw_st;\n\
             .reg .u32 %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n;\n\
             .reg .s32 %id<8>;\n\
             .reg .u64 %rd<16>, %rd_x32;\n\
             .reg .f32 %fsc2, %fws0, %fws1, %fxs0, %fxs1, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<4>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r35, %r1, 2; // wn in 0..1 (16N per warp)\n\
             and.b32 %r36, %r1, 3; // wm in 0..3 (16M per warp)\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; // cta_m = ctaid.x * 64\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5; // cta_n = ctaid.y * 32\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2S864_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_W2S864_EXIT;\n\
             // cp.async Swizzle<3,4,3>: off(r, c) = (r << 7) | ((c ^ (r & 7)) << 4), c in 0..7\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7; // r0 in 0..31, c in 0..7\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17; // 32 rows * K\n\
             // Global X pointers (2 rows per thread: r0 and r0+32)\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32;\n\
             setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             // Global W pointer (all 256 threads load 32 rows x 128 B)\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             // ldmatrix.x4 bases for A (W: 16 rows x 32 B per ks in 0..3)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             shl.b32 %r28, %r35, 4; and.b32 %r29, %r26, 1; shl.b32 %r29, %r29, 3; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r27;\n\
             shl.b32 %r31, %r28, 7; mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n\
             shr.u32 %r29, %r26, 1;\n",
    );
    for ks in 0..4usize {
        let c_base = ks * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r32, %r29, {c_base}; xor.b32 %r32, %r32, %r27; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    // ldmatrix.x4 bases for B (X: 2 M-tiles = 16 rows x 32 B per ks in 0..3)
    out.push_str(
        "    shl.b32 %r28, %r36, 4; and.b32 %r29, %r26, 2; shl.b32 %r29, %r29, 2; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r27;\n\
             shl.b32 %r31, %r28, 7; mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n\
             and.b32 %r29, %r26, 1;\n",
    );
    for ks in 0..4usize {
        let c_base = ks * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r32, %r29, {c_base}; xor.b32 %r32, %r32, %r27; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..8usize {
        let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
    }
    out.push_str(
        "    shr.u32 %r31, %r12, 7; // n_k128 = K / 128\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n",
    );
    emit_cp(out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_W2S864_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r31;\n\
             xor.b32 %r_stgx_n, %r_stgx, 8192;\n\
             xor.b32 %r_stgw_n, %r_stgw, 4096;\n\
             @!%p12 bra L_W2S864_NOCP;\n",
    );
    emit_cp(out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_W2S864_NOCP:\n");
    for ks in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
             \x20   add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%id0, %id1, %id2, %id3}};\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id4, %id5, %id6, %id7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%id4, %id5, %id6, %id7}};"
        );
    }
    out.push_str(
        "    @!%p12 bra L_W2S864_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_W2S864_KL;\n\
         L_W2S864_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r38, %r35, 4; add.u32 %r38, %r5, %r38; add.u32 %r38, %r38, %r3; add.u32 %r39, %r38, 8;\n\
             setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;\n\
             mov.f32 %fws0, 0.0; mov.f32 %fws1, 0.0;\n\
             cvt.u64.u32 %rd12, %r38; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             @%p6 ld.global.nc.f32 %fws0, [%rd12]; mul.rn.f32 %fws0, %fws0, %fsc2;\n\
             cvt.u64.u32 %rd12, %r39; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             @%p7 ld.global.nc.f32 %fws1, [%rd12]; mul.rn.f32 %fws1, %fws1, %fsc2;\n\
             shl.b32 %r42, %r36, 4; add.u32 %r42, %r6, %r42; shl.b32 %r43, %r4, 1; add.u32 %r42, %r42, %r43;\n",
    );
    for mi in 0..2usize {
        let d0 = mi * 4;
        let m_add = mi * 8;
        let _ = writeln!(
            out,
            "    add.u32 %r40, %r42, {m_add}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p8, %r40, %r10; setp.lt.u32 %p9, %r41, %r10;\n\
             \x20   @!%p8 bra L_W2S864_M_{mi};\n\
             \x20   mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;\n\
             \x20   cvt.u64.u32 %rd12, %r40; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   ld.global.nc.f32 %fxs0, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r41; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             \x20   @%p9 ld.global.nc.f32 %fxs1, [%rd12];\n\
             \x20   cvt.rn.f32.s32 %fd0, %id{}; mul.rn.f32 %fx0, %fws0, %fxs0; mul.rn.f32 %fd0, %fd0, %fx0;\n\
             \x20   cvt.rn.f32.s32 %fd2, %id{}; mul.rn.f32 %fx1, %fws1, %fxs0; mul.rn.f32 %fd2, %fd2, %fx1;\n\
             \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
             \x20   @!%p5 bra L_W2S864_S0_{mi};\n\
             \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
             \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd0, %fd0, %fx0, %fx1;\n\
             \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd2, %fd2, %fx0, %fx2;\n\
             L_W2S864_S0_{mi}:\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %fd0; @%p7 st.global.f32 [%rd12 + 32], %fd2;\n\
             \x20   @!%p9 bra L_W2S864_M_{mi};\n\
             \x20   cvt.rn.f32.s32 %fd1, %id{}; mul.rn.f32 %fx0, %fws0, %fxs1; mul.rn.f32 %fd1, %fd1, %fx0;\n\
             \x20   cvt.rn.f32.s32 %fd3, %id{}; mul.rn.f32 %fx1, %fws1, %fxs1; mul.rn.f32 %fd3, %fd3, %fx1;\n\
             \x20   mul.wide.u32 %rd12, %r41, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
             \x20   @!%p5 bra L_W2S864_S1_{mi};\n\
             \x20   cvt.u64.u32 %rd14, %r41; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
             \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fd1, %fd1, %fx0, %fx1;\n\
             \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fd3, %fd3, %fx0, %fx2;\n\
             L_W2S864_S1_{mi}:\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %fd1; @%p7 st.global.f32 [%rd12 + 32], %fd3;\n\
             L_W2S864_M_{mi}:",
            d0, d0 + 2, d0 + 1, d0 + 3
        );
    }
    out.push_str("L_W2S864_EXIT:\n    ret;\n}\n\n");
}

/// 2. `sm120_w2_hc_post_down_s8row_f32`:
/// Single-pass fused `q4_hc_post_down` (`silu(down * inv_hc)` + `2*sigmoid(inj * inv_hc)`)
/// + `sm86_f32_to_s8_row_vec` for `K=256`. Grid: `(ceil(M/8), 1, 1)`, Block: `(256, 1, 1)`.
/// Exact `0-ULP` bit-identity with `q4_hc_post_down_f32` followed by `sm86_f32_to_s8_row_vec`!
fn emit_hc_post_down_s8row(out: &mut String) {
    let inv_127_hex = format!("0f{:08X}", (1.0f32 / 127.0f32).to_bits());
    let f127_hex = format!("0f{:08X}", 127.0f32.to_bits());
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 2. sm120_w2_hc_post_down_s8row_f32 (0-ULP fused hc_post_down + f32->s8_row)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_hc_post_down_s8row_f32(\n\
             .param .u64 p_down,\n\
             .param .u64 p_inj,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_M,\n\
             .param .u32 p_n_inj_per_row,\n\
             .param .f32 p_inv_hc\n\
         )\n\
         {{\n\
             .reg .pred %p<6>;\n\
             .reg .u32 %r<14>, %ru0;\n\
             .reg .s32 %i<4>;\n\
             .reg .u64 %rd<10>;\n\
             .reg .f32 %f<8>, %fa<6>, %finv_hc, %fmax, %fsc, %finv, %ft, %fe, %fr;\n\
             ld.param.u64 %rd0, [p_down];\n\
             ld.param.u64 %rd1, [p_inj];\n\
             ld.param.u64 %rd2, [p_xq];\n\
             ld.param.u64 %rd3, [p_xs];\n\
             ld.param.u32 %r0, [p_M];\n\
             ld.param.u32 %r1, [p_n_inj_per_row];\n\
             ld.param.f32 %finv_hc, [p_inv_hc];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r3;\n\
             setp.ge.u32 %p0, %r5, %r0; @%p0 bra L_W2PDS8_EXIT;\n\
             shl.b32 %r6, %r5, 8; shl.b32 %r7, %r4, 2; add.u32 %r8, %r6, %r7;\n\
             cvt.u64.u32 %rd4, %r8; shl.b64 %rd5, %rd4, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.nc.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd5 +   0];\n\
             ld.global.nc.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd5 + 512];"
    );
    for i in 0..8usize {
        let _ = writeln!(
            out,
            "    mul.f32 %f{i}, %f{i}, %finv_hc;\n\
             \x20   mul.f32 %ft, %f{i}, 0fBFB8AA3B; ex2.approx.f32 %fe, %ft; add.f32 %fe, %fe, 1.0; rcp.approx.f32 %fr, %fe;\n\
             \x20   mul.f32 %f{i}, %f{i}, %fr;"
        );
    }
    let _ = writeln!(
        out,
        "    abs.f32 %fa0, %f0; abs.f32 %fa1, %f1; max.f32 %fa0, %fa0, %fa1;\n\
         \x20   abs.f32 %fa2, %f2; abs.f32 %fa3, %f3; max.f32 %fa2, %fa2, %fa3;\n\
         \x20   max.f32 %fmax, %fa0, %fa2;\n\
         \x20   abs.f32 %fa0, %f4; abs.f32 %fa1, %f5; max.f32 %fa0, %fa0, %fa1;\n\
         \x20   abs.f32 %fa2, %f6; abs.f32 %fa3, %f7; max.f32 %fa2, %fa2, %fa3;\n\
         \x20   max.f32 %fa0, %fa0, %fa2; max.f32 %fmax, %fmax, %fa0;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax, 16, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   shfl.sync.bfly.b32 %ft, %fmax,  1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
         \x20   setp.gt.f32 %p2, %fmax, 0.0;\n\
         \x20   mov.f32 %fsc, 0.0; mov.f32 %finv, 0.0;\n\
         \x20   @%p2 mul.rn.f32 %fsc, %fmax, {inv_127_hex};\n\
         \x20   @%p2 rcp.approx.f32 %finv, %fmax;\n\
         \x20   mul.rn.f32 %finv, %finv, {f127_hex};\n\
         \x20   setp.eq.u32 %p3, %r4, 0;\n\
         \x20   @!%p3 bra L_W2PDS8_Q;\n\
         \x20   cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
         \x20   st.global.f32 [%rd6], %fsc;\n\
         L_W2PDS8_Q:\n\
         \x20   add.u64 %rd7, %rd2, %rd4;\n\
         \x20   mul.rn.f32 %f0, %f0, %finv; mul.rn.f32 %f1, %f1, %finv; mul.rn.f32 %f2, %f2, %finv; mul.rn.f32 %f3, %f3, %finv;\n\
         \x20   cvt.rni.s32.f32 %i0, %f0; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
         \x20   cvt.rni.s32.f32 %i1, %f1; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
         \x20   cvt.rni.s32.f32 %i2, %f2; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
         \x20   cvt.rni.s32.f32 %i3, %f3; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
         \x20   and.b32 %ru0, %i0, 0xff;\n\
         \x20   and.b32 %r9, %i1, 0xff; shl.b32 %r9, %r9,  8; or.b32 %ru0, %ru0, %r9;\n\
         \x20   and.b32 %r9, %i2, 0xff; shl.b32 %r9, %r9, 16; or.b32 %ru0, %ru0, %r9;\n\
         \x20   and.b32 %r9, %i3, 0xff; shl.b32 %r9, %r9, 24; or.b32 %ru0, %ru0, %r9;\n\
         \x20   st.global.u32 [%rd7 +   0], %ru0;\n\
         \x20   mul.rn.f32 %f4, %f4, %finv; mul.rn.f32 %f5, %f5, %finv; mul.rn.f32 %f6, %f6, %finv; mul.rn.f32 %f7, %f7, %finv;\n\
         \x20   cvt.rni.s32.f32 %i0, %f4; max.s32 %i0, %i0, -127; min.s32 %i0, %i0, 127;\n\
         \x20   cvt.rni.s32.f32 %i1, %f5; max.s32 %i1, %i1, -127; min.s32 %i1, %i1, 127;\n\
         \x20   cvt.rni.s32.f32 %i2, %f6; max.s32 %i2, %i2, -127; min.s32 %i2, %i2, 127;\n\
         \x20   cvt.rni.s32.f32 %i3, %f7; max.s32 %i3, %i3, -127; min.s32 %i3, %i3, 127;\n\
         \x20   and.b32 %ru0, %i0, 0xff;\n\
         \x20   and.b32 %r9, %i1, 0xff; shl.b32 %r9, %r9,  8; or.b32 %ru0, %ru0, %r9;\n\
         \x20   and.b32 %r9, %i2, 0xff; shl.b32 %r9, %r9, 16; or.b32 %ru0, %ru0, %r9;\n\
         \x20   and.b32 %r9, %i3, 0xff; shl.b32 %r9, %r9, 24; or.b32 %ru0, %ru0, %r9;\n\
         \x20   st.global.u32 [%rd7 + 128], %ru0;\n\
         \x20   setp.ne.u64 %p4, %rd1, 0; setp.lt.u32 %p5, %r4, %r1; and.pred %p4, %p4, %p5;\n\
         \x20   @!%p4 bra L_W2PDS8_EXIT;\n\
         \x20   mul.lo.u32 %r10, %r5, %r1; add.u32 %r10, %r10, %r4;\n\
         \x20   cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8;\n\
         \x20   ld.global.f32 %f0, [%rd8];\n\
         \x20   mul.f32 %f0, %f0, %finv_hc;\n\
         \x20   mul.f32 %ft, %f0, 0fBFB8AA3B; ex2.approx.f32 %fe, %ft; add.f32 %fe, %fe, 1.0; rcp.approx.f32 %fr, %fe;\n\
         \x20   add.f32 %fr, %fr, %fr;\n\
         \x20   st.global.f32 [%rd8], %fr;\n\
         L_W2PDS8_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// 3. `sm120_w2_nvfp4_hc_down_inj_zstc_bm16_bn16_sk8_f32`
/// Grid: `(N/16 + (N_inj>0), ceil(M/16), 8)`, Block: `(128, 1, 1)`, SMEM: `16 KiB` (zero-spill!).
fn emit_hc_down_bm16_bn16_sk8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 3. sm120_w2_nvfp4_hc_down_inj_zstc_bm16_bn16_sk8_f32 (zero-spill 0-ULP BM=16)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_down_inj_zstc_bm16_bn16_sk8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<12>, %p_inj, %p_ld<2>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_x8, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1;\n\
             .reg .f32  %fa<8>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCD16_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 16;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             // 0-bank-conflict SMEM s_x setup (2 tiles x 8 rows x 512 f16/bf16 = 16384 B)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld0, %r34, %r24;\n\
             add.u32 %r36, %r34, 8; setp.lt.u32 %p_ld1, %r36, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             shl.b32 %r36, %r12, 5; cvt.u64.u32 %rd_x8, %r36;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
    for i in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    @%p_inj bra L_W2HCD16_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         L_W2HCD16_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCD16_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd7, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.cs.b16 %hsa, [%rd21];\n\
             @%p10 ld.global.cs.b16 %hsb, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for t in 0..2usize {
        if t > 0 {
            out.push_str("    add.u64 %rd24, %rd24, %rd_x8;\n");
        }
        let tile_off = t * 8192;
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = tile_off + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{t} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{t} cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{t} cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             // @E4M3X2_F16X2 %hsb %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for t in 0..2usize {
            let toff = t * 8192;
            let b = t * 4;
            let _ = writeln!(
                out,
                "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {toff}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCD16_NV_KB;\n\
         L_W2HCD16_INJ_SETUP:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
             setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_W2HCD16_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCD16_RED;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for t in 0..2usize {
        if t > 0 {
            out.push_str("    add.u64 %rd24, %rd24, %rd_x8;\n");
        }
        let tile_off = t * 8192;
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = tile_off + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{t} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{t} cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{t} cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    out.push_str("    bar.sync 0;\n");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for t in 0..2usize {
            let toff = t * 8192;
            let b = t * 4;
            let _ = writeln!(
                out,
                "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {toff}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for t in 0..2usize {
            let toff = t * 8192;
            let b = t * 4;
            let _ = writeln!(
                out,
                "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {toff}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCD16_BF_KB;\n\
         L_W2HCD16_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fa4, %fa5, %fa6, %fa7};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_W2HCD16_EXIT;\n\
             shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r28, %r1, 3; shl.b32 %r39, %r4, 1; add.u32 %r28, %r28, %r39;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2HCD16_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r38, %r28, 1;\n\
             setp.lt.u32 %p4, %r38, %r24;\n\
             @%p4 add.u32 %r29, %r6, %r38;\n\
             @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             @%p4 cvt.u64.u32 %rd12, %r7;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 3;\n\
             @%p4 cvt.u64.u32 %rd12, %r31;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 2;\n\
             @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             and.pred %p5, %p4, %p9;\n\
             @%p5 st.global.f32 [%rd11], %fa1;\n\
             @%p_inj bra L_W2HCD16_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa2;\n\
             @!%p4 bra L_W2HCD16_EXIT;\n\
             add.u32 %r29, %r6, %r38;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa3;\n\
         L_W2HCD16_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 4. `sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm{8,16}_bn16_qout_f32`
/// Grid: `(ceil(H/16), ceil(M/BM), 1)`, Block: `(128, 1, 1)`. Zero-spill!
fn emit_hc_up_from_sk8_bn16_qout(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 16 { 4 } else { 3 };
    let sd_bytes = tiles * 4096;
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // {sym} (0-ULP BN=16 BM={bm} + optional fused NVFP4-g16 qout)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_n_inj,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_d[{sd_bytes}];\n\
             .reg .pred %p<14>, %p_v0, %p_v1, %p_inv, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq;\n\
             .reg .b16  %hsa, %hsb, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<44>, %rw<8>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<28>, %rd_sd0, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fa<{acc_count}>, %fx<8>, %ft<4>, %fsc2, %fsc2_dn, %finv, %fxv, %fd0, %fd1;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             ld.param.u64 %rd23, [p_out_inj];\n\
             ld.param.u32 %r13, [p_n_inj];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd_oxq, [p_oxq];\n\
             ld.param.u64 %rd_oxs, [p_oxs];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
             mov.u32 %r0, %tid.x;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
             setp.ne.u64 %p_out, %rd4, 0;\n\
             add.u32 %r25, %r13, 256;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 5;\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             shr.u32 %r15, %r0, 1; and.b32 %r16, %r0, 1; shl.b32 %r16, %r16, 2;\n\
             mov.u64 %rd6, s_d;"
    );
    for r in 0..bm {
        let t = r / 8;
        let rl = r & 7;
        let row_off = t * 4096 + rl * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; mov.b32 %mb0, 0;\n\
             \x20   @!%p1 bra L_{lbl}_SD_{r};\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %ft0;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 + 32];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 48];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd1, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd1, %fd1, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft1, %fd1, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft1, %ft1;\n\
             \x20   @%p_inv add.rn.f32 %ft1, %ft1, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft1, %ft1;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %ft1;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fd1, %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24;\n\
             L_{lbl}_SD_{r}:\n\
             \x20   xor.b32 %r17, %r15, {rl}; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r16; add.u32 %r17, %r17, {row_off};\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.b32 [%rd7], %mb0;"
        );
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r14, %ctaid.x;\n\
         \x20   setp.eq.u32 %p5, %r14, 0; setp.lt.u32 %p6, %r0, %r13; and.pred %p5, %p5, %p6;\n\
         \x20   @!%p5 bra L_{lbl}_NOINJ;\n\
         \x20   mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r0;\n\
         \x20   cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
         \x20   mul.lo.u32 %r14, %r6, %r13; add.u32 %r14, %r14, %r0;\n\
         \x20   cvt.u64.u32 %rd7, %r14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd23, %rd7;\n\
         \x20   cvt.u64.u32 %rd25, %r13; shl.b64 %rd25, %rd25, 2;"
    );
    for r in 0..bm {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; @!%p1 bra L_{lbl}_NOINJ;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fd0, %ft0, %ft0;\n\
             \x20   st.global.f32 [%rd7], %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24; add.u64 %rd7, %rd7, %rd25;"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_NOINJ:\n\
         \x20   bar.sync 0;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
         \x20   mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7; add.u32 %r40, %r18, 8;\n\
         \x20   shl.b32 %r19, %r4, 4;\n\
         \x20   cvt.u64.u32 %rd8,  %r18; shl.b64 %rd8,  %rd8,  7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8,  %rd1, %rd8;  add.u64 %rd8,  %rd8,  %rd9;\n\
         \x20   cvt.u64.u32 %rd_w1, %r40; shl.b64 %rd_w1, %rd_w1, 7; add.u64 %rd_w1, %rd1, %rd_w1; add.u64 %rd_w1, %rd_w1, %rd9;\n\
         \x20   shl.b32 %r20, %r4, 1;\n\
         \x20   cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
         \x20   cvt.u64.u32 %rd_s1, %r40; shl.b64 %rd_s1, %rd_s1, 4; add.u64 %rd_s1, %rd2, %rd_s1; add.u64 %rd_s1, %rd_s1, %rd9;\n\
         \x20   shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
         \x20   shl.b32 %r22, %r4, 3;"
    );
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    for ch in 0..2usize {
        let w_off = ch * 64;
        let s_off = ch * 8;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             \x20   @%p_v0 ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8 + {w_off}];\n\
             \x20   @%p_v1 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd_w1 + {w_off}];\n\
             \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             \x20   @%p_v0 ld.global.cs.b16 %hsa, [%rd10 + {s_off}];\n\
             \x20   @%p_v1 ld.global.cs.b16 %hsb, [%rd_s1 + {s_off}];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   // @E4M3X2_F16X2 %hsb %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let wb_idx = 4 + w_idx;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let wb = format!("%rw{wb_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;"
            );
            for t in 0..tiles {
                let toff = t * 4096;
                let b = t * 4;
                let _ = writeln!(
                    out,
                    "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12 + {toff}];\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}};",
                    b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
                );
            }
        }
    }
    out.push_str(
        "    shl.b32 %r25, %r11, 2;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2;\n",
    );
    for t in 0..tiles {
        let b = t * 4;
        let t_row = t * 8;
        let _ = writeln!(
            out,
            "    shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {t_row};\n\
             \x20   setp.lt.u32 %p2, %r28, %r24; and.pred %p6, %p2, %p_v0; and.pred %p7, %p2, %p_v1;\n\
             \x20   mul.rn.f32 %fa{b0}, %fa{b0}, %fsc2;\n\
             \x20   mul.rn.f32 %ft0, %fa{b0}, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   mul.rn.f32 %fa{b2}, %fa{b2}, %fsc2;\n\
             \x20   mul.rn.f32 %ft2, %fa{b2}, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa{b0}, %ft0, %fxv;\n\
             \x20   mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa{b2}, %ft2, %fxv;\n\
             \x20   add.u32 %r28, %r28, 1;\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             \x20   mul.rn.f32 %fa{b1}, %fa{b1}, %fsc2;\n\
             \x20   mul.rn.f32 %ft1, %fa{b1}, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             \x20   mul.rn.f32 %fa{b3}, %fa{b3}, %fsc2;\n\
             \x20   mul.rn.f32 %ft3, %fa{b3}, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             \x20   add.u64 %rd14, %rd14, %rd16;\n\
             \x20   mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa{b1}, %ft1, %fxv;\n\
             \x20   mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa{b3}, %ft3, %fxv;",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd18, s_d;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n",
    );
    for t in 0..tiles {
        let toff = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd19 + {toff}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p4, %r1, {tiles}; @%p4 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd20, %r26; add.u64 %rd20, %rd18, %rd20;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
         \x20   mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
         \x20   shl.b32 %r28, %r1, 3; shl.b32 %r38, %r4, 1; add.u32 %r28, %r28, %r38;\n\
         \x20   setp.lt.u32 %p2, %r28, %r24;\n\
         \x20   add.u32 %r39, %r28, 1;\n\
         \x20   setp.lt.u32 %p3, %r39, %r24;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   add.u32 %r41, %r6, %r39;\n\
         \x20   @!%p_out bra L_{lbl}_CHK_QOUT;\n\
         \x20   @!%p2 bra L_{lbl}_CHK_QOUT;\n\
         \x20   mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
         \x20   shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
         \x20   @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
         \x20   @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
         \x20   @!%p3 bra L_{lbl}_CHK_QOUT;\n\
         \x20   mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
         \x20   shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
         \x20   @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
         \x20   @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_{lbl}_CHK_QOUT:\n\
         \x20   @!%p_oxq bra L_{lbl}_EXIT;\n\
         \x20   and.pred %p_w0, %p_r30, %p2;\n\
         \x20   and.pred %p_w1, %p_r30, %p3;"
    );
    emit_bn16_row_quant_g16(out, "%fa0", "%fa2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fa1", "%fa3", "%r41", "%r5", "%r11", "%p_w1");
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// 5. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_sk4_qout_f32`
/// Grid: `(nr/16 + ish/16 + (wsc!=0), ceil(M/8), 1)`, Block: `(128, 1, 1)`. Zero-spill across all M=1..64!
fn emit_fp8_rtr_shgu_bm8_bn16_qout(out: &mut String) {
    let sym = "sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_sk4_qout_f32";
    let lbl = "W2RS8";
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 5. {sym} (zero-spill 0-ULP BN=16 BM=8 + optional fused SHGU NVFP4-g16 qout)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<14>, %pr0, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq;\n\
             .reg .b16  %hsa, %hsb, %hs<2>, %he0, %he1, %he2, %he3, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<44>, %rw<16>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<28>, %rd_w1, %rd_s1, %rd_wu1, %rd_su1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fg<4>, %fu<4>, %tb<4>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu, %fsc_a, %fsc_b;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 4;\n\
             shr.u32 %r34, %r31, 4;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_{lbl}_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_{lbl}_SHGU;\n\
             bra L_{lbl}_SCALAR;\n\
         \n\
         L_{lbl}_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 4; add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5,   %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5,   %rd5,   %rd6; add.u64 %rd5,   %rd1, %rd5;\n\
             mul.wide.u32 %rd_w1, %r8, %r12; add.u64 %rd_w1, %rd_w1, %rd6; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r7, 7; mul.wide.u32 %rd6,   %r13, %r15; shl.b64 %rd6,   %rd6,   2; add.u64 %rd6,   %rd2, %rd6;\n\
             shr.u32 %r13, %r8, 7; mul.wide.u32 %rd_s1, %r13, %r15; shl.b64 %rd_s1, %rd_s1, 2; add.u64 %rd_s1, %rd2, %rd_s1;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_{lbl}_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd21 +  0];\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd21 + 16];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd22 +  0];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd22 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;\n\
             add.u64 %rd21, %rd6, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.f32 %fsc_a, 0.0; @%p9  ld.global.nc.f32 %fsc_a, [%rd21];\n\
             mov.f32 %fsc_b, 0.0; @%p10 ld.global.nc.f32 %fsc_b, [%rd22];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;"
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let wb = 8 + sub;
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   mov.b32 {{%he2, %he3}}, %rw{wb};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2\n\
             \x20   // @E4M3X2_F16X2 %he2 %ma1\n\
             \x20   // @E4M3X2_F16X2 %he3 %ma3"
        );
        emit_f16x2_to_bf16x2(out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(out, "%ma2", "%ma2");
        emit_f16x2_to_bf16x2(out, "%ma1", "%ma1");
        emit_f16x2_to_bf16x2(out, "%ma3", "%ma3");
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};"
        );
    }
    let _ = writeln!(
        out,
        "    fma.rn.f32 %fg0, %tb0, %fsc_a, %fg0; fma.rn.f32 %fg1, %tb1, %fsc_a, %fg1;\n\
         \x20   fma.rn.f32 %fg2, %tb2, %fsc_b, %fg2; fma.rn.f32 %fg3, %tb3, %fsc_b, %fg3;\n\
         \x20   add.u32 %r25, %r25, 4; bra L_{lbl}_RKB;\n\
         L_{lbl}_RRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v4.f32 [%rd9], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         \x20   ret;\n\
         \n\
         L_{lbl}_SHGU:\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
         \x20   ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
         \x20   ld.param.u64 %rd3, [p_outsh];\n\
         \x20   ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0; setp.ne.u64 %p_out, %rd3, 0;\n\
         \x20   mov.u32 %r11, %r31;\n\
         \x20   sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 4;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   add.u64 %rd5,   %rd1,  %rd14; add.u64 %rd25,   %rd21, %rd14;\n\
         \x20   mul.wide.u32 %rd14, %r8, %r14; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   add.u64 %rd_w1, %rd1,  %rd14; add.u64 %rd_wu1, %rd21, %rd14;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   add.u64 %rd6,   %rd2,  %rd15; add.u64 %rd26,   %rd22, %rd15;\n\
         \x20   mul.wide.u32 %rd15, %r8, %r13; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   add.u64 %rd_s1, %rd2,  %rd15; add.u64 %rd_su1, %rd22, %rd15;\n\
         \x20   setp.lt.u32 %pr0, %r3, %r24;\n\
         \x20   add.u32 %r18, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
         \x20   mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
         \x20   mov.u32 %r25, %r1;\n\
         L_{lbl}_SKB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_SRED;\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
         \x20   shl.b32 %r29, %r25, 3; cvt.u64.u32 %rd19, %r29;"
    );
    for (w0_b, w1_b, s0_b, s1_b, acc_p) in [
        ("%rd5", "%rd_w1", "%rd6", "%rd_s1", "%fg"),
        ("%rd25", "%rd_wu1", "%rd26", "%rd_su1", "%fu"),
    ] {
        let _ = writeln!(
            out,
            "    add.u64 %rd14, {w0_b}, %rd20; add.u64 %rd15, {w1_b}, %rd20;\n\
             \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd14];\n\
             \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd15];\n\
             \x20   add.u64 %rd14, {s0_b}, %rd19; add.u64 %rd15, {s1_b}, %rd19;\n\
             \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             \x20   @%p9  ld.global.cs.b16 %hsa, [%rd14];\n\
             \x20   @%p10 ld.global.cs.b16 %hsb, [%rd15];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   // @E4M3X2_F16X2 %hsb %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let wb_idx = 4 + w_idx;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let wb = format!("%rw{wb_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let x_off = sub * 16;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{acc_p}0, {acc_p}1, {acc_p}2, {acc_p}3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{{acc_p}0, {acc_p}1, {acc_p}2, {acc_p}3}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, 4; bra L_{lbl}_SKB;\n\
         L_{lbl}_SRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v4.f32 [%rd9 +    0], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   st.shared.v4.f32 [%rd9 + 2048], {{%fu0, %fu1, %fu2, %fu3}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
         \x20   mul.rn.f32 %fg2, %fg2, %fsg; mul.rn.f32 %fg3, %fg3, %fsg;\n\
         \x20   add.u64 %rd10, %rd10, 2048;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
         \x20   mul.rn.f32 %fu2, %fu2, %fsu; mul.rn.f32 %fu3, %fu3, %fsu;\n\
         \x20   mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
         \x20   mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
         \x20   mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
         \x20   mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24;\n\
         \x20   add.u32 %r39, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r39, %r24;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   add.u32 %r41, %r6, %r39;\n\
         \x20   @!%p_out bra L_{lbl}_SH_QOUT;\n\
         \x20   @!%p3 bra L_{lbl}_SH_QOUT;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
         \x20   @!%p4 bra L_{lbl}_SH_QOUT;\n\
         \x20   mul.wide.u32 %rd11, %r41, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_{lbl}_SH_QOUT:\n\
         \x20   @!%p_oxq bra L_{lbl}_EXIT;\n\
         \x20   and.pred %p_w0, %p_r30, %p3;\n\
         \x20   and.pred %p_w1, %p_r30, %p4;"
    );
    emit_bn16_row_quant_g16(out, "%fg0", "%fg2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fg1", "%fg3", "%r41", "%r5", "%r11", "%p_w1");
    let _ = writeln!(
        out,
        "    ret;\n\
         \n\
         L_{lbl}_SCALAR:\n\
         \x20   ld.param.u64 %rd4, [p_wsc_bf16];\n\
         \x20   ld.param.u64 %rd5, [p_outsc];\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;"
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r18, %r0, 3;\n\
         \x20   mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_{lbl}_SCL:\n\
         \x20   setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_{lbl}_SCRED;\n\
         \x20   cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd15];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_{lbl}_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCN:\n\
         \x20   add.u32 %r18, %r18, 1024; bra L_{lbl}_SCL;\n\
         L_{lbl}_SCRED:\n\
         \x20   mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_{lbl}_SCSYNC;");
        }
        emit_warp_reduce_f32(out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.lt.u32 %p4, %r0, %r24;\n\
         \x20   @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
         \x20   add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
         \x20   st.global.f32 [%rd11], %ft0;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// 6. `sm120_w2_q4_rmsnorm_gated_sigmoid_nvfp4_boost_f32`
/// Grid: `(ceil(rows/4), 1, 1)`, Block: `(128, 1, 1)`.
fn emit_rmsnorm_gated_sigmoid_nvfp4_boost(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 6. sm120_w2_q4_rmsnorm_gated_sigmoid_nvfp4_boost_f32 (0-ULP fused GDN norm+q)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_q4_rmsnorm_gated_sigmoid_nvfp4_boost_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_z,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_rows,\n\
             .param .f32 p_eps,\n\
             .param .f32 p_boost\n\
         )\n\
         {\n\
             .reg .pred %p<6>, %p_s0, %p_nz, %pq;\n\
             .reg .b16  %he_q, %hs_q0, %hs_q1, %hu_out;\n\
             .reg .b32  %hf_q;\n\
             .reg .u32  %r<14>, %q<4>, %rsb;\n\
             .reg .u64  %rd<12>;\n\
             .reg .f32  %fx<4>, %fz<4>, %fw<4>, %f<8>, %fboost, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_z];\n\
             ld.param.u64 %rd2, [p_w_bf16];\n\
             ld.param.u64 %rd3, [p_xq];\n\
             ld.param.u64 %rd4, [p_xs];\n\
             ld.param.u32 %r0,  [p_rows];\n\
             ld.param.f32 %f7,  [p_eps];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5; and.b32 %r3, %r1, 31;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_W2RG_EXIT;\n\
             and.b32 %r10, %r3, 3; setp.eq.u32 %p_s0, %r10, 0;\n\
             shl.b32 %r5, %r4, 7; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6;\n\
             cvt.u64.u32 %rd5, %r5; shl.b64 %rd6, %rd5, 2;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7];\n\
             add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fz0, %fz1, %fz2, %fz3}, [%rd8];\n\
             mul.f32 %f3, %fx0, %fx0;\n\
             fma.rn.f32 %f3, %fx1, %fx1, %f3;\n\
             fma.rn.f32 %f3, %fx2, %fx2, %f3;\n\
             fma.rn.f32 %f3, %fx3, %fx3, %f3;\n\
             shfl.sync.bfly.b32 %f4, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;\n\
             shfl.sync.bfly.b32 %f4, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;\n\
             shfl.sync.bfly.b32 %f4, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;\n\
             shfl.sync.bfly.b32 %f4, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;\n\
             shfl.sync.bfly.b32 %f4, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;\n\
             mul.f32 %f3, %f3, 0f3C000000; add.f32 %f3, %f3, %f7; rsqrt.approx.f32 %f3, %f3;\n\
             cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.v2.u32 {%r7, %r8}, [%rd9];\n\
             shl.b32 %r9, %r7, 16; mov.b32 %fw0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fw1, %r9;\n\
             shl.b32 %r9, %r8, 16; mov.b32 %fw2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fw3, %r9;\n\
             mul.f32 %f4, %fz0, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;\n\
             mul.f32 %fx0, %fx0, %f3; mul.f32 %fx0, %fx0, %fw0; mul.f32 %fx0, %fx0, %f4;\n\
             mul.f32 %f4, %fz1, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;\n\
             mul.f32 %fx1, %fx1, %f3; mul.f32 %fx1, %fx1, %fw1; mul.f32 %fx1, %fx1, %f4;\n\
             mul.f32 %f4, %fz2, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;\n\
             mul.f32 %fx2, %fx2, %f3; mul.f32 %fx2, %fx2, %fw2; mul.f32 %fx2, %fx2, %f4;\n\
             mul.f32 %f4, %fz3, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;\n\
             mul.f32 %fx3, %fx3, %f3; mul.f32 %fx3, %fx3, %fw3; mul.f32 %fx3, %fx3, %f4;\n\
             mul.rn.f32 %fx0, %fx0, %fboost; mul.rn.f32 %fx1, %fx1, %fboost;\n\
             mul.rn.f32 %fx2, %fx2, %fboost; mul.rn.f32 %fx3, %fx3, %fboost;\n\
             abs.f32 %fmax, %fx0; abs.f32 %ftq, %fx1; max.f32 %fmax, %fmax, %ftq;\n\
             abs.f32 %ftq, %fx2; max.f32 %fmax, %fmax, %ftq;\n\
             abs.f32 %ftq, %fx3; max.f32 %fmax, %fmax, %ftq;\n\
             shfl.sync.bfly.b32 %ftq, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
             shfl.sync.bfly.b32 %ftq, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
             mul.rn.f32 %fsc_q, %fmax, 0f3E2AAAAB;\n\
             mov.f32 %fzero_q, 0.0;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he_q, %fzero_q, %fsc_q;\n\
             cvt.rn.f16x2.e4m3x2 %hf_q, %he_q;\n\
             mov.b32 {%hs_q0, %hs_q1}, %hf_q;\n\
             cvt.f32.f16 %fsq, %hs_q0;\n\
             setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             rcp.rn.f32 %finv_q, %fsq;\n\
             selp.f32 %finv_q, %finv_q, 0.0, %p_nz;\n\
             mul.rn.f32 %fx0, %fx0, %finv_q; mul.rn.f32 %fx1, %fx1, %finv_q;\n\
             mul.rn.f32 %fx2, %fx2, %finv_q; mul.rn.f32 %fx3, %fx3, %finv_q;\n",
    );
    emit_quant_e2m1_nibble(out, "%fx0", "%q0");
    emit_quant_e2m1_nibble(out, "%fx1", "%q1");
    emit_quant_e2m1_nibble(out, "%fx2", "%q2");
    emit_quant_e2m1_nibble(out, "%fx3", "%q3");
    out.push_str(
        "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
             shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
             cvt.u16.u32 %hu_out, %q0;\n\
             shr.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd3, %rd7;\n\
             st.global.u16 [%rd7], %hu_out;\n\
             cvt.u32.u16 %r11, %he_q;\n\
             shr.b64 %rd8, %rd5, 4; add.u64 %rd8, %rd4, %rd8;\n\
             @%p_s0 st.global.u8 [%rd8], %r11;\n\
         L_W2RG_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 7. `sm120_w2_bf16_ab_pair_bn1_bm8_f32`
/// Grid: `(na + nb, ceil(M / 8), 1)`, Block: `(128, 1, 1)`.
/// Launches 1 CTA per output row (96 CTAs on Qwen3.8 vs 24 in `q4_bf16_gemm_ab_pair_f32`)
/// and reads each BF16 weight row ONCE per 8 tokens (fast M=1 loop when m_rem == 1).
/// Strict 0-ULP bit-identical to `q4_bf16_gemm_ab_pair_f32` (identical k-order, FMA order,
/// warp butterfly, and 4-warp `(w0+w1)+(w2+w3)` tree reduction).
fn emit_bf16_ab_pair_bn1_bm8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 7. sm120_w2_bf16_ab_pair_bn1_bm8_f32 (0-ULP == q4_bf16_gemm_ab_pair_f32)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_bf16_ab_pair_bn1_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa,\n\
             .param .u64 p_oa,\n\
             .param .u32 p_na,\n\
             .param .u64 p_wb,\n\
             .param .u64 p_ob,\n\
             .param .u32 p_nb,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_warp[32];\n\
             .reg .pred %p<6>, %pq<8>;\n\
             .reg .u32  %r<28>;\n\
             .reg .u64  %rd<22>;\n\
             .reg .f32  %fa<8>, %fx<8>, %fw<8>, %ft;\n\
         \n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r14, [p_na];\n\
             ld.param.u32 %r15, [p_nb];\n\
         \n\
             mov.u32 %r16, %ctaid.x;\n\
             setp.lt.u32 %p0, %r16, %r14;\n\
             @%p0 bra L_W2AB_SEL_A;\n\
             sub.u32 %r17, %r16, %r14;\n\
             ld.param.u64 %rd1, [p_wb];\n\
             ld.param.u64 %rd2, [p_ob];\n\
             mov.u32 %r18, %r15;\n\
             bra L_W2AB_GO;\n\
         L_W2AB_SEL_A:\n\
             mov.u32 %r17, %r16;\n\
             ld.param.u64 %rd1, [p_wa];\n\
             ld.param.u64 %rd2, [p_oa];\n\
             mov.u32 %r18, %r14;\n\
         L_W2AB_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3;\n\
             setp.ge.u32 %p0, %r4, %r10;\n\
             @%p0 bra L_W2AB_EXIT;\n\
             sub.u32 %r6, %r10, %r4; min.u32 %r6, %r6, 8;\n\
         \n\
             mul.wide.u32 %rd3, %r17, %r12; shl.b64 %rd3, %rd3, 1; add.u64 %rd1, %rd1, %rd3;\n\
             cvt.u64.u32 %rd4, %r12; shl.b64 %rd4, %rd4, 2;\n\
             mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd10, %rd0, %rd5;\n\
         \n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
             shl.b32 %r5, %r0, 3;\n\
         \n\
             setp.eq.u32 %p1, %r6, 1;\n\
             @%p1 bra L_W2AB_M1_LOOP;\n\
         \n\
             add.u64 %rd11, %rd10, %rd4;\n\
             add.u64 %rd12, %rd11, %rd4;\n\
             add.u64 %rd13, %rd12, %rd4;\n\
             add.u64 %rd14, %rd13, %rd4;\n\
             add.u64 %rd15, %rd14, %rd4;\n\
             add.u64 %rd16, %rd15, %rd4;\n\
             add.u64 %rd17, %rd16, %rd4;\n\
             setp.gt.u32 %pq0, %r6, 0; setp.gt.u32 %pq1, %r6, 1;\n\
             setp.gt.u32 %pq2, %r6, 2; setp.gt.u32 %pq3, %r6, 3;\n\
             setp.gt.u32 %pq4, %r6, 4; setp.gt.u32 %pq5, %r6, 5;\n\
             setp.gt.u32 %pq6, %r6, 6; setp.gt.u32 %pq7, %r6, 7;\n\
         \n\
         L_W2AB_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12;\n\
             @%p0 bra L_W2AB_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd9, %rd1, %rd7;\n\
             ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             shl.b64 %rd8, %rd6, 2;\n",
    );
    for mi in 0..8usize {
        let rd_i = 10 + mi;
        let _ = write!(
            out,
            "    add.u64 %rd9, %rd{rd_i}, %rd8;\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9 +  0];\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd9 + 16];\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, %fx0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, %fx1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, %fx2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, %fx3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, %fx4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, %fx5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, %fx6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, %fx7, %fa{mi};\n"
        );
    }
    out.push_str(
        "    add.u32 %r5, %r5, 1024;\n\
             bra L_W2AB_LOOP;\n\
         \n\
         L_W2AB_M1_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12;\n\
             @%p0 bra L_W2AB_M1_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd8, %rd6, 2; add.u64 %rd9, %rd10, %rd8;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd9, %rd1, %rd7;\n\
             ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             fma.rn.f32 %fa0, %fw0, %fx0, %fa0; fma.rn.f32 %fa0, %fw1, %fx1, %fa0;\n\
             fma.rn.f32 %fa0, %fw2, %fx2, %fa0; fma.rn.f32 %fa0, %fw3, %fx3, %fa0;\n\
             fma.rn.f32 %fa0, %fw4, %fx4, %fa0; fma.rn.f32 %fa0, %fw5, %fx5, %fa0;\n\
             fma.rn.f32 %fa0, %fw6, %fx6, %fa0; fma.rn.f32 %fa0, %fw7, %fx7, %fa0;\n\
             add.u32 %r5, %r5, 1024;\n\
             bra L_W2AB_M1_LOOP;\n\
         \n\
         L_W2AB_M1_RED:\n\
             shfl.sync.bfly.b32 %ft, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 5; add.u64 %rd6, %rd6, %rd7;\n\
             @%p1 st.shared.f32 [%rd6], %fa0;\n\
             bar.sync 0;\n\
             bra L_W2AB_STORE;\n\
         \n\
         L_W2AB_RED:\n",
    );
    for mi in 0..8usize {
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft, %fa{mi}, {d}, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft;"
            );
        }
    }
    out.push_str(
        "    setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 5; add.u64 %rd6, %rd6, %rd7;\n\
             @%p1 st.shared.v4.f32 [%rd6 +  0], {%fa0, %fa1, %fa2, %fa3};\n\
             @%p1 st.shared.v4.f32 [%rd6 + 16], {%fa4, %fa5, %fa6, %fa7};\n\
             bar.sync 0;\n\
         \n\
         L_W2AB_STORE:\n\
             setp.lt.u32 %p2, %r0, %r6;\n\
             @!%p2 bra L_W2AB_EXIT;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;\n\
             ld.shared.f32 %fa0, [%rd6 +  0];\n\
             ld.shared.f32 %fa1, [%rd6 + 32];\n\
             ld.shared.f32 %fa2, [%rd6 + 64];\n\
             ld.shared.f32 %fa3, [%rd6 + 96];\n\
             add.f32 %fa0, %fa0, %fa1; add.f32 %fa2, %fa2, %fa3; add.f32 %fa0, %fa0, %fa2;\n\
             add.u32 %r7, %r4, %r0;\n\
             mad.lo.u32 %r8, %r7, %r18, %r17;\n\
             cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             st.global.f32 [%rd8], %fa0;\n\
         L_W2AB_EXIT:\n\
             ret;\n}\n\n",
    );
}

fn emit_staged_filter_vram_tiles(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 9. sm120_w2_staged_filter_vram_tiles_f32 (w2-r17 R17.1, 0-ULP exact)\n\
         // Single-CTA GPU filter: copies cnt[0..256] and compacts only tile_meta entries\n\
         // whose expert has d_exp_ptrs_vram[e] != 0 into d_vram_cnt, enabling zero-sync\n\
         // overlap of VRAM-resident MoE tiles while stream_aux downloads bucket counts.\n\
         // Grid: (1, 1, 1), Block: (256, 1, 1).\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_staged_filter_vram_tiles_f32(\n\
             .param .u64 p_src_cnt,\n\
             .param .u64 p_vram_ptrs,\n\
             .param .u64 p_dst_cnt,\n\
             .param .u32 p_max_tiles\n\
         )\n\
         {\n\
             .shared .align 16 .u8 s_hot[256];\n\
             .reg .pred %p<4>;\n\
             .reg .u32  %r<12>;\n\
             .reg .u64  %rd<10>;\n\
             ld.param.u64 %rd0, [p_src_cnt];\n\
             ld.param.u64 %rd1, [p_vram_ptrs];\n\
             ld.param.u64 %rd2, [p_dst_cnt];\n\
             ld.param.u32 %r1,  [p_max_tiles];\n\
             mov.u32 %r0, %tid.x;\n\
             cvt.u64.u32 %rd3, %r0;\n\
             shl.b64 %rd4, %rd3, 2;\n\
             add.u64 %rd5, %rd0, %rd4;\n\
             ld.global.nc.u32 %r2, [%rd5];\n\
             add.u64 %rd5, %rd2, %rd4;\n\
             st.global.u32 [%rd5], %r2;\n\
             shl.b64 %rd4, %rd3, 3;\n\
             add.u64 %rd5, %rd1, %rd4;\n\
             ld.global.nc.u64 %rd6, [%rd5];\n\
             setp.ne.u64 %p0, %rd6, 0;\n\
             selp.u32 %r3, 1, 0, %p0;\n\
             mov.u64 %rd5, s_hot;\n\
             add.u64 %rd5, %rd5, %rd3;\n\
             st.shared.u8 [%rd5], %r3;\n\
             bar.sync 0;\n\
             setp.ne.u32 %p0, %r0, 0;\n\
             @%p0 bra L_W2SF_EXIT;\n\
             ld.global.nc.u32 %r4, [%rd0 + 3072];\n\
             min.u32 %r4, %r4, %r1;\n\
             mov.u32 %r5, 0;\n\
             mov.u32 %r6, 0;\n\
             add.u64 %rd7, %rd0, 4096;\n\
             add.u64 %rd8, %rd2, 4096;\n\
         L_W2SF_LP:\n\
             setp.ge.u32 %p0, %r5, %r4;\n\
             @%p0 bra L_W2SF_DONE;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd3, %rd3, 2;\n\
             add.u64 %rd5, %rd7, %rd3;\n\
             ld.global.nc.u32 %r7, [%rd5];\n\
             shr.u32 %r8, %r7, 16;\n\
             setp.ge.u32 %p1, %r8, 256;\n\
             @%p1 bra L_W2SF_NXT;\n\
             cvt.u64.u32 %rd3, %r8;\n\
             mov.u64 %rd5, s_hot;\n\
             add.u64 %rd5, %rd5, %rd3;\n\
             ld.shared.u8 %r9, [%rd5];\n\
             setp.eq.u32 %p1, %r9, 0;\n\
             @%p1 bra L_W2SF_NXT;\n\
             cvt.u64.u32 %rd3, %r6;\n\
             shl.b64 %rd3, %rd3, 2;\n\
             add.u64 %rd5, %rd8, %rd3;\n\
             st.global.u32 [%rd5], %r7;\n\
             add.u32 %r6, %r6, 1;\n\
         L_W2SF_NXT:\n\
             add.u32 %r5, %r5, 1;\n\
             bra L_W2SF_LP;\n\
         L_W2SF_DONE:\n\
             st.global.u32 [%rd2 + 3072], %r6;\n\
         L_W2SF_EXIT:\n\
             ret;\n\
         }\n\n",
    );
}

fn emit_quant_act_tiles_nvfp4_g16_boost(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 10. sm120_w2_quant_act_tiles_nvfp4_g16_boost (w2-r17 R17.2, 0-ULP exact)\n\
         // Quantizes ONLY active tile rows referenced by d_batch_cnt into NVFP4-g16,\n\
         // bit-identical to sm120_quant_f32_to_nvfp4_g16_boost while avoiding full 35 MB\n\
         // d_act re-quantization on every staged-DMA batch.\n\
         // Grid: (ceil((I/16)/32) * 4, n_batch_tiles, 1), Block: (128, 1, 1).\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_quant_act_tiles_nvfp4_g16_boost(\n\
             .param .u64 p_act,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_boost\n\
         )\n\
         {\n\
             .reg .pred %p<4>, %p_ok, %p_s0, %p_os0, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32  %hf0;\n\
             .reg .u32  %r<24>, %q<4>, %rsb;\n\
             .reg .u64  %rd<12>;\n\
             .reg .f32  %f<4>, %fmax, %ft, %fa_q, %fsc, %fsq, %finv, %fzero, %fboost;\n\
             ld.param.u64 %rd0, [p_act];\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd2, [p_cnt];\n\
             ld.param.u64 %rd3, [p_xq];\n\
             ld.param.u64 %rd4, [p_xs];\n\
             ld.param.u32 %r10, [p_I];\n\
             ld.param.u32 %r11, [p_max_m];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd2 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2;\n\
             @%p0 bra L_W2QA_EXIT;\n\
             add.u32 %r2, %r1, 1024;\n\
             cvt.u64.u32 %rd5, %r2;\n\
             shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd5, %rd2, %rd5;\n\
             ld.global.nc.u32 %r2, [%rd5];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535;\n\
             shl.b32 %r4, %r4, 6;\n\
             cvt.u64.u32 %rd5, %r3;\n\
             shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd5, %rd2, %rd5;\n\
             ld.global.nc.u32 %r5, [%rd5];\n\
             setp.ge.u32 %p0, %r4, %r5;\n\
             @%p0 bra L_W2QA_EXIT;\n\
             sub.u32 %r6, %r5, %r4;\n\
             min.u32 %r6, %r6, 64;\n\
             mov.u32 %r7, %ctaid.x;\n\
             and.b32 %r8, %r7, 3;\n\
             shl.b32 %r8, %r8, 4;\n\
             setp.ge.u32 %p0, %r8, %r6;\n\
             @%p0 bra L_W2QA_EXIT;\n\
             add.u32 %r9, %r8, 16;\n\
             min.u32 %r9, %r9, %r6;\n\
             shr.u32 %r12, %r7, 2;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r13, %r0, 2;\n\
             and.b32 %r14, %r0, 3;\n\
             shr.u32 %r15, %r10, 4;\n\
             shl.b32 %r16, %r12, 5;\n\
             add.u32 %r16, %r16, %r13;\n\
             setp.lt.u32 %p_ok, %r16, %r15;\n\
             setp.eq.u32 %p_s0, %r14, 0;\n\
             and.pred %p_os0, %p_ok, %p_s0;\n\
             mul.wide.u32 %rd6, %r3, %r11;\n\
             cvt.u64.u32 %rd5, %r4;\n\
             add.u64 %rd6, %rd6, %rd5;\n\
             shl.b64 %rd6, %rd6, 2;\n\
             add.u64 %rd6, %rd1, %rd6;\n\
             mov.f32 %fzero, 0.0;\n\
             mov.u32 %r17, %r8;\n\
         L_W2QA_LP:\n\
             setp.ge.u32 %p0, %r17, %r9;\n\
             @%p0 bra L_W2QA_EXIT;\n\
             cvt.u64.u32 %rd5, %r17;\n\
             shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd5, %rd6, %rd5;\n\
             ld.global.nc.u32 %r18, [%rd5];\n\
             mul.wide.u32 %rd7, %r18, %r15;\n\
             cvt.u64.u32 %rd5, %r16;\n\
             add.u64 %rd7, %rd7, %rd5;\n\
             shl.b64 %rd8, %rd7, 4;\n\
             shl.b32 %r19, %r14, 2;\n\
             cvt.u64.u32 %rd5, %r19;\n\
             add.u64 %rd8, %rd8, %rd5;\n\
             shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd8, %rd0, %rd8;\n\
             mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;\n\
             @%p_ok ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];\n\
             mul.rn.f32 %f0, %f0, %fboost; mul.rn.f32 %f1, %f1, %fboost;\n\
             mul.rn.f32 %f2, %f2, %fboost; mul.rn.f32 %f3, %f3, %fboost;\n\
             abs.f32 %fmax, %f0;\n\
             abs.f32 %ft, %f1; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f2; max.f32 %fmax, %fmax, %ft;\n\
             abs.f32 %ft, %f3; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             mov.b32 {%hs0, %hs1}, %hf0;\n\
             cvt.f32.f16 %fsq, %hs0;\n\
             setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             rcp.rn.f32 %finv, %fsq;\n\
             selp.f32 %finv, %finv, 0.0, %p_nz;\n\
             mul.rn.f32 %f0, %f0, %finv; mul.rn.f32 %f1, %f1, %finv;\n\
             mul.rn.f32 %f2, %f2, %finv; mul.rn.f32 %f3, %f3, %finv;\n",
    );
    for i in 0..4 {
        emit_quant_e2m1_nibble(out, &format!("%f{i}"), &format!("%q{i}"));
    }
    out.push_str(
        "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             shl.b32 %q2, %q2, 8; or.b32 %q0, %q0, %q2;\n\
             shl.b32 %q3, %q3, 12; or.b32 %q0, %q0, %q3;\n\
             cvt.u16.u32 %hu_out, %q0;\n\
             shl.b64 %rd9, %rd7, 3;\n\
             shl.b32 %r20, %r14, 1;\n\
             cvt.u64.u32 %rd5, %r20;\n\
             add.u64 %rd9, %rd9, %rd5;\n\
             add.u64 %rd9, %rd3, %rd9;\n\
             @%p_ok st.global.u16 [%rd9], %hu_out;\n\
             add.u64 %rd10, %rd4, %rd7;\n\
             cvt.u32.u16 %r21, %he0;\n\
             @%p_os0 st.global.u8 [%rd10], %r21;\n\
             add.u32 %r17, %r17, 1;\n\
             bra L_W2QA_LP;\n\
         L_W2QA_EXIT:\n\
             ret;\n\
         }\n\n",
    );
}

/// 11. `sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_f32` (w2-r18 R18.1, 0-ULP == fast19 hc_down + reduce + silu)
/// Grid: `(N/16 + (N_inj>0?1:0), ceil(M/8), 8)`, Block: `(128, 1, 1)`.
/// Identical MMA & sk4 tree reduction to `fast19` `hc_down_inj_zstc_bm8_bn16_sk8_f32`, plus atomic arrival
/// barrier so the last arriving split-K CTA reduces `sk8` + applies `SiLU` ONCE into compact `p_out_f16`
/// (`4 KB` at M=8) + `p_out_inj`, and self-resets `p_ctr` to 0 for CUDA-Graph safety.
fn emit_hc_down_bn16_sk8_fused_f16(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 11. sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_f32 (w2-r18 R18.1, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u64 p_out_f16,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %p_inj, %p_ld, %p_inv;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<30>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<4>, %fv0, %fv1, %ft0, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCDF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_inj bra L_W2HCDF_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         L_W2HCDF_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCDF_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd7, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.cs.b16 %hsa, [%rd21];\n\
             @%p10 ld.global.cs.b16 %hsb, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         // @E4M3X2_F16X2 %hsa %sca\n\
         // @E4M3X2_F16X2 %hsb %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCDF_NV_KB;\n\
         L_W2HCDF_INJ_SETUP:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
             setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_W2HCDF_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCDF_RED;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCDF_BF_KB;\n\
         L_W2HCDF_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fa0, %fa1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2HCDF_SYNC;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n\
             ld.shared.v2.f32 {%fa0, %fa1}, [%rd10 +   0];\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd10 + 256];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd10 + 512];\n\
             ld.shared.v2.f32 {%fx2, %fx3}, [%rd10 + 768];\n\
             add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2HCDF_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r38, %r28, 1;\n\
             setp.lt.u32 %p4, %r38, %r24;\n\
             @%p4 add.u32 %r29, %r6, %r38;\n\
             @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             @%p4 cvt.u64.u32 %rd12, %r7;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 3;\n\
             @%p4 cvt.u64.u32 %rd12, %r31;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 2;\n\
             @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             and.pred %p5, %p4, %p9;\n\
             @%p5 st.global.f32 [%rd11], %fa1;\n\
             @%p_inj bra L_W2HCDF_W0DONE;\n\
             add.u64 %rd13, %rd10, 1024;\n\
             ld.shared.v2.f32 {%fa2, %fa3}, [%rd13 +   0];\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd13 + 256];\n\
             add.rn.f32 %fa2, %fa2, %fx0; add.rn.f32 %fa3, %fa3, %fx1;\n\
             ld.shared.v2.f32 {%fx0, %fx1}, [%rd13 + 512];\n\
             ld.shared.v2.f32 {%fx2, %fx3}, [%rd13 + 768];\n\
             add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             add.rn.f32 %fa2, %fa2, %fx0; add.rn.f32 %fa3, %fa3, %fx1;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa2;\n\
             @!%p4 bra L_W2HCDF_W0DONE;\n\
             add.u32 %r29, %r6, %r38;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa3;\n\
         L_W2HCDF_W0DONE:\n\
             membar.gl;\n\
         L_W2HCDF_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_W2HCDF_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_W2HCDF_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 7; @%p6 bra L_W2HCDF_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_W2HCDF_RINJ;\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             shl.b32 %r43, %r39, 4; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24; setp.lt.u32 %p3, %r43, %r11; and.pred %p2, %p2, %p3;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_W2HCDF_PACK;\n\
             add.u32 %r44, %r6, %r41;\n\
             mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, %r43;\n\
             cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         L_W2HCDF_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r44, %r42, 1; setp.ne.u32 %p3, %r44, 0; @%p3 bra L_W2HCDF_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r44, %r38, 12; shl.b32 %r45, %r41, 9; add.u32 %r44, %r44, %r45;\n\
             shl.b32 %r45, %r43, 1; add.u32 %r44, %r44, %r45;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r44; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_W2HCDF_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_W2HCDF_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_W2HCDF_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_W2HCDF_EXIT;\n\
             add.u32 %r44, %r6, %r41;\n\
             mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, 256; add.u32 %r45, %r45, %r42;\n\
             cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %finv;\n\
             mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fv0, %ft0, %ft0;\n\
             ld.param.u64 %rd15, [p_out_inj];\n\
             mul.lo.u32 %r45, %r44, %r30; add.u32 %r45, %r45, %r42;\n\
             cvt.u64.u32 %rd16, %r45; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.f32 [%rd15], %fv0;\n\
         L_W2HCDF_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 12. `sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm8_qout_f32` (w2-r18 R18.1, 0-ULP == fast19 hc_up + qout)
/// Grid: `(H/16, ceil(M/8), 1)`, Block: `(128, 1, 1)`.
/// Eliminates 256x redundant sk8 reduction + SiLU in `fast19`: cooperatively loads compact `4 KB` `p_in_f16`
/// (2 `v4.b32`/thread) while pre-hoisting all `rw0..15` + `hsa0/1, hsb0/1` weight loads before `bar.sync 0`,
/// with optional fused `NVFP4-g16` (`boost=4.0`) epilogue across all `M=1..64`.
fn emit_hc_up_from_f16_bn16_bm8_qout(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 12. sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm8_qout_f32 (w2-r18 R18.1)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm8_qout_f32(\n\
             .param .u64 p_in_f16,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .reg .pred %p<12>, %p_v0, %p_v1, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<44>, %rw<16>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fsc2, %fxv;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd_oxq, [p_oxq];\n\
             ld.param.u64 %rd_oxs, [p_oxs];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCUF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
             setp.ne.u64 %p_out, %rd4, 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7; add.u32 %r40, %r18, 8;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8,   %r18; shl.b64 %rd8,   %rd8,   7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8,   %rd1, %rd8;   add.u64 %rd8,   %rd8,   %rd9;\n\
             cvt.u64.u32 %rd_w1, %r40; shl.b64 %rd_w1, %rd_w1, 7; add.u64 %rd_w1, %rd1, %rd_w1; add.u64 %rd_w1, %rd_w1, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10,  %r18; shl.b64 %rd10,  %rd10,  4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10,  %rd2, %rd10;  add.u64 %rd10,  %rd10,  %rd9;\n\
             cvt.u64.u32 %rd_s1, %r40; shl.b64 %rd_s1, %rd_s1, 4; add.u64 %rd_s1, %rd2, %rd_s1; add.u64 %rd_s1, %rd_s1, %rd9;\n\
             // Pre-hoist ALL ch=0 & ch=1 weight + scale loads before s_d load & bar.sync 0!\n\
             mov.u32 %rw0,  0; mov.u32 %rw1,  0; mov.u32 %rw2,  0; mov.u32 %rw3,  0;\n\
             mov.u32 %rw4,  0; mov.u32 %rw5,  0; mov.u32 %rw6,  0; mov.u32 %rw7,  0;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd8   +  0];\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd8   + 64];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd_w1 +  0];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd_w1 + 64];\n\
             @%p_v0 ld.global.cs.b16 %hsa0, [%rd10  + 0];\n\
             @%p_v0 ld.global.cs.b16 %hsa1, [%rd10  + 8];\n\
             @%p_v1 ld.global.cs.b16 %hsb0, [%rd_s1 + 0];\n\
             @%p_v1 ld.global.cs.b16 %hsb1, [%rd_s1 + 8];\n\
             // Cooperative 128-thread load of compact 4 KB s_d (2 x v4.b32/thread, XOR swizzled)\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shl.b32 %r16, %r13, 12; shl.b32 %r23, %r14, 9; add.u32 %r16, %r16, %r23;\n\
             shl.b32 %r17, %r15, 5; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d;\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 +  0];\n\
             shl.b32 %r16, %r15, 2;\n\
             xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 16];\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             bar.sync 0;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let hsb = if ch == 0 { "%hsb0" } else { "%hsb1" };
        let wa_base = ch * 4;
        let wb_base = 8 + ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r25, %r11, 2;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p6, %p2, %p_v0; and.pred %p7, %p2, %p_v1;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa0, %ft0, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa2, %ft2, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa3, %ft3, %fxv;\n\
             bar.sync 0;\n\
             mov.u64 %rd18, s_d;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_W2HCUF_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             add.u32 %r39, %r28, 1;\n\
             setp.lt.u32 %p3, %r39, %r24;\n\
             add.u32 %r29, %r6, %r28;\n\
             add.u32 %r41, %r6, %r39;\n\
             @!%p_out bra L_W2HCUF_CHK_QOUT;\n\
             @!%p2 bra L_W2HCUF_CHK_QOUT;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             @!%p3 bra L_W2HCUF_CHK_QOUT;\n\
             mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_W2HCUF_CHK_QOUT:\n\
             @!%p_oxq bra L_W2HCUF_EXIT;\n\
             and.pred %p_w0, %p_r30, %p2;\n\
             and.pred %p_w1, %p_r30, %p3;\n",
    );
    emit_bn16_row_quant_g16(out, "%fa0", "%fa2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fa1", "%fa3", "%r41", "%r5", "%r11", "%p_w1");
    out.push_str("L_W2HCUF_EXIT:\n    ret;\n}\n\n");
}

/// 12b. `sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm16_qout_f32` (w2-r29 R29.4b, strict 0-ULP == bm8)
/// Grid: `(H/16, ceil(M/16), 1)`, Block: `(128, 1, 1)`.
/// Pre-hoists `%rw0..15` + scales ONCE across 16 rows (2x less weight traffic & 2x fewer dequants at M=16..64!).
fn emit_hc_up_from_f16_bn16_bm16_qout(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 12b. sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm16_qout_f32 (w2-r29 R29.4b)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm16_qout_f32(\n\
             .param .u64 p_in_f16,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[8192];\n\
             .reg .pred %p<14>, %p_v0, %p_v1, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq, %p_h1;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<46>, %rw<16>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %ft<4>, %fsc2, %fxv;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd_oxq, [p_oxq];\n\
             ld.param.u64 %rd_oxs, [p_oxs];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCUF16_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 16;\n\
             setp.gt.u32 %p_h1, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
             setp.ne.u64 %p_out, %rd4, 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7; add.u32 %r40, %r18, 8;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8,   %r18; shl.b64 %rd8,   %rd8,   7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8,   %rd1, %rd8;   add.u64 %rd8,   %rd8,   %rd9;\n\
             cvt.u64.u32 %rd_w1, %r40; shl.b64 %rd_w1, %rd_w1, 7; add.u64 %rd_w1, %rd1, %rd_w1; add.u64 %rd_w1, %rd_w1, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10,  %r18; shl.b64 %rd10,  %rd10,  4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10,  %rd2, %rd10;  add.u64 %rd10,  %rd10,  %rd9;\n\
             cvt.u64.u32 %rd_s1, %r40; shl.b64 %rd_s1, %rd_s1, 4; add.u64 %rd_s1, %rd2, %rd_s1; add.u64 %rd_s1, %rd_s1, %rd9;\n\
             mov.u32 %rw0,  0; mov.u32 %rw1,  0; mov.u32 %rw2,  0; mov.u32 %rw3,  0;\n\
             mov.u32 %rw4,  0; mov.u32 %rw5,  0; mov.u32 %rw6,  0; mov.u32 %rw7,  0;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd8   +  0];\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd8   + 64];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd_w1 +  0];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd_w1 + 64];\n\
             @%p_v0 ld.global.cs.b16 %hsa0, [%rd10  + 0];\n\
             @%p_v0 ld.global.cs.b16 %hsa1, [%rd10  + 8];\n\
             @%p_v1 ld.global.cs.b16 %hsb0, [%rd_s1 + 0];\n\
             @%p_v1 ld.global.cs.b16 %hsb1, [%rd_s1 + 8];\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shl.b32 %r16, %r13, 13; shl.b32 %r23, %r14, 9; add.u32 %r16, %r16, %r23;\n\
             shl.b32 %r17, %r15, 5; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d;\n\
             setp.lt.u32 %p10, %r14, %r24;\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             @%p10 ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 +  0];\n\
             shl.b32 %r16, %r15, 2;\n\
             xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             @%p10 ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 16];\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7], {%mb2, %mb3};\n\
             @!%p_h1 bra L_W2HCUF16_SYNC;\n\
             add.u32 %r42, %r14, 8; setp.lt.u32 %p11, %r42, %r24;\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             @%p11 ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 4096];\n\
             shl.b32 %r16, %r15, 2;\n\
             xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + 4096], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + 4096], {%mb2, %mb3};\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             @%p11 ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5 + 4112];\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + 4096], {%mb0, %mb1};\n\
             add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + 4096], {%mb2, %mb3};\n\
         L_W2HCUF16_SYNC:\n\
             bar.sync 0;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n",
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let hsb = if ch == 0 { "%hsb0" } else { "%hsb1" };
        let wa_base = ch * 4;
        let wb_base = 8 + ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12 + 0];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};\n\
                 \x20   @%p_h1 ld.shared.v2.b32 {{%mb2, %mb3}}, [%rd12 + 4096];\n\
                 \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fb0, %fb1, %fb2, %fb3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r25, %r11, 2;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p6, %p2, %p_v0; and.pred %p7, %p2, %p_v1;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa0, %ft0, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa2, %ft2, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fa3, %ft3, %fxv;\n\
             @!%p_h1 bra L_W2HCUF16_RED;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, 8;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p6, %p2, %p_v0; and.pred %p7, %p2, %p_v1;\n\
             mul.rn.f32 %fb0, %fb0, %fsc2;\n\
             mul.rn.f32 %ft0, %fb0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fb2, %fb2, %fsc2;\n\
             mul.rn.f32 %ft2, %fb2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fb0, %ft0, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fb2, %ft2, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             mul.rn.f32 %fb1, %fb1, %fsc2;\n\
             mul.rn.f32 %ft1, %fb1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fb3, %fb3, %fsc2;\n\
             mul.rn.f32 %ft3, %fb3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 %fb1, %ft1, %fxv;\n\
             mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 %fb3, %ft3, %fxv;\n\
         L_W2HCUF16_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd18, s_d;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             @%p_h1 st.shared.v4.f32 [%rd19 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_W2HCUF16_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             add.u32 %r39, %r28, 1;\n\
             setp.lt.u32 %p3, %r39, %r24;\n\
             add.u32 %r29, %r6, %r28;\n\
             add.u32 %r41, %r6, %r39;\n\
             @!%p_out bra L_W2HCUF16_CHK_Q0;\n\
             @!%p2 bra L_W2HCUF16_CHK_Q0;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             @!%p3 bra L_W2HCUF16_CHK_Q0;\n\
             mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_W2HCUF16_CHK_Q0:\n\
             @!%p_oxq bra L_W2HCUF16_H1;\n\
             and.pred %p_w0, %p_r30, %p2;\n\
             and.pred %p_w1, %p_r30, %p3;\n",
    );
    emit_bn16_row_quant_g16(out, "%fa0", "%fa2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fa1", "%fa3", "%r41", "%r5", "%r11", "%p_w1");
    out.push_str(
        "L_W2HCUF16_H1:\n\
             @!%p_h1 bra L_W2HCUF16_EXIT;\n\
             add.u64 %rd20, %rd20, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd20", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "    mul.rn.f32 %fb0, %fb0, 0.25; mul.rn.f32 %fb1, %fb1, 0.25;\n\
             mul.rn.f32 %fb2, %fb2, 0.25; mul.rn.f32 %fb3, %fb3, 0.25;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, 8;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             add.u32 %r39, %r28, 1;\n\
             setp.lt.u32 %p3, %r39, %r24;\n\
             add.u32 %r29, %r6, %r28;\n\
             add.u32 %r41, %r6, %r39;\n\
             @!%p_out bra L_W2HCUF16_CHK_Q1;\n\
             @!%p2 bra L_W2HCUF16_CHK_Q1;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fb0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fb2;\n\
             @!%p3 bra L_W2HCUF16_CHK_Q1;\n\
             mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fb1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fb3;\n\
         L_W2HCUF16_CHK_Q1:\n\
             @!%p_oxq bra L_W2HCUF16_EXIT;\n\
             and.pred %p_w0, %p_r30, %p2;\n\
             and.pred %p_w1, %p_r30, %p3;\n",
    );
    emit_bn16_row_quant_g16(out, "%fb0", "%fb2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fb1", "%fb3", "%r41", "%r5", "%r11", "%p_w1");
    out.push_str("L_W2HCUF16_EXIT:\n    ret;\n}\n\n");
}

/// 13. `sm120_w2_bf16_ab_pair_bn4_bm8_f32` (w2-r24 R24.3, 0-ULP == q4_bf16_gemm_ab_pair_f32)
/// Grid: `((na + nb) / 4, ceil(M / 8), 1)`, Block: `(128, 1, 1)`.
/// Coalesced SMEM X load + BN=4 W reuse + `.L2::256B` across ALL `M = 1..64` (16x less X traffic at B=8/32/64!).
fn emit_bf16_ab_pair_bn4_bm8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 13. sm120_w2_bf16_ab_pair_bn4_bm8_f32 (w2-r24, 0-ULP == q4_bf16_gemm_ab_pair)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_bf16_ab_pair_bn4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_x[8192];\n\
             .reg .pred %p<6>, %pq<8>;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<22>;\n\
             .reg .f32 %fa0_<8>, %fa1_<8>, %fa2_<8>, %fa3_<8>;\n\
             .reg .f32 %fw<8>, %fx<8>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_na];\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3;\n\
             setp.ge.u32 %p0, %r4, %r10;\n\
             @%p0 bra L_W2BP4_EXIT;\n\
             sub.u32 %r8, %r10, %r4; min.u32 %r8, %r8, 8;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2;\n\
             setp.lt.u32 %p0, %r3, %r13;\n\
             @%p0 bra L_W2BP4_A;\n\
             sub.u32 %r3, %r3, %r13;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; ld.param.u32 %r11, [p_nb];\n\
             bra L_W2BP4_SEL;\n\
         L_W2BP4_A:\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r11, %r13;\n\
         L_W2BP4_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 1;\n\
             mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;\n\
             cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd18, %r4, %r12; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd0, %rd18;\n\
             mov.u64 %rd15, s_x;\n\
             shl.b32 %r6, %r0, 4; cvt.u64.u32 %rd16, %r6; add.u64 %rd16, %rd15, %rd16;\n\
             shl.b32 %r7, %r0, 5; cvt.u64.u32 %rd17, %r7; add.u64 %rd17, %rd15, %rd17;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %pq{mi}, {mi}, %r8;\n\
             \x20   mov.f32 %fa0_{mi}, 0.0; mov.f32 %fa1_{mi}, 0.0; mov.f32 %fa2_{mi}, 0.0; mov.f32 %fa3_{mi}, 0.0;"
        );
    }
    out.push_str(
        "    mov.u32 %r15, 0;\n\
         L_W2BP4_KLOOP:\n\
             setp.ge.u32 %p0, %r15, %r12;\n\
             @%p0 bra L_W2BP4_RED;\n\
             shl.b32 %r16, %r0, 2; add.u32 %r16, %r15, %r16;\n\
             add.u32 %r17, %r16, 512;\n\
             setp.lt.u32 %p2, %r16, %r12;\n\
             setp.lt.u32 %p3, %r17, %r12;\n\
             cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd18, %rd8;\n",
    );
    for mi in 0..8usize {
        let sm_off0 = mi * 4096;
        let sm_off1 = sm_off0 + 2048;
        let _ = writeln!(
            out,
            "    and.pred %p4, %pq{mi}, %p2;\n\
             \x20   and.pred %p5, %pq{mi}, %p3;\n\
             \x20   @%p4 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd8];\n\
             \x20   @%p5 ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd8 + 2048];\n\
             \x20   @%p4 st.shared.v4.f32 [%rd16 + {sm_off0}], {{%fx0, %fx1, %fx2, %fx3}};\n\
             \x20   @%p5 st.shared.v4.f32 [%rd16 + {sm_off1}], {{%fx4, %fx5, %fx6, %fx7}};"
        );
        if mi < 7 {
            out.push_str("    add.u64 %rd8, %rd8, %rd14;\n");
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r5, %r0, 3; add.u32 %r5, %r15, %r5;\n\
             setp.lt.u32 %p1, %r5, %r12;\n\
             @!%p1 bra L_W2BP4_KNEXT;\n\
             cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 1; add.u64 %rd7, %rd4, %rd6;\n",
    );
    for row in 0..4usize {
        out.push_str(
            "    ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];\n\
                 shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
                 shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
                 shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
                 shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n",
        );
        for mi in 0..8usize {
            let so0 = mi * 4096;
            let so1 = so0 + 16;
            let _ = writeln!(
                out,
                "    @%pq{mi} ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 + {so0}];\n\
                 \x20   @%pq{mi} ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + {so1}];\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw0, %fx0, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw1, %fx1, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw2, %fx2, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw3, %fx3, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw4, %fx4, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw5, %fx5, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw6, %fx6, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw7, %fx7, %fa{row}_{mi};"
            );
        }
        if row < 3 {
            out.push_str("    add.u64 %rd7, %rd7, %rd13;\n");
        }
    }
    out.push_str(
        "L_W2BP4_KNEXT:\n\
             bar.sync 0;\n\
             add.u32 %r15, %r15, 1024;\n\
             bra L_W2BP4_KLOOP;\n\
         L_W2BP4_RED:\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd15, %rd10;\n",
    );
    for row in 0..4usize {
        for mi in 0..8usize {
            let off = (row * 8 + mi) * 16;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fa{row}_{mi}, 16, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  8, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  4, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  2, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  1, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   @%p1 st.shared.f32 [%rd9 + {off}], %fa{row}_{mi};"
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, 32;\n\
             @%p2 bra L_W2BP4_EXIT;\n\
             shr.u32 %r25, %r0, 3;\n\
             and.b32 %r26, %r0, 7;\n\
             setp.ge.u32 %p3, %r26, %r8;\n\
             @%p3 bra L_W2BP4_EXIT;\n\
             cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 4; add.u64 %rd9, %rd15, %rd10;\n\
             ld.shared.f32 %ft0, [%rd9 +  0]; ld.shared.f32 %ft1, [%rd9 +  4];\n\
             ld.shared.f32 %ft2, [%rd9 +  8]; ld.shared.f32 %ft3, [%rd9 + 12];\n\
             add.f32 %ft0, %ft0, %ft1; add.f32 %ft2, %ft2, %ft3; add.f32 %ft0, %ft0, %ft2;\n\
             add.u32 %r27, %r3, %r25;\n\
             add.u32 %r28, %r4, %r26;\n\
             mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r27; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_W2BP4_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 14. `sm120_w2_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32` (w2-r24 R24.4, 0-ULP == fast19)
/// Streaming `.cs.L2::256B` NVFP4 weight loads for `M=1..15` `Qwen4` decode.
fn emit_hc_down_bm8_bn16_sk8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 14. sm120_w2_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32 (w2-r24 .cs.L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_down_inj_zstc_bm8_bn16_sk8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1;\n\
             .reg .f32  %fa<4>, %fx<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCD8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_inj bra L_W2HCD8_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         L_W2HCD8_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCD8_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd7, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.cs.b16 %hsa, [%rd21];\n\
             @%p10 ld.global.cs.b16 %hsb, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         // @E4M3X2_F16X2 %hsa %sca\n\
         // @E4M3X2_F16X2 %hsb %scb\n\
         prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCD8_NV_KB;\n\
         L_W2HCD8_INJ_SETUP:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
             setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_W2HCD8_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_W2HCD8_RED;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_W2HCD8_BF_KB;\n\
         L_W2HCD8_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fa0, %fa1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2HCD8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2HCD8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r38, %r28, 1;\n\
             setp.lt.u32 %p4, %r38, %r24;\n\
             @%p4 add.u32 %r29, %r6, %r38;\n\
             @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             @%p4 cvt.u64.u32 %rd12, %r7;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 3;\n\
             @%p4 cvt.u64.u32 %rd12, %r31;\n\
             @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             @%p4 shl.b64 %rd11, %rd11, 2;\n\
             @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             and.pred %p5, %p4, %p9;\n\
             @%p5 st.global.f32 [%rd11], %fa1;\n\
             @%p_inj bra L_W2HCD8_EXIT;\n\
             add.u64 %rd13, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd13", "%fa2", "%fa3");
    out.push_str(
        "    add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa2;\n\
             @!%p4 bra L_W2HCD8_EXIT;\n\
             add.u32 %r29, %r6, %r38;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p10 st.global.f32 [%rd11], %fa3;\n\
         L_W2HCD8_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 15. `sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn8_f32` (w2-r24 R24.4, 0-ULP == fast19)
/// Streaming `.cs.L2::256B` NVFP4 weight loads at `BN=8` (256 CTAs) for `M=1..15` `Qwen4` decode.
fn emit_hc_up_from_sk8_bm8_bn8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 15. sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn8_f32 (w2-r24)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn8_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_n_inj,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .shared .align 16 .b8 s_mix[1024];\n\
             .reg .pred %p<12>, %p_v, %p_inv;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<38>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %fsc2_dn, %finv, %fxv, %fd0, %fd1;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             ld.param.u64 %rd23, [p_out_inj];\n\
             ld.param.u32 %r13, [p_n_inj];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCU8N8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             add.u32 %r25, %r13, 256;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 5;\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             shr.u32 %r15, %r0, 1; and.b32 %r16, %r0, 1; shl.b32 %r16, %r16, 2;\n\
             mov.u64 %rd6, s_d;\n",
    );
    for r in 0..8usize {
        let row_off = r * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; mov.b32 %mb0, 0;\n\
             \x20   @!%p1 bra L_W2HCU8N8_SD_{r};\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %ft0;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 + 32];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 48];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd1, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd1, %fd1, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft1, %fd1, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft1, %ft1;\n\
             \x20   @%p_inv add.rn.f32 %ft1, %ft1, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft1, %ft1;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %ft1;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fd1, %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24;\n\
             L_W2HCU8N8_SD_{r}:\n\
             \x20   xor.b32 %r17, %r15, {r}; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r16; add.u32 %r17, %r17, {row_off};\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.b32 [%rd7], %mb0;"
        );
    }
    out.push_str(
        "    mov.u32 %r14, %ctaid.x;\n\
             setp.eq.u32 %p5, %r14, 0; setp.lt.u32 %p6, %r0, %r13; and.pred %p5, %p5, %p6;\n\
             @!%p5 bra L_W2HCU8N8_NOINJ;\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             mul.lo.u32 %r14, %r6, %r13; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd7, %r14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd23, %rd7;\n\
             cvt.u64.u32 %rd25, %r13; shl.b64 %rd25, %rd25, 2;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; @!%p1 bra L_W2HCU8N8_NOINJ;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fd0, %ft0, %ft0;\n\
             \x20   st.global.f32 [%rd7], %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24; add.u64 %rd7, %rd7, %rd25;"
        );
    }
    out.push_str(
        "L_W2HCU8N8_NOINJ:\n\
             bar.sync 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p_v, %r7, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let w_off = ch * 64;
        let s_off = ch * 8;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   @%p_v ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8 + {w_off}];\n\
             \x20   mov.b16 %hsa, 0;\n\
             \x20   @%p_v ld.global.cs.b16 %hsa, [%rd10 + {s_off}];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p2, %p2, %p_v;\n\
             shl.b32 %r25, %r11, 2;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p2 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p3, %p3, %p_v;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p3 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v2.f32 [%rd19], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_W2HCU8N8_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd20", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_W2HCU8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2HCU8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa1;\n\
         L_W2HCU8N8_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 16. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32` (w2-r24 R24.4, 0-ULP == fast14)
/// Streaming `.cs.L2::256B` FP8 router + NVFP4 SHGU weight loads at `BN=8` (97 CTAs) for `M=1..15`.
fn emit_fp8_rtr_shgu_bm8_bn8(out: &mut String) {
    let emit_substeps = |o: &mut String, acc: &str| {
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let x_off = sub * 16;
            let _ = writeln!(
                o,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;"
            );
            if is_hi {
                let _ = writeln!(
                    o,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
                );
            } else {
                let _ = writeln!(
                    o,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
                );
            }
        }
    };
    out.push_str(
        "// ============================================================================\n\
         // 16. sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32 (w2-r24 .cs.L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %hsa, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %tb<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsg, %fsu, %fsc_b;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2RS8N8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 3;\n\
             shr.u32 %r34, %r31, 3;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_W2RS8N8_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_W2RS8N8_SHGU;\n\
             bra L_W2RS8N8_SCALAR;\n\
         \n\
         L_W2RS8N8_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_W2RS8N8_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2RS8N8_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd6, %rd19;\n\
             mov.f32 %fsc_b, 0.0; @%p9 ld.global.nc.f32 %fsc_b, [%rd19];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n",
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(out, "%ma2", "%ma2");
        out.push_str(
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};\n",
        );
    }
    out.push_str(
        "    fma.rn.f32 %fg0, %tb0, %fsc_b, %fg0;\n\
             fma.rn.f32 %fg1, %tb1, %fsc_b, %fg1;\n\
             add.u32 %r25, %r25, 4; bra L_W2RS8N8_RKB;\n\
         L_W2RS8N8_RRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fg0, %fg1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2RS8N8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2RS8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_W2RS8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_W2RS8N8_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3, [p_outsh];\n\
             mov.u32 %r11, %r31;\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_W2RS8N8_SKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2RS8N8_SRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.cs.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_substeps(out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd26, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.cs.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_substeps(out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4; bra L_W2RS8N8_SKB;\n\
         L_W2RS8N8_SRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2RS8N8_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             add.u64 %rd10, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_W2RS8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_W2RS8N8_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_W2RS8N8_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16];\n\
             ld.param.u64 %rd5, [p_outsc];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_W2RS8N8_EXIT;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r18, %r0, 3;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2RS8N8_SCL:\n\
             setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_W2RS8N8_SCRED;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];\n\
             shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
             shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
             shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
             shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
             shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;\n",
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_W2RS8N8_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    out.push_str(
        "L_W2RS8N8_SCN:\n\
             add.u32 %r18, %r18, 1024; bra L_W2RS8N8_SCL;\n\
         L_W2RS8N8_SCRED:\n\
             mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;\n",
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_W2RS8N8_SCSYNC;");
        }
        emit_warp_reduce_f32(out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    out.push_str(
        "L_W2RS8N8_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_W2RS8N8_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_W2RS8N8_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 17. `sm120_w2_hc_combine_norm_nvfp4_inj_f32` (w2-r24 R24.4, 0-ULP == fast16)
/// Streaming `.cs.L2::256B` reads/writes on `d_h` and `d_blk` (keeping hot `d_xn` L2-allocated)
/// across all 81 HC blocks in `Qwen4` 2K prefill (`~10.4 GB` streaming HBM traffic!).
fn emit_hc_combine_norm_nvfp4_inj(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 17. sm120_w2_hc_combine_norm_nvfp4_inj_f32 (w2-r24 .cs.L2::256B, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_hc_combine_norm_nvfp4_inj_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_blk,\n\
             .param .u64 p_inj_in,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w_inj,\n\
             .param .u64 p_o_inj,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_do_combine,\n\
             .param .u32 p_has_inj\n\
         ) {\n\
             .shared .align 16 .f32 s_warp[16];\n\
             .reg .pred %p<8>, %p_nz, %p_s0, %pq;\n\
             .reg .b16 %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32 %hf0;\n\
             .reg .u32 %r<24>, %q<4>, %rsb;\n\
             .reg .u64 %rd<26>;\n\
             .reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
             .reg .f32 %fmax, %ft, %fa_q, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_blk];\n\
             ld.param.u64 %rd2, [p_inj_in];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd5, [p_xq];\n\
             ld.param.u64 %rd6, [p_xs];\n\
             ld.param.u64 %rd7, [p_w_inj];\n\
             ld.param.u64 %rd8, [p_o_inj];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r2, [p_do_combine];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r5, %ctaid.x;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5;\n\
             and.b32 %r8, %r6, 31;\n\
             and.b32 %r9, %r6, 3;\n\
             setp.eq.u32 %p_s0, %r9, 0;\n\
             setp.ne.u32 %p0, %r2, 0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             setp.ne.u64 %p5, %rd7, 0;\n\
             setp.ne.u64 %p6, %rd5, 0;\n\
             mov.f32 %fzero, 0.0;\n\
             mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
             @!%p0 bra L_W2HCCN_NOBLK;\n\
             cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
             add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
             ld.global.cs.L2::256B.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_W2HCCN_NOBLK:\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
             cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
             add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd14, %rd0, %rd12;\n\
             add.u64 %rd15, %rd4, %rd12;\n\
             cvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
             add.u64 %rd17, %rd3, %rd16;\n\
             cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 12;\n\
             cvt.u64.u32 %rd19, %r6; shl.b64 %rd19, %rd19, 1;\n\
             add.u64 %rd18, %rd18, %rd19; add.u64 %rd18, %rd5, %rd18;\n\
             cvt.u64.u32 %rd20, %r5; shl.b64 %rd20, %rd20, 9;\n\
             shr.u32 %r10, %r6, 2; cvt.u64.u32 %rd21, %r10;\n\
             add.u64 %rd20, %rd20, %rd21; add.u64 %rd20, %rd6, %rd20;\n\
             cvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
             add.u64 %rd23, %rd7, %rd16;\n\
             mov.u32 %r4, 0;\n\
         L_W2HCCN_LOOP:\n\
             setp.ge.u32 %p2, %r4, 4;\n\
             @%p2 bra L_W2HCCN_DONE;\n\
             mov.f32 %f8, 1.0;\n\
             @!%p0 bra L_W2HCCN_NOINJ;\n\
             @!%p1 bra L_W2HCCN_NOINJ;\n\
             ld.global.nc.f32 %f8, [%rd22];\n\
         L_W2HCCN_NOINJ:\n\
             ld.global.cs.L2::256B.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
             @!%p0 bra L_W2HCCN_SQ;\n\
             fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;\n\
             fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;\n\
             st.global.cs.v4.f32 [%rd14 +    0], {%fh0,  %fh1,  %fh2,  %fh3};\n\
             fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;\n\
             fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;\n\
             st.global.cs.v4.f32 [%rd14 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};\n\
             fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;\n\
             fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;\n\
             st.global.cs.v4.f32 [%rd14 + 4096], {%fh8,  %fh9,  %fh10, %fh11};\n\
             fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;\n\
             fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;\n\
             st.global.cs.v4.f32 [%rd14 + 6144], {%fh12, %fh13, %fh14, %fh15};\n\
         L_W2HCCN_SQ:\n\
             mul.f32 %f0, %fh0, %fh0;\n\
             fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;\n\
             fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;\n\
             fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;\n\
             fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p3, %r8, 0;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
             @%p3 st.shared.f32 [%rd24], %f0;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
             ld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3A000000;\n\
             add.f32 %f3, %f3, %f9;\n\
             rsqrt.approx.f32 %f7, %f3;\n",
    );
    for (c, (b_off, xn_off)) in [(0usize, 0usize), (1024, 2048), (2048, 4096), (3072, 6144)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd17 + {b_off}];\n\
             \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; add.f32 %fw0, %fw0, 1.0; mul.f32 %fh{i0}, %fh{i0}, %f7; mul.f32 %fh{i0}, %fh{i0}, %fw0;\n\
             \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; add.f32 %fw1, %fw1, 1.0; mul.f32 %fh{i1}, %fh{i1}, %f7; mul.f32 %fh{i1}, %fh{i1}, %fw1;\n\
             \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; add.f32 %fw2, %fw2, 1.0; mul.f32 %fh{i2}, %fh{i2}, %f7; mul.f32 %fh{i2}, %fh{i2}, %fw2;\n\
             \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; add.f32 %fw3, %fw3, 1.0; mul.f32 %fh{i3}, %fh{i3}, %f7; mul.f32 %fh{i3}, %fh{i3}, %fw3;\n\
             \x20   st.global.v4.f32 [%rd15 + {xn_off}], {{%fh{i0}, %fh{i1}, %fh{i2}, %fh{i3}}};\n"
        );
    }
    out.push_str("    @!%p5 bra L_W2HCCN_SKIP_INJ;\n");
    for oc in 0..4usize {
        let row_byte = oc * 16384;
        let _ = writeln!(out, "    add.u64 %rd24, %rd23, {row_byte};");
        for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
            let i0 = c * 4;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            let _ = write!(
                out,
                "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd24 + {b_off}];\n\
                 \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; fma.rn.f32 %fi{oc}, %fw0, %fh{i0}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; fma.rn.f32 %fi{oc}, %fw1, %fh{i1}, %fi{oc};\n\
                 \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; fma.rn.f32 %fi{oc}, %fw2, %fh{i2}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; fma.rn.f32 %fi{oc}, %fw3, %fh{i3}, %fi{oc};\n"
            );
        }
    }
    out.push_str("L_W2HCCN_SKIP_INJ:\n    @!%p6 bra L_W2HCCN_NEXT;\n");
    for (c, (xq_off, xs_off)) in [(0usize, 0usize), (256, 32), (512, 64), (768, 96)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    abs.f32 %fmax, %fh{i0};\n\
             \x20   abs.f32 %ft, %fh{i1}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i2}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i3}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fsq, %hs0;\n\
             \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \x20   mov.f32 %finv, 0.0;\n\
             \x20   @%p_nz rcp.rn.f32 %finv, %fsq;\n\
             \x20   mul.rn.f32 %fh{i0}, %fh{i0}, %finv;\n\
             \x20   mul.rn.f32 %fh{i1}, %fh{i1}, %finv;\n\
             \x20   mul.rn.f32 %fh{i2}, %fh{i2}, %finv;\n\
             \x20   mul.rn.f32 %fh{i3}, %fh{i3}, %finv;\n"
        );
        emit_quant_e2m1_nibble(out, &format!("%fh{i0}"), "%q0");
        emit_quant_e2m1_nibble(out, &format!("%fh{i1}"), "%q1");
        emit_quant_e2m1_nibble(out, &format!("%fh{i2}"), "%q2");
        emit_quant_e2m1_nibble(out, &format!("%fh{i3}"), "%q3");
        let _ = write!(
            out,
            "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \x20   shl.b32 %q2, %q2, 8; shl.b32 %q3, %q3, 12; or.b32 %q2, %q2, %q3;\n\
             \x20   or.b32 %q0, %q0, %q2;\n\
             \x20   cvt.u16.u32 %hu_out, %q0;\n\
             \x20   st.global.u16 [%rd18 + {xq_off}], %hu_out;\n\
             \x20   cvt.u32.u16 %r14, %he0;\n\
             \x20   @%p_s0 st.global.u8 [%rd20 + {xs_off}], %r14;\n"
        );
    }
    out.push_str(
        "L_W2HCCN_NEXT:\n\
             bar.sync 0;\n\
             add.u64 %rd14, %rd14, 8192;\n\
             add.u64 %rd15, %rd15, 8192;\n\
             add.u64 %rd17, %rd17, 4096;\n\
             add.u64 %rd18, %rd18, 1024;\n\
             add.u64 %rd20, %rd20, 128;\n\
             add.u64 %rd22, %rd22, 4;\n\
             add.u64 %rd23, %rd23, 4096;\n\
             add.u32 %r4, %r4, 1;\n\
             bra L_W2HCCN_LOOP;\n\
         L_W2HCCN_DONE:\n\
             @!%p5 bra L_W2HCCN_EXIT;\n",
    );
    for oc in 0..4usize {
        let _ = write!(
            out,
            "    shfl.sync.bfly.b32 %ft, %fi{oc}, 16, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  8, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  4, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  2, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  1, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p3, %r8, 0;\n\
             @!%p3 bra L_W2HCCN_INJSYNC;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
             st.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCCN_INJSYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r6, 0;\n\
             @%p4 bra L_W2HCCN_EXIT;\n\
             ld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
             st.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCCN_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 18. `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_f32` (w2-r25 R25.4, 0-ULP == fast15)
/// + `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_l2_f32` (w2-r29 R29.3b, `.ca` L2-pinned for MSUB=512).
fn emit_mxf4_hc_up_gate_mix_64x64_k256_impl(out: &mut String, sym: &str, lbl: &str, xn_ld: &str) {
    let _ = write!(
        out,
        "\n// ============================================================================\n\
         // 18. {sym}\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H\n\
         )\n\
         {{\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .reg .pred %p<12>, %p_sc, %p_m<4>;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szxs, %r_szw, %r_szws, %r_st, %r_c;\n\
             .reg .u64  %rd<12>, %rd_gw, %rd_gws, %rd_wc_str, %rd_wsc_str, %rd_xn, %rd_h4, %rdt<6>;\n\
             .reg .f32  %fa<16>, %fg<16>, %fsc2, %fx, %ft;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd_xn, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 6;\n\
             setp.ge.u32 %p0, %r15, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             add.u32 %r20, %r15, %r17; setp.lt.u32 %p1, %r20, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r21, %r10, 1; min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd0, %rdt0;\n\
             mov.u64 %rdt1, s_x; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rdt0 +  0], 16, %r_szx;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rdt0 + 64], 16, %r_szx;\n\
             setp.lt.u32 %p_sc, %r0, 128;\n\
             and.b32 %r22, %r0, 63; shr.u32 %r23, %r0, 6;\n\
             shl.b32 %r_ss_off, %r23, 9; shl.b32 %rt0, %r22, 3; add.u32 %r_ss_off, %r_ss_off, %rt0;\n\
             add.u32 %r24, %r15, %r22; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd1, %rdt0;\n\
             mov.u64 %rdt1, s_xs; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rdt0], 8, %r_szxs;\n\
             sub.u32 %r21, %r11, 1;\n\
             add.u32 %r20, %r16, %r17; setp.lt.u32 %p1, %r20, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gw, %rd2, %rdt0;\n\
             add.u32 %r24, %r16, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gws, %rd3, %rdt0;\n\
             cvt.u64.u32 %rd_wc_str, %r11; shl.b64 %rd_wc_str, %rd_wc_str, 7;\n\
             cvt.u64.u32 %rd_wsc_str, %r11; shl.b64 %rd_wsc_str, %rd_wsc_str, 4;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             mov.u64 %rdt1, s_w; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             mov.u64 %rdt1, s_ws; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n\
             add.u32 %r33, %r16, %r25; add.u32 %r33, %r33, %r3;\n\
             add.u32 %r34, %r33, 8;\n\
             setp.lt.u32 %p4, %r33, %r11; setp.lt.u32 %p5, %r34, %r11;\n\
             shl.b32 %rt0, %r4, 1; add.u32 %r35, %r15, %r26; add.u32 %r35, %r35, %rt0;\n"
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = write!(
        out,
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_c, 0;\n\
             mov.u32 %r_st, 0;\n\
         L_{lbl}_C:\n\
             add.u32 %rt0, %r_c, 1;\n\
             setp.lt.u32 %p6, %rt0, 4;\n\
             @!%p6 bra L_{lbl}_COMP;\n\
             add.u64 %rd_gw,  %rd_gw,  %rd_wc_str;\n\
             add.u64 %rd_gws, %rd_gws, %rd_wsc_str;\n\
             xor.b32 %rt1, %r_st, 1;\n\
             shl.b32 %rt2, %rt1, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_w; add.u64 %rdt1, %rdt0, %rdt1;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             shl.b32 %rt2, %rt1, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_ws; add.u64 %rdt1, %rdt0, %rdt1;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
         L_{lbl}_COMP:\n"
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0;");
    }
    for half in 0..2usize {
        let x_half = half * 4096;
        let xs_half = half * 512;
        for ks2 in 0..2usize {
            let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
            let s_off = xs_half + ks2 * 4;
            let _ = writeln!(
                out,
                "    mov.u64 %rdt0, s_x; add.u32 %rt0, %r28, {ca}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %r28, {cb}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r29; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
                 \x20   ld.shared.b32 %b2, [%rdt1 +  512]; ld.shared.b32 %b3, [%rdt2 +  512]; ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
                 \x20   ld.shared.b32 %b4, [%rdt1 + 1024]; ld.shared.b32 %b5, [%rdt2 + 1024]; ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
                 \x20   ld.shared.b32 %b6, [%rdt1 + 1536]; ld.shared.b32 %b7, [%rdt2 + 1536]; ld.shared.b32 %sfb3, [%rdt3 + {s3}];\n\
                 \x20   shl.b32 %rt1, %r_st, 13; add.u32 %rt1, %rt1, %r31; add.u32 %rt1, %rt1, {x_half};\n\
                 \x20   mov.u64 %rdt0, s_w; add.u32 %rt0, %rt1, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %rt1, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   shl.b32 %rt1, %r_st, 10; add.u32 %rt1, %rt1, %r32; mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %rt1; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
                 \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
                 \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg0,  %fg1,  %fg2,  %fg3}},  {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%fg0,  %fg1,  %fg2,  %fg3}},  %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg4,  %fg5,  %fg6,  %fg7}},  {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%fg4,  %fg5,  %fg6,  %fg7}},  %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg8,  %fg9,  %fg10, %fg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%fg8,  %fg9,  %fg10, %fg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg12, %fg13, %fg14, %fg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%fg12, %fg13, %fg14, %fg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};",
                s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
            );
        }
    }
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_{lbl}_BM{bm}_R1;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c0}, %fg{c0}, %fsc2; mul.f32 %ft, %fg{c0}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 {xn_ld} %fx, [%rdt0 +  0]; fma.rn.f32 %fa{c0}, %ft, %fx, %fa{c0};\n\
             \x20   mul.rn.f32 %fg{c2}, %fg{c2}, %fsc2; mul.f32 %ft, %fg{c2}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 {xn_ld} %fx, [%rdt0 + 32]; fma.rn.f32 %fa{c2}, %ft, %fx, %fa{c2};\n\
             L_{lbl}_BM{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_{lbl}_BM{bm}_DN;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c1}, %fg{c1}, %fsc2; mul.f32 %ft, %fg{c1}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 {xn_ld} %fx, [%rdt0 +  0]; fma.rn.f32 %fa{c1}, %ft, %fx, %fa{c1};\n\
             \x20   mul.rn.f32 %fg{c3}, %fg{c3}, %fsc2; mul.f32 %ft, %fg{c3}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 {xn_ld} %fx, [%rdt0 + 32]; fma.rn.f32 %fa{c3}, %ft, %fx, %fa{c3};\n\
             L_{lbl}_BM{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = write!(
        out,
        "    @!%p6 bra L_{lbl}_STORE;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             add.u32 %r_c, %r_c, 1;\n\
             bra L_{lbl}_C;\n\
         L_{lbl}_STORE:\n"
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_{lbl}_ST{bm}_R1;\n\
             \x20   mul.rn.f32 %fa{c0}, %fa{c0}, 0.25; mul.rn.f32 %fa{c2}, %fa{c2}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c2};\n\
             L_{lbl}_ST{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_{lbl}_ST{bm}_DN;\n\
             \x20   mul.rn.f32 %fa{c1}, %fa{c1}, 0.25; mul.rn.f32 %fa{c3}, %fa{c3}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c3};\n\
             L_{lbl}_ST{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = write!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n\n");
}

fn emit_mxf4_hc_up_gate_mix_64x64_k256(out: &mut String) {
    emit_mxf4_hc_up_gate_mix_64x64_k256_impl(
        out,
        "sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_f32",
        "W2HCU64",
        "ld.global.cs.L2::256B.f32",
    );
    emit_mxf4_hc_up_gate_mix_64x64_k256_impl(
        out,
        "sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_l2_f32",
        "W2HCU64L2",
        "ld.global.ca.L2::256B.f32",
    );
}

/// 19. `sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn16_2wg_qout_f32` (w2-r25)
/// 256-thread (2 warp-groups x 4 warps = 1,024 active warps across 128 CTAs at M=1, matching BN=8 occupancy!)
/// with 2x faster parallel s_d prologue, half-register BN=8 inner loop per warp-group, and fused NVFP4-g16
/// qout epilogue eliminating 80 separate `quant_boost` launches at M=1! Strict 0-ULP == `bm8_bn16_qout`.
fn emit_hc_up_from_sk8_bm8_bn16_2wg_qout(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 19. sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn16_2wg_qout_f32 (w2-r25)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn16_2wg_qout_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_n_inj,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u64 p_out_xq,\n\
             .param .u64 p_out_xs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .shared .align 16 .b8 s_mix[2048];\n\
             .shared .align 16 .b8 s_q[256];\n\
             .reg .pred %p<14>, %p_v, %p_v0, %p_v1, %p_inv, %p_out, %p_oxq, %p_r30, %p_w0, %p_w1, %p_nz, %pq, %p_wg1;\n\
             .reg .b16  %hsa, %hs<2>, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %hf_q;\n\
             .reg .u32  %r<44>, %rw<4>, %rt<3>, %rq<4>, %qn0, %qn1, %qnt, %rsb;\n\
             .reg .u64  %rd<28>, %rd_sd0, %rd_oxq, %rd_oxs, %rd_q<2>;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %fsc2_dn, %finv, %fxv, %fd0, %fd1;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fzero_q, %fsq, %finv_q;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             ld.param.u64 %rd23, [p_out_inj];\n\
             ld.param.u32 %r13, [p_n_inj];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd_oxq, [p_out_xq];\n\
             ld.param.u64 %rd_oxs, [p_out_xs];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCU2W_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             setp.ne.u64 %p_out, %rd4, 0;\n\
             setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r30, %r0, 7; // wg in 0..1\n\
             and.b32 %r31, %r0, 127; // pair in 0..127\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             add.u32 %r25, %r13, 256;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 6; // 2 rows * (256+n_inj) * 32 B\n\
             add.u32 %r32, %r6, %r30;\n\
             mul.lo.u32 %r14, %r32, %r25; add.u32 %r14, %r14, %r31; add.u32 %r14, %r14, %r31;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             shr.u32 %r15, %r31, 1; and.b32 %r16, %r31, 1; shl.b32 %r16, %r16, 2;\n\
             mov.u64 %rd6, s_d;\n",
    );
    for k in 0..4usize {
        let r_base = k * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r33, %r30, {r_base};\n\
             \x20   setp.lt.u32 %p1, %r33, %r24; mov.b32 %mb0, 0;\n\
             \x20   @!%p1 bra L_W2HCU2W_SD_{k};\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fd0, %fd0, %ft0;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 + 32];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 48];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd1, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd1, %fd1, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft1, %fd1, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft1, %ft1;\n\
             \x20   @%p_inv add.rn.f32 %ft1, %ft1, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft1, %ft1;\n\
             \x20   @%p_inv mul.rn.f32 %fd1, %fd1, %ft1;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fd1, %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24;\n\
             L_W2HCU2W_SD_{k}:\n\
             \x20   xor.b32 %r17, %r15, %r33; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r16;\n\
             \x20   shl.b32 %r34, %r33, 9; add.u32 %r17, %r17, %r34;\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.b32 [%rd7], %mb0;"
        );
    }
    out.push_str(
        "    mov.u32 %r14, %ctaid.x;\n\
             setp.eq.u32 %p5, %r14, 0; setp.lt.u32 %p6, %r0, %r13; and.pred %p5, %p5, %p6;\n\
             @!%p5 bra L_W2HCU2W_NOINJ;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 5;\n\
             mul.lo.u32 %r14, %r6, %r25; add.u32 %r14, %r14, 256; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 5; add.u64 %rd5, %rd0, %rd5;\n\
             mul.lo.u32 %r14, %r6, %r13; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd7, %r14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd23, %rd7;\n\
             cvt.u64.u32 %rd25, %r13; shl.b64 %rd25, %rd25, 2;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; @!%p1 bra L_W2HCU2W_NOINJ;\n\
             \x20   ld.global.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd5 +  0];\n\
             \x20   ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd5 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fx0, %fx0, %fx2;\n\
             \x20   add.rn.f32 %fd0, %fa0, %fx0;\n\
             \x20   mul.rn.f32 %fd0, %fd0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fd0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fd0, %ft0, %ft0;\n\
             \x20   st.global.f32 [%rd7], %fd0;\n\
             \x20   add.u64 %rd5, %rd5, %rd24; add.u64 %rd7, %rd7, %rd25;"
        );
    }
    out.push_str(
        "L_W2HCU2W_NOINJ:\n\
             bar.sync 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3; // c in 0..3\n\
             and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             setp.eq.u32 %p_wg1, %r30, 1;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             shl.b32 %r35, %r30, 3; add.u32 %r7, %r5, %r35; add.u32 %r7, %r7, %r3;\n\
             setp.lt.u32 %p_v, %r7, %r11;\n\
             add.u32 %r8, %r5, %r3; setp.lt.u32 %p_v0, %r8, %r11;\n\
             add.u32 %r38, %r8, 8; setp.lt.u32 %p_v1, %r38, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for ch in 0..2usize {
        let w_off = ch * 64;
        let s_off = ch * 8;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   @%p_v ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8 + {w_off}];\n\
             \x20   mov.b16 %hsa, 0;\n\
             \x20   @%p_v ld.global.cs.b16 %hsa, [%rd10 + {s_off}];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p2, %p2, %p_v;\n\
             shl.b32 %r25, %r11, 2;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p2 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p3, %p3, %p_v;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p3 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r39, %r30, 10;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r39;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v2.f32 [%rd19], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_W2HCU2W_JOIN;\n\
             add.u32 %r26, %r39, %r27; cvt.u64.u32 %rd20, %r26; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v2(out, "%rd20", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mov.u64 %rd26, s_q; cvt.u64.u32 %rd27, %r27; add.u64 %rd26, %rd26, %rd27;\n\
             @%p_wg1 st.shared.v2.f32 [%rd26], {%fa0, %fa1};\n\
         L_W2HCU2W_JOIN:\n\
             bar.sync 0;\n\
             or.b32 %r37, %r30, %r1; setp.ne.u32 %p4, %r37, 0; @%p4 bra L_W2HCU2W_EXIT;\n\
             mov.u64 %rd26, s_q; cvt.u64.u32 %rd27, %r27; add.u64 %rd26, %rd26, %rd27;\n\
             ld.shared.v2.f32 {%fa2, %fa3}, [%rd26];\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             add.u32 %r40, %r28, 1;\n\
             setp.lt.u32 %p3, %r40, %r24;\n\
             add.u32 %r29, %r6, %r28;\n\
             add.u32 %r41, %r6, %r40;\n\
             @!%p_out bra L_W2HCU2W_CHK_QOUT;\n\
             @!%p2 bra L_W2HCU2W_CHK_QOUT;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r8; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             @!%p3 bra L_W2HCU2W_CHK_QOUT;\n\
             mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r8; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_W2HCU2W_CHK_QOUT:\n\
             @!%p_oxq bra L_W2HCU2W_EXIT;\n\
             and.pred %p_w0, %p_r30, %p2;\n\
             and.pred %p_w1, %p_r30, %p3;\n",
    );
    emit_bn16_row_quant_g16(out, "%fa0", "%fa2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fa1", "%fa3", "%r41", "%r5", "%r11", "%p_w1");
    out.push_str("L_W2HCU2W_EXIT:\n    ret;\n}\n\n");
}

/// 20. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_2wg_sk4_qout_f32` (w2-r26 R26.4)
/// 256-thread (2 warp-groups x 4 warps) Router + Shared Gate/Up + Shared Scalar with fused NVFP4-g16
/// `qout` eliminating 40 `quant_boost` launches at `M=1..15`:
/// - `RTR_FP8`: wg0 computes cols 0..7 and wg1 computes cols 8..15 in parallel (half work/warp, 0-ULP).
/// - `SHGU`: wg0 computes Gate (16 cols) and wg1 computes Up (16 cols) in parallel, reducing into `s_red`,
///   then wg0/warp0 computes `silu(gate)*up` + fused NVFP4-g16 `qout` (0-ULP == `bm8_bn16_sk4_qout`).
/// - `SCALAR`: wg0 runs exact 128T scalar dot; wg1 joins `bar.sync 0` and exits cleanly (0-ULP).
fn emit_fp8_rtr_shgu_bm8_bn16_2wg_qout(out: &mut String) {
    let sym = "sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm8_bn16_2wg_sk4_qout_f32";
    let lbl = "W2RS2W";
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 20. {sym} (w2-r26 R26.4, 256T 2WG BN=16 BM=8 + fused NVFP4-g16 qout, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<14>, %pr0, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq, %p_wg1;\n\
             .reg .b16  %hsa, %hsb, %hs<2>, %he0, %he1, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<44>, %r_wg, %r_lt, %rw<8>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<28>, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fg<4>, %fu<4>, %tb<4>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu, %fsc_a;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r_wg, %r0, 7; setp.ne.u32 %p_wg1, %r_wg, 0;\n\
             and.b32 %r_lt, %r0, 127;\n\
             shr.u32 %r1, %r_lt, 5; and.b32 %r2, %r_lt, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 4;\n\
             shr.u32 %r34, %r31, 4;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_{lbl}_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_{lbl}_SHGU;\n\
             bra L_{lbl}_SCALAR;\n\
         \n\
         L_{lbl}_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 4; shl.b32 %r38, %r_wg, 3; add.u32 %r7, %r5, %r38; add.u32 %r7, %r7, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r7, 7; mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_{lbl}_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd21 +  0];\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd21 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;\n\
             add.u64 %rd21, %rd6, %rd19;\n\
             mov.f32 %fsc_a, 0.0; @%p9 ld.global.nc.f32 %fsc_a, [%rd21];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;"
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};"
        );
    }
    let _ = writeln!(
        out,
        "    fma.rn.f32 %fg0, %tb0, %fsc_a, %fg0; fma.rn.f32 %fg1, %tb1, %fsc_a, %fg1;\n\
         \x20   add.u32 %r25, %r25, 4; bra L_{lbl}_RKB;\n\
         L_{lbl}_RRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r38, %r_wg, 10; shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3;\n\
         \x20   add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r38;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v2.f32 [%rd9], {{%fg0, %fg1}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r26, %r38, %r27; cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fg0", "%fg1");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg1;\n\
         \x20   ret;\n\
         \n\
         L_{lbl}_SHGU:\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
         \x20   ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
         \x20   selp.u64 %rd1, %rd21, %rd1, %p_wg1;\n\
         \x20   selp.u64 %rd2, %rd22, %rd2, %p_wg1;\n\
         \x20   selp.f32 %fsg, %fsu, %fsg, %p_wg1;\n\
         \x20   ld.param.u64 %rd3, [p_outsh];\n\
         \x20   ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0; setp.ne.u64 %p_out, %rd3, 0;\n\
         \x20   mov.u32 %r11, %r31;\n\
         \x20   sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 4;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8; add.u64 %rd5, %rd1, %rd14;\n\
         \x20   mul.wide.u32 %rd14, %r8, %r14; add.u64 %rd14, %rd14, %rd8; add.u64 %rd_w1, %rd1, %rd14;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8; add.u64 %rd6, %rd2, %rd15;\n\
         \x20   mul.wide.u32 %rd15, %r8, %r13; add.u64 %rd15, %rd15, %rd8; add.u64 %rd_s1, %rd2, %rd15;\n\
         \x20   setp.lt.u32 %pr0, %r3, %r24;\n\
         \x20   add.u32 %r18, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
         \x20   mov.u32 %r25, %r1;\n\
         L_{lbl}_SKB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_SRED;\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
         \x20   shl.b32 %r29, %r25, 3; cvt.u64.u32 %rd19, %r29;\n\
         \x20   add.u64 %rd14, %rd5, %rd20; add.u64 %rd15, %rd_w1, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd14];\n\
         \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd15];\n\
         \x20   add.u64 %rd14, %rd6, %rd19; add.u64 %rd15, %rd_s1, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9  ld.global.cs.b16 %hsa, [%rd14];\n\
         \x20   @%p10 ld.global.cs.b16 %hsb, [%rd15];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let x_off = sub * 16;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, 4; bra L_{lbl}_SKB;\n\
         L_{lbl}_SRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r38, %r_wg, 11; shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4;\n\
         \x20   add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r38;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v4.f32 [%rd9], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_SJOIN;\n\
         \x20   add.u32 %r26, %r38, %r27; cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
         \x20   mul.rn.f32 %fg2, %fg2, %fsg; mul.rn.f32 %fg3, %fg3, %fsg;\n\
         \x20   @%p_wg1 st.shared.v4.f32 [%rd10], {{%fg0, %fg1, %fg2, %fg3}};\n\
         L_{lbl}_SJOIN:\n\
         \x20   bar.sync 0;\n\
         \x20   or.b32 %r38, %r_wg, %r1; setp.ne.u32 %p2, %r38, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   add.u64 %rd10, %rd10, 2048;\n\
         \x20   ld.shared.v4.f32 {{%fu0, %fu1, %fu2, %fu3}}, [%rd10];\n\
         \x20   mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
         \x20   mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
         \x20   mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
         \x20   mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
         \x20   shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24;\n\
         \x20   add.u32 %r39, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r39, %r24;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   add.u32 %r41, %r6, %r39;\n\
         \x20   @!%p_out bra L_{lbl}_SH_QOUT;\n\
         \x20   @!%p3 bra L_{lbl}_SH_QOUT;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
         \x20   @!%p4 bra L_{lbl}_SH_QOUT;\n\
         \x20   mul.wide.u32 %rd11, %r41, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_{lbl}_SH_QOUT:\n\
         \x20   @!%p_oxq bra L_{lbl}_EXIT;\n\
         \x20   and.pred %p_w0, %p_r30, %p3;\n\
         \x20   and.pred %p_w1, %p_r30, %p4;"
    );
    emit_bn16_row_quant_g16(out, "%fg0", "%fg2", "%r29", "%r5", "%r11", "%p_w0");
    emit_bn16_row_quant_g16(out, "%fg1", "%fg3", "%r41", "%r5", "%r11", "%p_w1");
    let _ = writeln!(
        out,
        "    ret;\n\
         \n\
         L_{lbl}_SCALAR:\n\
         \x20   ld.param.u64 %rd4, [p_wsc_bf16];\n\
         \x20   ld.param.u64 %rd5, [p_outsc];\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   @%p_wg1 bra L_{lbl}_SCSYNC;\n\
         \x20   cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;"
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r18, %r0, 3;\n\
         \x20   mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_{lbl}_SCL:\n\
         \x20   setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_{lbl}_SCRED;\n\
         \x20   cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd15];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_{lbl}_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCN:\n\
         \x20   add.u32 %r18, %r18, 1024; bra L_{lbl}_SCL;\n\
         L_{lbl}_SCRED:\n\
         \x20   mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_{lbl}_SCSYNC;");
        }
        emit_warp_reduce_f32(out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.lt.u32 %p4, %r0, %r24;\n\
         \x20   @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
         \x20   add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
         \x20   st.global.f32 [%rd11], %ft0;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// 21. `sm120_w2_bf16_ab_pair_bn1_bm2_f32` (w2-r28 R28.3, 0-ULP == q4_bf16_gemm_ab_pair_f32)
/// Grid: `(na + nb, ceil(M / 2), 1)`, Block: `(128, 1, 1)`.
/// Launches 384 CTAs on Qwen3.8 M=8 (2.26 waves on 170-SM RTX 5090 vs 96 starved CTAs in bn1_bm8)
/// with 2x less W bandwidth than `q4_bf16_gemm_ab_pair_f32`. Strict 0-ULP bit-identical!
fn emit_bf16_ab_pair_bn1_bm2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 21. sm120_w2_bf16_ab_pair_bn1_bm2_f32 (w2-r28 R28.3, 0-ULP == ab_pair)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_bf16_ab_pair_bn1_bm2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_warp[8];\n\
             .reg .pred %p<6>, %pq1;\n\
             .reg .u32  %r<28>;\n\
             .reg .u64  %rd<14>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fw<8>, %ft;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r14, [p_na]; ld.param.u32 %r15, [p_nb];\n\
             mov.u32 %r16, %ctaid.x;\n\
             setp.lt.u32 %p0, %r16, %r14;\n\
             @%p0 bra L_W2AB2_SEL_A;\n\
             sub.u32 %r17, %r16, %r14;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; mov.u32 %r18, %r15;\n\
             bra L_W2AB2_GO;\n\
         L_W2AB2_SEL_A:\n\
             mov.u32 %r17, %r16;\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r18, %r14;\n\
         L_W2AB2_GO:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 1;\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_W2AB2_EXIT;\n\
             sub.u32 %r6, %r10, %r4; min.u32 %r6, %r6, 2;\n\
             mul.wide.u32 %rd3, %r17, %r12; shl.b64 %rd3, %rd3, 1; add.u64 %rd1, %rd1, %rd3;\n\
             cvt.u64.u32 %rd4, %r12; shl.b64 %rd4, %rd4, 2;\n\
             mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd10, %rd0, %rd5;\n\
             add.u64 %rd11, %rd10, %rd4;\n\
             setp.gt.u32 %pq1, %r6, 1;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0;\n\
             shl.b32 %r5, %r0, 3;\n\
         L_W2AB2_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12; @%p0 bra L_W2AB2_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd9, %rd1, %rd7;\n\
             ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             shl.b64 %rd8, %rd6, 2;\n\
             add.u64 %rd9, %rd10, %rd8;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n\
             fma.rn.f32 %fa0, %fw0, %fx0, %fa0; fma.rn.f32 %fa0, %fw1, %fx1, %fa0;\n\
             fma.rn.f32 %fa0, %fw2, %fx2, %fa0; fma.rn.f32 %fa0, %fw3, %fx3, %fa0;\n\
             fma.rn.f32 %fa0, %fw4, %fx4, %fa0; fma.rn.f32 %fa0, %fw5, %fx5, %fa0;\n\
             fma.rn.f32 %fa0, %fw6, %fx6, %fa0; fma.rn.f32 %fa0, %fw7, %fx7, %fa0;\n\
             add.u64 %rd9, %rd11, %rd8;\n\
             @%pq1 ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             @%pq1 ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n\
             @%pq1 fma.rn.f32 %fa1, %fw0, %fx0, %fa1; @%pq1 fma.rn.f32 %fa1, %fw1, %fx1, %fa1;\n\
             @%pq1 fma.rn.f32 %fa1, %fw2, %fx2, %fa1; @%pq1 fma.rn.f32 %fa1, %fw3, %fx3, %fa1;\n\
             @%pq1 fma.rn.f32 %fa1, %fw4, %fx4, %fa1; @%pq1 fma.rn.f32 %fa1, %fw5, %fx5, %fa1;\n\
             @%pq1 fma.rn.f32 %fa1, %fw6, %fx6, %fa1; @%pq1 fma.rn.f32 %fa1, %fw7, %fx7, %fa1;\n\
             add.u32 %r5, %r5, 1024; bra L_W2AB2_LOOP;\n\
         L_W2AB2_RED:\n\
             shfl.sync.bfly.b32 %ft, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa1, 16, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa1,  8, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa1,  4, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa1,  2, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;\n\
             shfl.sync.bfly.b32 %ft, %fa1,  1, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 3; add.u64 %rd6, %rd6, %rd7;\n\
             @%p1 st.shared.v2.f32 [%rd6], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.lt.u32 %p2, %r0, %r6; @!%p2 bra L_W2AB2_EXIT;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;\n\
             ld.shared.f32 %fa0, [%rd6 +  0]; ld.shared.f32 %fa1, [%rd6 +  8];\n\
             ld.shared.f32 %fa2, [%rd6 + 16]; ld.shared.f32 %fa3, [%rd6 + 24];\n\
             add.f32 %fa0, %fa0, %fa1; add.f32 %fa2, %fa2, %fa3; add.f32 %fa0, %fa0, %fa2;\n\
             add.u32 %r7, %r4, %r0; mad.lo.u32 %r8, %r7, %r18, %r17;\n\
             cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             st.global.f32 [%rd8], %fa0;\n\
         L_W2AB2_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 22. `sm120_w2_bf16_ab_pair_bn2_bm4_f32` (w2-r28 R28.3, 0-ULP == q4_bf16_gemm_ab_pair_f32)
/// Grid: `((na + nb) / 2, ceil(M / 4), 1)`, Block: `(128, 1, 1)`, SMEM: `16 KiB` (4 CTAs/SM!).
/// Launches 192 CTAs @ Q38 M=16 and 384 CTAs @ Q38 M=32 (4x SM utilization vs starved 96-CTA bn4_bm8!).
fn emit_bf16_ab_pair_bn2_bm4(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 22. sm120_w2_bf16_ab_pair_bn2_bm4_f32 (w2-r28 R28.3, 16 KiB SMEM, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_bf16_ab_pair_bn2_bm4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_x[4096];\n\
             .reg .pred %p<6>, %pq<4>;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<22>;\n\
             .reg .f32 %fa0_<4>, %fa1_<4>;\n\
             .reg .f32 %fw<8>, %fx<8>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_na];\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 2;\n\
             setp.ge.u32 %p0, %r4, %r10; @%p0 bra L_W2BP2_EXIT;\n\
             sub.u32 %r8, %r10, %r4; min.u32 %r8, %r8, 4;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 1;\n\
             setp.lt.u32 %p0, %r3, %r13; @%p0 bra L_W2BP2_A;\n\
             sub.u32 %r3, %r3, %r13;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; ld.param.u32 %r11, [p_nb];\n\
             bra L_W2BP2_SEL;\n\
         L_W2BP2_A:\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r11, %r13;\n\
         L_W2BP2_SEL:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 1;\n\
             mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;\n\
             cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd18, %r4, %r12; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd0, %rd18;\n\
             mov.u64 %rd15, s_x;\n\
             shl.b32 %r6, %r0, 4; cvt.u64.u32 %rd16, %r6; add.u64 %rd16, %rd15, %rd16;\n\
             shl.b32 %r7, %r0, 5; cvt.u64.u32 %rd17, %r7; add.u64 %rd17, %rd15, %rd17;\n",
    );
    for mi in 0..4usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %pq{mi}, {mi}, %r8;\n\
             \x20   mov.f32 %fa0_{mi}, 0.0; mov.f32 %fa1_{mi}, 0.0;"
        );
    }
    out.push_str(
        "    mov.u32 %r15, 0;\n\
         L_W2BP2_KLOOP:\n\
             setp.ge.u32 %p0, %r15, %r12; @%p0 bra L_W2BP2_RED;\n\
             shl.b32 %r16, %r0, 2; add.u32 %r16, %r15, %r16;\n\
             add.u32 %r17, %r16, 512;\n\
             setp.lt.u32 %p2, %r16, %r12; setp.lt.u32 %p3, %r17, %r12;\n\
             cvt.u64.u32 %rd8, %r16; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd18, %rd8;\n",
    );
    for mi in 0..4usize {
        let sm_off0 = mi * 4096;
        let sm_off1 = sm_off0 + 2048;
        let _ = writeln!(
            out,
            "    and.pred %p4, %pq{mi}, %p2; and.pred %p5, %pq{mi}, %p3;\n\
             \x20   @%p4 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd8];\n\
             \x20   @%p5 ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd8 + 2048];\n\
             \x20   @%p4 st.shared.v4.f32 [%rd16 + {sm_off0}], {{%fx0, %fx1, %fx2, %fx3}};\n\
             \x20   @%p5 st.shared.v4.f32 [%rd16 + {sm_off1}], {{%fx4, %fx5, %fx6, %fx7}};"
        );
        if mi < 3 {
            out.push_str("    add.u64 %rd8, %rd8, %rd14;\n");
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r5, %r0, 3; add.u32 %r5, %r15, %r5;\n\
             setp.lt.u32 %p1, %r5, %r12; @!%p1 bra L_W2BP2_KNEXT;\n\
             cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 1; add.u64 %rd7, %rd4, %rd6;\n",
    );
    for row in 0..2usize {
        out.push_str(
            "    ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];\n\
                 shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
                 shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
                 shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
                 shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n",
        );
        for mi in 0..4usize {
            let so0 = mi * 4096;
            let so1 = so0 + 16;
            let _ = writeln!(
                out,
                "    @%pq{mi} ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 + {so0}];\n\
                 \x20   @%pq{mi} ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + {so1}];\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw0, %fx0, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw1, %fx1, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw2, %fx2, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw3, %fx3, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw4, %fx4, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw5, %fx5, %fa{row}_{mi};\n\
                 \x20   @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw6, %fx6, %fa{row}_{mi}; @%pq{mi} fma.rn.f32 %fa{row}_{mi}, %fw7, %fx7, %fa{row}_{mi};"
            );
        }
        if row == 0 {
            out.push_str("    add.u64 %rd7, %rd7, %rd13;\n");
        }
    }
    out.push_str(
        "L_W2BP2_KNEXT:\n\
             bar.sync 0;\n\
             add.u32 %r15, %r15, 1024; bra L_W2BP2_KLOOP;\n\
         L_W2BP2_RED:\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd15, %rd10;\n",
    );
    for row in 0..2usize {
        for mi in 0..4usize {
            let off = (row * 4 + mi) * 16;
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft0, %fa{row}_{mi}, 16, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  8, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  4, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  2, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   shfl.sync.bfly.b32 %ft0, %fa{row}_{mi},  1, 0x1f, 0xffffffff; add.f32 %fa{row}_{mi}, %fa{row}_{mi}, %ft0;\n\
                 \x20   @%p1 st.shared.f32 [%rd9 + {off}], %fa{row}_{mi};"
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, 8; @%p2 bra L_W2BP2_EXIT;\n\
             shr.u32 %r25, %r0, 2; and.b32 %r26, %r0, 3;\n\
             setp.ge.u32 %p3, %r26, %r8; @%p3 bra L_W2BP2_EXIT;\n\
             cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 4; add.u64 %rd9, %rd15, %rd10;\n\
             ld.shared.f32 %ft0, [%rd9 +  0]; ld.shared.f32 %ft1, [%rd9 +  4];\n\
             ld.shared.f32 %ft2, [%rd9 +  8]; ld.shared.f32 %ft3, [%rd9 + 12];\n\
             add.f32 %ft0, %ft0, %ft1; add.f32 %ft2, %ft2, %ft3; add.f32 %ft0, %ft0, %ft2;\n\
             add.u32 %r27, %r3, %r25; add.u32 %r28, %r4, %r26;\n\
             mul.wide.u32 %rd11, %r28, %r11; cvt.u64.u32 %rd12, %r27; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_W2BP2_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 23. `sm120_w2_hc_combine_norm_nvfp4_inj_bf16xn_f32` (w2-r28 R28.4)
/// Identical to `sm120_w2_hc_combine_norm_nvfp4_inj_f32` (keeps full FP32 for `hc.inject` & `NVFP4-g16`),
/// storing `d_xn` in compact `BF16` (`31.64 MiB < L2/2`, >5.37 GB HBM eliminated across 81 HC blocks!).
fn emit_hc_combine_norm_nvfp4_inj_bf16xn(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 23. sm120_w2_hc_combine_norm_nvfp4_inj_bf16xn_f32 (w2-r28 R28.4, BF16 d_xn)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_hc_combine_norm_nvfp4_inj_bf16xn_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_blk,\n\
             .param .u64 p_inj_in,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w_inj,\n\
             .param .u64 p_o_inj,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_do_combine,\n\
             .param .u32 p_has_inj\n\
         ) {\n\
             .shared .align 16 .f32 s_warp[16];\n\
             .reg .pred %p<8>, %p_nz, %p_s0, %pq;\n\
             .reg .b16 %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32 %hf0, %hb0, %hb1;\n\
             .reg .u32 %r<24>, %q<4>, %rsb;\n\
             .reg .u64 %rd<26>;\n\
             .reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
             .reg .f32 %fmax, %ft, %fa_q, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_blk];\n\
             ld.param.u64 %rd2, [p_inj_in];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u64 %rd5, [p_xq];\n\
             ld.param.u64 %rd6, [p_xs];\n\
             ld.param.u64 %rd7, [p_w_inj];\n\
             ld.param.u64 %rd8, [p_o_inj];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r2, [p_do_combine];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r5, %ctaid.x;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5; and.b32 %r8, %r6, 31; and.b32 %r9, %r6, 3;\n\
             setp.eq.u32 %p_s0, %r9, 0;\n\
             setp.ne.u32 %p0, %r2, 0; setp.ne.u32 %p1, %r3, 0;\n\
             setp.ne.u64 %p5, %rd7, 0; setp.ne.u64 %p6, %rd5, 0;\n\
             mov.f32 %fzero, 0.0;\n\
             mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
             @!%p0 bra L_W2HCNB_NOBLK;\n\
             cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
             add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
             ld.global.cs.L2::256B.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_W2HCNB_NOBLK:\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
             cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
             add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd14, %rd0, %rd12;\n\
             cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 14;\n\
             cvt.u64.u32 %rd25, %r6; shl.b64 %rd25, %rd25, 3;\n\
             add.u64 %rd15, %rd4, %rd24; add.u64 %rd15, %rd15, %rd25;\n\
             cvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
             add.u64 %rd17, %rd3, %rd16;\n\
             cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 12;\n\
             cvt.u64.u32 %rd19, %r6; shl.b64 %rd19, %rd19, 1;\n\
             add.u64 %rd18, %rd18, %rd19; add.u64 %rd18, %rd5, %rd18;\n\
             cvt.u64.u32 %rd20, %r5; shl.b64 %rd20, %rd20, 9;\n\
             shr.u32 %r10, %r6, 2; cvt.u64.u32 %rd21, %r10;\n\
             add.u64 %rd20, %rd20, %rd21; add.u64 %rd20, %rd6, %rd20;\n\
             cvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
             add.u64 %rd23, %rd7, %rd16;\n\
             mov.u32 %r4, 0;\n\
         L_W2HCNB_LOOP:\n\
             setp.ge.u32 %p2, %r4, 4; @%p2 bra L_W2HCNB_DONE;\n\
             mov.f32 %f8, 1.0;\n\
             @!%p0 bra L_W2HCNB_NOINJ; @!%p1 bra L_W2HCNB_NOINJ;\n\
             ld.global.nc.f32 %f8, [%rd22];\n\
         L_W2HCNB_NOINJ:\n\
             ld.global.cs.L2::256B.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
             ld.global.cs.L2::256B.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
             @!%p0 bra L_W2HCNB_SQ;\n\
             fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;\n\
             fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;\n\
             st.global.cs.v4.f32 [%rd14 +    0], {%fh0,  %fh1,  %fh2,  %fh3};\n\
             fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;\n\
             fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;\n\
             st.global.cs.v4.f32 [%rd14 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};\n\
             fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;\n\
             fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;\n\
             st.global.cs.v4.f32 [%rd14 + 4096], {%fh8,  %fh9,  %fh10, %fh11};\n\
             fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;\n\
             fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;\n\
             st.global.cs.v4.f32 [%rd14 + 6144], {%fh12, %fh13, %fh14, %fh15};\n\
         L_W2HCNB_SQ:\n\
             mul.f32 %f0, %fh0, %fh0;\n\
             fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;\n\
             fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;\n\
             fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;\n\
             fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p3, %r8, 0;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
             @%p3 st.shared.f32 [%rd24], %f0;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
             ld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3A000000; add.f32 %f3, %f3, %f9; rsqrt.approx.f32 %f7, %f3;\n",
    );
    for (c, (b_off, xn_off)) in [(0usize, 0usize), (1024, 1024), (2048, 2048), (3072, 3072)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd17 + {b_off}];\n\
             \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; add.f32 %fw0, %fw0, 1.0; mul.f32 %fh{i0}, %fh{i0}, %f7; mul.f32 %fh{i0}, %fh{i0}, %fw0;\n\
             \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; add.f32 %fw1, %fw1, 1.0; mul.f32 %fh{i1}, %fh{i1}, %f7; mul.f32 %fh{i1}, %fh{i1}, %fw1;\n\
             \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; add.f32 %fw2, %fw2, 1.0; mul.f32 %fh{i2}, %fh{i2}, %f7; mul.f32 %fh{i2}, %fh{i2}, %fw2;\n\
             \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; add.f32 %fw3, %fw3, 1.0; mul.f32 %fh{i3}, %fh{i3}, %f7; mul.f32 %fh{i3}, %fh{i3}, %fw3;\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fh{i1}, %fh{i0};\n\
             \x20   cvt.rn.bf16x2.f32 %hb1, %fh{i3}, %fh{i2};\n\
             \x20   st.global.v2.b32 [%rd15 + {xn_off}], {{%hb0, %hb1}};\n"
        );
    }
    out.push_str("    @!%p5 bra L_W2HCNB_SKIP_INJ;\n");
    for oc in 0..4usize {
        let row_byte = oc * 16384;
        let _ = writeln!(out, "    add.u64 %rd24, %rd23, {row_byte};");
        for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
            let i0 = c * 4;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            let _ = write!(
                out,
                "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd24 + {b_off}];\n\
                 \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; fma.rn.f32 %fi{oc}, %fw0, %fh{i0}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; fma.rn.f32 %fi{oc}, %fw1, %fh{i1}, %fi{oc};\n\
                 \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; fma.rn.f32 %fi{oc}, %fw2, %fh{i2}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; fma.rn.f32 %fi{oc}, %fw3, %fh{i3}, %fi{oc};\n"
            );
        }
    }
    out.push_str("L_W2HCNB_SKIP_INJ:\n    @!%p6 bra L_W2HCNB_NEXT;\n");
    for (c, (xq_off, xs_off)) in [(0usize, 0usize), (256, 32), (512, 64), (768, 96)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    abs.f32 %fmax, %fh{i0};\n\
             \x20   abs.f32 %ft, %fh{i1}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i2}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i3}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fsq, %hs0;\n\
             \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \x20   mov.f32 %finv, 0.0;\n\
             \x20   @%p_nz rcp.rn.f32 %finv, %fsq;\n\
             \x20   mul.rn.f32 %fh{i0}, %fh{i0}, %finv; mul.rn.f32 %fh{i1}, %fh{i1}, %finv;\n\
             \x20   mul.rn.f32 %fh{i2}, %fh{i2}, %finv; mul.rn.f32 %fh{i3}, %fh{i3}, %finv;\n"
        );
        emit_quant_e2m1_nibble(out, &format!("%fh{i0}"), "%q0");
        emit_quant_e2m1_nibble(out, &format!("%fh{i1}"), "%q1");
        emit_quant_e2m1_nibble(out, &format!("%fh{i2}"), "%q2");
        emit_quant_e2m1_nibble(out, &format!("%fh{i3}"), "%q3");
        let _ = write!(
            out,
            "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \x20   shl.b32 %q2, %q2, 8; shl.b32 %q3, %q3, 12; or.b32 %q2, %q2, %q3;\n\
             \x20   or.b32 %q0, %q0, %q2;\n\
             \x20   cvt.u16.u32 %hu_out, %q0;\n\
             \x20   st.global.u16 [%rd18 + {xq_off}], %hu_out;\n\
             \x20   cvt.u32.u16 %r14, %he0;\n\
             \x20   @%p_s0 st.global.u8 [%rd20 + {xs_off}], %r14;\n"
        );
    }
    out.push_str(
        "L_W2HCNB_NEXT:\n\
             bar.sync 0;\n\
             add.u64 %rd14, %rd14, 8192;\n\
             add.u64 %rd15, %rd15, 4096;\n\
             add.u64 %rd17, %rd17, 4096;\n\
             add.u64 %rd18, %rd18, 1024;\n\
             add.u64 %rd20, %rd20, 128;\n\
             add.u64 %rd22, %rd22, 4;\n\
             add.u64 %rd23, %rd23, 4096;\n\
             add.u32 %r4, %r4, 1;\n\
             bra L_W2HCNB_LOOP;\n\
         L_W2HCNB_DONE:\n\
             @!%p5 bra L_W2HCNB_EXIT;\n",
    );
    for oc in 0..4usize {
        let _ = write!(
            out,
            "    shfl.sync.bfly.b32 %ft, %fi{oc}, 16, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  8, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  4, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  2, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  1, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p3, %r8, 0;\n\
             @!%p3 bra L_W2HCNB_INJSYNC;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
             st.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCNB_INJSYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r6, 0; @%p4 bra L_W2HCNB_EXIT;\n\
             ld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
             st.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCNB_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 24. `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_bf16xn_f32` (w2-r28 R28.4)
/// Paired reader for `sm120_w2_hc_combine_norm_nvfp4_inj_bf16xn_f32`: reads L2-resident `BF16` `d_xn`!
fn emit_mxf4_hc_up_gate_mix_64x64_k256_bf16xn(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 24. sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_bf16xn_f32 (w2-r28 R28.4, BF16 xn)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_bf16xn_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .reg .pred %p<12>, %p_sc, %p_m<4>;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szxs, %r_szw, %r_szws, %r_st, %r_c;\n\
             .reg .u64  %rd<12>, %rd_gw, %rd_gws, %rd_wc_str, %rd_wsc_str, %rd_xn, %rd_h4, %rdt<6>;\n\
             .reg .f32  %fa<16>, %fg<16>, %fsc2, %fx, %ft;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd_xn, [p_xn]; ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H];\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 6;\n\
             setp.ge.u32 %p0, %r15, %r10; @%p0 bra L_W2HCB64_EXIT;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             add.u32 %r20, %r15, %r17; setp.lt.u32 %p1, %r20, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r21, %r10, 1; min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd0, %rdt0;\n\
             mov.u64 %rdt1, s_x; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rdt0 +  0], 16, %r_szx;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rdt0 + 64], 16, %r_szx;\n\
             setp.lt.u32 %p_sc, %r0, 128;\n\
             and.b32 %r22, %r0, 63; shr.u32 %r23, %r0, 6;\n\
             shl.b32 %r_ss_off, %r23, 9; shl.b32 %rt0, %r22, 3; add.u32 %r_ss_off, %r_ss_off, %rt0;\n\
             add.u32 %r24, %r15, %r22; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd1, %rdt0;\n\
             mov.u64 %rdt1, s_xs; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rdt0], 8, %r_szxs;\n\
             sub.u32 %r21, %r11, 1;\n\
             add.u32 %r20, %r16, %r17; setp.lt.u32 %p1, %r20, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gw, %rd2, %rdt0;\n\
             add.u32 %r24, %r16, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gws, %rd3, %rdt0;\n\
             cvt.u64.u32 %rd_wc_str, %r11; shl.b64 %rd_wc_str, %rd_wc_str, 7;\n\
             cvt.u64.u32 %rd_wsc_str, %r11; shl.b64 %rd_wsc_str, %rd_wsc_str, 4;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             mov.u64 %rdt1, s_w; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             mov.u64 %rdt1, s_ws; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n\
             add.u32 %r33, %r16, %r25; add.u32 %r33, %r33, %r3;\n\
             add.u32 %r34, %r33, 8;\n\
             setp.lt.u32 %p4, %r33, %r11; setp.lt.u32 %p5, %r34, %r11;\n\
             shl.b32 %rt0, %r4, 1; add.u32 %r35, %r15, %r26; add.u32 %r35, %r35, %rt0;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_c, 0; mov.u32 %r_st, 0;\n\
         L_W2HCB64_C:\n\
             add.u32 %rt0, %r_c, 1; setp.lt.u32 %p6, %rt0, 4;\n\
             @!%p6 bra L_W2HCB64_COMP;\n\
             add.u64 %rd_gw,  %rd_gw,  %rd_wc_str;\n\
             add.u64 %rd_gws, %rd_gws, %rd_wsc_str;\n\
             xor.b32 %rt1, %r_st, 1;\n\
             shl.b32 %rt2, %rt1, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_w; add.u64 %rdt1, %rdt0, %rdt1;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             shl.b32 %rt2, %rt1, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_ws; add.u64 %rdt1, %rdt0, %rdt1;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
         L_W2HCB64_COMP:\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0;");
    }
    for half in 0..2usize {
        let x_half = half * 4096;
        let xs_half = half * 512;
        for ks2 in 0..2usize {
            let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
            let s_off = xs_half + ks2 * 4;
            let _ = writeln!(
                out,
                "    mov.u64 %rdt0, s_x; add.u32 %rt0, %r28, {ca}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %r28, {cb}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r29; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
                 \x20   ld.shared.b32 %b2, [%rdt1 +  512]; ld.shared.b32 %b3, [%rdt2 +  512]; ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
                 \x20   ld.shared.b32 %b4, [%rdt1 + 1024]; ld.shared.b32 %b5, [%rdt2 + 1024]; ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
                 \x20   ld.shared.b32 %b6, [%rdt1 + 1536]; ld.shared.b32 %b7, [%rdt2 + 1536]; ld.shared.b32 %sfb3, [%rdt3 + {s3}];\n\
                 \x20   shl.b32 %rt1, %r_st, 13; add.u32 %rt1, %rt1, %r31; add.u32 %rt1, %rt1, {x_half};\n\
                 \x20   mov.u64 %rdt0, s_w; add.u32 %rt0, %rt1, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %rt1, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   shl.b32 %rt1, %r_st, 10; add.u32 %rt1, %rt1, %r32; mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %rt1; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
                 \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
                 \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg0,  %fg1,  %fg2,  %fg3}},  {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%fg0,  %fg1,  %fg2,  %fg3}},  %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg4,  %fg5,  %fg6,  %fg7}},  {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%fg4,  %fg5,  %fg6,  %fg7}},  %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg8,  %fg9,  %fg10, %fg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%fg8,  %fg9,  %fg10, %fg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg12, %fg13, %fg14, %fg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%fg12, %fg13, %fg14, %fg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};",
                s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
            );
        }
    }
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_W2HCB64_BM{bm}_R1;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c0}, %fg{c0}, %fsc2; mul.f32 %ft, %fg{c0}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.u32 %rt2, 0; @%p4 ld.global.nc.u16 %rt2, [%rdt0 +  0]; shl.b32 %rt2, %rt2, 16; mov.b32 %fx, %rt2; fma.rn.f32 %fa{c0}, %ft, %fx, %fa{c0};\n\
             \x20   mul.rn.f32 %fg{c2}, %fg{c2}, %fsc2; mul.f32 %ft, %fg{c2}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.u32 %rt2, 0; @%p5 ld.global.nc.u16 %rt2, [%rdt0 + 16]; shl.b32 %rt2, %rt2, 16; mov.b32 %fx, %rt2; fma.rn.f32 %fa{c2}, %ft, %fx, %fa{c2};\n\
             L_W2HCB64_BM{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_W2HCB64_BM{bm}_DN;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c1}, %fg{c1}, %fsc2; mul.f32 %ft, %fg{c1}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.u32 %rt2, 0; @%p4 ld.global.nc.u16 %rt2, [%rdt0 +  0]; shl.b32 %rt2, %rt2, 16; mov.b32 %fx, %rt2; fma.rn.f32 %fa{c1}, %ft, %fx, %fa{c1};\n\
             \x20   mul.rn.f32 %fg{c3}, %fg{c3}, %fsc2; mul.f32 %ft, %fg{c3}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.u32 %rt2, 0; @%p5 ld.global.nc.u16 %rt2, [%rdt0 + 16]; shl.b32 %rt2, %rt2, 16; mov.b32 %fx, %rt2; fma.rn.f32 %fa{c3}, %ft, %fx, %fa{c3};\n\
             L_W2HCB64_BM{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    @!%p6 bra L_W2HCB64_STORE;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             add.u32 %r_c, %r_c, 1;\n\
             bra L_W2HCB64_C;\n\
         L_W2HCB64_STORE:\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_W2HCB64_ST{bm}_R1;\n\
             \x20   mul.rn.f32 %fa{c0}, %fa{c0}, 0.25; mul.rn.f32 %fa{c2}, %fa{c2}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c2};\n\
             L_W2HCB64_ST{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_W2HCB64_ST{bm}_DN;\n\
             \x20   mul.rn.f32 %fa{c1}, %fa{c1}, 0.25; mul.rn.f32 %fa{c3}, %fa{c3}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c3};\n\
             L_W2HCB64_ST{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_W2HCB64_EXIT:\n    ret;\n}\n\n");
}

/// 24. `sm120_w2_hc_combine_norm_nvfp4_inj_noxn_f32` (w2-r30 R30.1, STRICT 0-ULP FP32!)
/// Identical to `sm120_w2_hc_combine_norm_nvfp4_inj_f32` EXCEPT:
/// - Eliminates writing the 67.1 MiB `d_xn` buffer completely (saves 5.43 GB HBM writes across 81 HC blocks!).
/// - Writes only `d_inv_rms[m, 4]` (32 KiB total, aliased inside `self.d_xn[0..m*16]`, zero new VRAM!).
/// - Uses `.ca.L2::256B` loads + `.wb` L2-allocating stores on `d_h` so `d_h` (64 MiB < 96 MiB L2)
///   stays L2-resident directly into paired `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_noxn_f32`!
fn emit_hc_combine_norm_nvfp4_inj_noxn(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 24. sm120_w2_hc_combine_norm_nvfp4_inj_noxn_f32 (w2-r30 R30.1, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_hc_combine_norm_nvfp4_inj_noxn_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_blk,\n\
             .param .u64 p_inj_in,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_inv_rms,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w_inj,\n\
             .param .u64 p_o_inj,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_do_combine,\n\
             .param .u32 p_has_inj\n\
         ) {\n\
             .shared .align 16 .f32 s_warp[16];\n\
             .reg .pred %p<8>, %p_nz, %p_s0, %pq;\n\
             .reg .b16 %he0, %hs0, %hs1, %hu_out;\n\
             .reg .b32 %hf0;\n\
             .reg .u32 %r<24>, %q<4>, %rsb;\n\
             .reg .u64 %rd<26>;\n\
             .reg .f32 %fh<16>, %fb<16>, %fi<4>, %fw<4>, %f<10>;\n\
             .reg .f32 %fmax, %ft, %fa_q, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_blk];\n\
             ld.param.u64 %rd2, [p_inj_in];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_inv_rms];\n\
             ld.param.u64 %rd5, [p_xq];\n\
             ld.param.u64 %rd6, [p_xs];\n\
             ld.param.u64 %rd7, [p_w_inj];\n\
             ld.param.u64 %rd8, [p_o_inj];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r2, [p_do_combine];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r5, %ctaid.x;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5;\n\
             and.b32 %r8, %r6, 31;\n\
             and.b32 %r9, %r6, 3;\n\
             setp.eq.u32 %p_s0, %r9, 0;\n\
             setp.ne.u32 %p0, %r2, 0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             setp.ne.u64 %p5, %rd7, 0;\n\
             setp.ne.u64 %p6, %rd5, 0;\n\
             mov.f32 %fzero, 0.0;\n\
             mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;\n\
             @!%p0 bra L_W2HCNX_NOBLK;\n\
             cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 13;\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd11, %rd11, 4;\n\
             add.u64 %rd10, %rd10, %rd11; add.u64 %rd10, %rd1, %rd10;\n\
             ld.global.cs.L2::256B.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];\n\
             ld.global.cs.L2::256B.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];\n\
         L_W2HCNX_NOBLK:\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 15;\n\
             cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 4;\n\
             add.u64 %rd12, %rd12, %rd13;\n\
             add.u64 %rd14, %rd0, %rd12;\n\
             cvt.u64.u32 %rd15, %r5; shl.b64 %rd15, %rd15, 4; add.u64 %rd15, %rd4, %rd15;\n\
             cvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 3;\n\
             add.u64 %rd17, %rd3, %rd16;\n\
             cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 12;\n\
             cvt.u64.u32 %rd19, %r6; shl.b64 %rd19, %rd19, 1;\n\
             add.u64 %rd18, %rd18, %rd19; add.u64 %rd18, %rd5, %rd18;\n\
             cvt.u64.u32 %rd20, %r5; shl.b64 %rd20, %rd20, 9;\n\
             shr.u32 %r10, %r6, 2; cvt.u64.u32 %rd21, %r10;\n\
             add.u64 %rd20, %rd20, %rd21; add.u64 %rd20, %rd6, %rd20;\n\
             cvt.u64.u32 %rd22, %r5; shl.b64 %rd22, %rd22, 4; add.u64 %rd22, %rd2, %rd22;\n\
             add.u64 %rd23, %rd7, %rd16;\n\
             mov.u32 %r4, 0;\n\
         L_W2HCNX_LOOP:\n\
             setp.ge.u32 %p2, %r4, 4;\n\
             @%p2 bra L_W2HCNX_DONE;\n\
             mov.f32 %f8, 1.0;\n\
             @!%p0 bra L_W2HCNX_NOINJ;\n\
             @!%p1 bra L_W2HCNX_NOINJ;\n\
             ld.global.nc.f32 %f8, [%rd22];\n\
         L_W2HCNX_NOINJ:\n\
             ld.global.ca.L2::256B.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd14 +    0];\n\
             ld.global.ca.L2::256B.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd14 + 2048];\n\
             ld.global.ca.L2::256B.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd14 + 4096];\n\
             ld.global.ca.L2::256B.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd14 + 6144];\n\
             @!%p0 bra L_W2HCNX_SQ;\n\
             fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;\n\
             fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;\n\
             st.global.wb.v4.f32 [%rd14 +    0], {%fh0,  %fh1,  %fh2,  %fh3};\n\
             fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;\n\
             fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;\n\
             st.global.wb.v4.f32 [%rd14 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};\n\
             fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;\n\
             fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;\n\
             st.global.wb.v4.f32 [%rd14 + 4096], {%fh8,  %fh9,  %fh10, %fh11};\n\
             fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;\n\
             fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;\n\
             st.global.wb.v4.f32 [%rd14 + 6144], {%fh12, %fh13, %fh14, %fh15};\n\
         L_W2HCNX_SQ:\n\
             mul.f32 %f0, %fh0, %fh0;\n\
             fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;\n\
             fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;\n\
             fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;\n\
             fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p3, %r8, 0;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 2; add.u64 %rd24, %rd24, %rd25;\n\
             @%p3 st.shared.f32 [%rd24], %f0;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];\n\
             ld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3A000000;\n\
             add.f32 %f3, %f3, %f9;\n\
             rsqrt.approx.f32 %f7, %f3;\n\
             setp.eq.u32 %p4, %r6, 0;\n\
             @%p4 st.global.f32 [%rd15], %f7;\n",
    );
    for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd17 + {b_off}];\n\
             \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; add.f32 %fw0, %fw0, 1.0; mul.f32 %fh{i0}, %fh{i0}, %f7; mul.f32 %fh{i0}, %fh{i0}, %fw0;\n\
             \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; add.f32 %fw1, %fw1, 1.0; mul.f32 %fh{i1}, %fh{i1}, %f7; mul.f32 %fh{i1}, %fh{i1}, %fw1;\n\
             \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; add.f32 %fw2, %fw2, 1.0; mul.f32 %fh{i2}, %fh{i2}, %f7; mul.f32 %fh{i2}, %fh{i2}, %fw2;\n\
             \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; add.f32 %fw3, %fw3, 1.0; mul.f32 %fh{i3}, %fh{i3}, %f7; mul.f32 %fh{i3}, %fh{i3}, %fw3;\n"
        );
    }
    out.push_str("    @!%p5 bra L_W2HCNX_SKIP_INJ;\n");
    for oc in 0..4usize {
        let row_byte = oc * 16384;
        let _ = writeln!(out, "    add.u64 %rd24, %rd23, {row_byte};");
        for (c, b_off) in [0usize, 1024, 2048, 3072].iter().enumerate() {
            let i0 = c * 4;
            let i1 = i0 + 1;
            let i2 = i0 + 2;
            let i3 = i0 + 3;
            let _ = write!(
                out,
                "    ld.global.nc.v2.u32 {{%r11, %r12}}, [%rd24 + {b_off}];\n\
                 \x20   shl.b32 %r13, %r11, 16; mov.b32 %fw0, %r13; fma.rn.f32 %fi{oc}, %fw0, %fh{i0}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fw1, %r13; fma.rn.f32 %fi{oc}, %fw1, %fh{i1}, %fi{oc};\n\
                 \x20   shl.b32 %r13, %r12, 16; mov.b32 %fw2, %r13; fma.rn.f32 %fi{oc}, %fw2, %fh{i2}, %fi{oc};\n\
                 \x20   and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fw3, %r13; fma.rn.f32 %fi{oc}, %fw3, %fh{i3}, %fi{oc};\n"
            );
        }
    }
    out.push_str("L_W2HCNX_SKIP_INJ:\n    @!%p6 bra L_W2HCNX_NEXT;\n");
    for (c, (xq_off, xs_off)) in [(0usize, 0usize), (256, 32), (512, 64), (768, 96)].iter().enumerate() {
        let i0 = c * 4;
        let i1 = i0 + 1;
        let i2 = i0 + 2;
        let i3 = i0 + 3;
        let _ = write!(
            out,
            "    abs.f32 %fmax, %fh{i0};\n\
             \x20   abs.f32 %ft, %fh{i1}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i2}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   abs.f32 %ft, %fh{i3}; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 2, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fmax, 1, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ft;\n\
             \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
             \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
             \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
             \x20   cvt.f32.f16 %fsq, %hs0;\n\
             \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
             \x20   mov.f32 %finv, 0.0;\n\
             \x20   @%p_nz rcp.rn.f32 %finv, %fsq;\n\
             \x20   mul.rn.f32 %fh{i0}, %fh{i0}, %finv;\n\
             \x20   mul.rn.f32 %fh{i1}, %fh{i1}, %finv;\n\
             \x20   mul.rn.f32 %fh{i2}, %fh{i2}, %finv;\n\
             \x20   mul.rn.f32 %fh{i3}, %fh{i3}, %finv;\n"
        );
        emit_quant_e2m1_nibble(out, &format!("%fh{i0}"), "%q0");
        emit_quant_e2m1_nibble(out, &format!("%fh{i1}"), "%q1");
        emit_quant_e2m1_nibble(out, &format!("%fh{i2}"), "%q2");
        emit_quant_e2m1_nibble(out, &format!("%fh{i3}"), "%q3");
        let _ = write!(
            out,
            "    shl.b32 %q1, %q1, 4; or.b32 %q0, %q0, %q1;\n\
             \x20   shl.b32 %q2, %q2, 8; shl.b32 %q3, %q3, 12; or.b32 %q2, %q2, %q3;\n\
             \x20   or.b32 %q0, %q0, %q2;\n\
             \x20   cvt.u16.u32 %hu_out, %q0;\n\
             \x20   st.global.u16 [%rd18 + {xq_off}], %hu_out;\n\
             \x20   cvt.u32.u16 %r14, %he0;\n\
             \x20   @%p_s0 st.global.u8 [%rd20 + {xs_off}], %r14;\n"
        );
    }
    out.push_str(
        "L_W2HCNX_NEXT:\n\
             bar.sync 0;\n\
             add.u64 %rd14, %rd14, 8192;\n\
             add.u64 %rd15, %rd15, 4;\n\
             add.u64 %rd17, %rd17, 4096;\n\
             add.u64 %rd18, %rd18, 1024;\n\
             add.u64 %rd20, %rd20, 128;\n\
             add.u64 %rd22, %rd22, 4;\n\
             add.u64 %rd23, %rd23, 4096;\n\
             add.u32 %r4, %r4, 1;\n\
             bra L_W2HCNX_LOOP;\n\
         L_W2HCNX_DONE:\n\
             @!%p5 bra L_W2HCNX_EXIT;\n",
    );
    for oc in 0..4usize {
        let _ = write!(
            out,
            "    shfl.sync.bfly.b32 %ft, %fi{oc}, 16, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  8, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  4, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  2, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n\
             \x20   shfl.sync.bfly.b32 %ft, %fi{oc},  1, 0x1f, 0xffffffff; add.f32 %fi{oc}, %fi{oc}, %ft;\n"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p3, %r8, 0;\n\
             @!%p3 bra L_W2HCNX_INJSYNC;\n\
             mov.u64 %rd24, s_warp; cvt.u64.u32 %rd25, %r7; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;\n\
             st.shared.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCNX_INJSYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r6, 0;\n\
             @%p4 bra L_W2HCNX_EXIT;\n\
             ld.shared.v4.f32 {%fi0, %fi1, %fi2, %fi3}, [s_warp +  0];\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 16];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 32];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             ld.shared.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [s_warp + 48];\n\
             add.f32 %fi0, %fi0, %fw0; add.f32 %fi1, %fi1, %fw1; add.f32 %fi2, %fi2, %fw2; add.f32 %fi3, %fi3, %fw3;\n\
             cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 4; add.u64 %rd24, %rd8, %rd24;\n\
             st.global.v4.f32 [%rd24], {%fi0, %fi1, %fi2, %fi3};\n\
         L_W2HCNX_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 25. `sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_noxn_f32` (w2-r30 R30.1, STRICT 0-ULP FP32!)
/// Paired reader for `sm120_w2_hc_combine_norm_nvfp4_inj_noxn_f32`: reads L2-resident `d_h`
/// (64 MiB < 96 MiB L2!) + `d_inv_rms[m, 4]` (32 KiB L1 hit) + `hc_norm_bf16[4, H]` (16 KiB L1 hit)
/// and applies exact `(h * inv_rms) * (w + 1.0)` in registers (0-ULP bit-identical to `d_xn`!).
fn emit_mxf4_hc_up_gate_mix_64x64_k256_noxn(out: &mut String) {
    let lbl = "W2HCU64NX";
    let _ = write!(
        out,
        "\n// ============================================================================\n\
         // 25. sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_noxn_f32 (w2-r30 R30.1, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_hc_up_gate_mix_64x64_k256_noxn_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_h,\n\
             .param .u64 p_inv_rms,\n\
             .param .u64 p_hc_norm,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H\n\
         )\n\
         {{\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .reg .pred %p<12>, %p_sc, %p_m<4>;\n\
             .reg .b16  %hw0, %hw1;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szxs, %r_szw, %r_szws, %r_st, %r_c;\n\
             .reg .u64  %rd<12>, %rd_gw, %rd_gws, %rd_wc_str, %rd_wsc_str, %rd_h, %rd_inv, %rd_wn, %rd_h4, %rdt<6>;\n\
             .reg .f32  %fa<16>, %fg<16>, %fsc2, %fx, %ft, %fwn0, %fwn1, %finv;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd_h, [p_h];\n\
             ld.param.u64 %rd_inv, [p_inv_rms];\n\
             ld.param.u64 %rd_wn, [p_hc_norm];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 6;\n\
             setp.ge.u32 %p0, %r15, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             add.u32 %r20, %r15, %r17; setp.lt.u32 %p1, %r20, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r21, %r10, 1; min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd0, %rdt0;\n\
             mov.u64 %rdt1, s_x; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rdt0 +  0], 16, %r_szx;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rdt0 + 64], 16, %r_szx;\n\
             setp.lt.u32 %p_sc, %r0, 128;\n\
             and.b32 %r22, %r0, 63; shr.u32 %r23, %r0, 6;\n\
             shl.b32 %r_ss_off, %r23, 9; shl.b32 %rt0, %r22, 3; add.u32 %r_ss_off, %r_ss_off, %rt0;\n\
             add.u32 %r24, %r15, %r22; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd1, %rdt0;\n\
             mov.u64 %rdt1, s_xs; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rdt0], 8, %r_szxs;\n\
             sub.u32 %r21, %r11, 1;\n\
             add.u32 %r20, %r16, %r17; setp.lt.u32 %p1, %r20, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gw, %rd2, %rdt0;\n\
             add.u32 %r24, %r16, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gws, %rd3, %rdt0;\n\
             cvt.u64.u32 %rd_wc_str, %r11; shl.b64 %rd_wc_str, %rd_wc_str, 7;\n\
             cvt.u64.u32 %rd_wsc_str, %r11; shl.b64 %rd_wsc_str, %rd_wsc_str, 4;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             mov.u64 %rdt1, s_w; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             mov.u64 %rdt1, s_ws; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n\
             add.u32 %r33, %r16, %r25; add.u32 %r33, %r33, %r3;\n\
             add.u32 %r34, %r33, 8;\n\
             setp.lt.u32 %p4, %r33, %r11; setp.lt.u32 %p5, %r34, %r11;\n\
             shl.b32 %rt0, %r4, 1; add.u32 %r35, %r15, %r26; add.u32 %r35, %r35, %rt0;\n"
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = write!(
        out,
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_c, 0;\n\
             mov.u32 %r_st, 0;\n\
         L_{lbl}_C:\n\
             add.u32 %rt0, %r_c, 1;\n\
             setp.lt.u32 %p6, %rt0, 4;\n\
             @!%p6 bra L_{lbl}_COMP;\n\
             add.u64 %rd_gw,  %rd_gw,  %rd_wc_str;\n\
             add.u64 %rd_gws, %rd_gws, %rd_wsc_str;\n\
             xor.b32 %rt1, %r_st, 1;\n\
             shl.b32 %rt2, %rt1, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_w; add.u64 %rdt1, %rdt0, %rdt1;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global.L2::256B [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             shl.b32 %rt2, %rt1, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_ws; add.u64 %rdt1, %rdt0, %rdt1;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
         L_{lbl}_COMP:\n\
             mul.wide.u32 %rdt0, %r_c, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd_wn, %rdt0;\n\
             mov.f32 %fwn0, 1.0;\n\
             @%p4 ld.global.nc.u16 %hw0, [%rdt0 +  0];\n\
             @%p4 cvt.u32.u16 %rt0, %hw0; @%p4 shl.b32 %rt0, %rt0, 16; @%p4 mov.b32 %fwn0, %rt0; @%p4 add.f32 %fwn0, %fwn0, 1.0;\n\
             mov.f32 %fwn1, 1.0;\n\
             @%p5 ld.global.nc.u16 %hw1, [%rdt0 + 16];\n\
             @%p5 cvt.u32.u16 %rt0, %hw1; @%p5 shl.b32 %rt0, %rt0, 16; @%p5 mov.b32 %fwn1, %rt0; @%p5 add.f32 %fwn1, %fwn1, 1.0;\n"
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0;");
    }
    for half in 0..2usize {
        let x_half = half * 4096;
        let xs_half = half * 512;
        for ks2 in 0..2usize {
            let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
            let s_off = xs_half + ks2 * 4;
            let _ = writeln!(
                out,
                "    mov.u64 %rdt0, s_x; add.u32 %rt0, %r28, {ca}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %r28, {cb}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r29; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
                 \x20   ld.shared.b32 %b2, [%rdt1 +  512]; ld.shared.b32 %b3, [%rdt2 +  512]; ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
                 \x20   ld.shared.b32 %b4, [%rdt1 + 1024]; ld.shared.b32 %b5, [%rdt2 + 1024]; ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
                 \x20   ld.shared.b32 %b6, [%rdt1 + 1536]; ld.shared.b32 %b7, [%rdt2 + 1536]; ld.shared.b32 %sfb3, [%rdt3 + {s3}];\n\
                 \x20   shl.b32 %rt1, %r_st, 13; add.u32 %rt1, %rt1, %r31; add.u32 %rt1, %rt1, {x_half};\n\
                 \x20   mov.u64 %rdt0, s_w; add.u32 %rt0, %rt1, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %rt1, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   shl.b32 %rt1, %r_st, 10; add.u32 %rt1, %rt1, %r32; mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %rt1; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
                 \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
                 \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg0,  %fg1,  %fg2,  %fg3}},  {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%fg0,  %fg1,  %fg2,  %fg3}},  %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg4,  %fg5,  %fg6,  %fg7}},  {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%fg4,  %fg5,  %fg6,  %fg7}},  %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg8,  %fg9,  %fg10, %fg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%fg8,  %fg9,  %fg10, %fg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg12, %fg13, %fg14, %fg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%fg12, %fg13, %fg14, %fg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};",
                s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
            );
        }
    }
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_{lbl}_BM{bm}_R1;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   cvt.u64.u32 %rdt2, %rt1; shl.b64 %rdt2, %rdt2, 2; add.u64 %rdt2, %rd_inv, %rdt2; ld.global.nc.f32 %finv, [%rdt2];\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_h, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c0}, %fg{c0}, %fsc2; mul.f32 %ft, %fg{c0}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 ld.global.ca.L2::256B.f32 %fx, [%rdt0 +  0]; mul.f32 %fx, %fx, %finv; mul.f32 %fx, %fx, %fwn0; fma.rn.f32 %fa{c0}, %ft, %fx, %fa{c0};\n\
             \x20   mul.rn.f32 %fg{c2}, %fg{c2}, %fsc2; mul.f32 %ft, %fg{c2}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 ld.global.ca.L2::256B.f32 %fx, [%rdt0 + 32]; mul.f32 %fx, %fx, %finv; mul.f32 %fx, %fx, %fwn1; fma.rn.f32 %fa{c2}, %ft, %fx, %fa{c2};\n\
             L_{lbl}_BM{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_{lbl}_BM{bm}_DN;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   cvt.u64.u32 %rdt2, %rt1; shl.b64 %rdt2, %rdt2, 2; add.u64 %rdt2, %rd_inv, %rdt2; ld.global.nc.f32 %finv, [%rdt2];\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_h, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c1}, %fg{c1}, %fsc2; mul.f32 %ft, %fg{c1}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 ld.global.ca.L2::256B.f32 %fx, [%rdt0 +  0]; mul.f32 %fx, %fx, %finv; mul.f32 %fx, %fx, %fwn0; fma.rn.f32 %fa{c1}, %ft, %fx, %fa{c1};\n\
             \x20   mul.rn.f32 %fg{c3}, %fg{c3}, %fsc2; mul.f32 %ft, %fg{c3}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 ld.global.ca.L2::256B.f32 %fx, [%rdt0 + 32]; mul.f32 %fx, %fx, %finv; mul.f32 %fx, %fx, %fwn1; fma.rn.f32 %fa{c3}, %ft, %fx, %fa{c3};\n\
             L_{lbl}_BM{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = write!(
        out,
        "    @!%p6 bra L_{lbl}_STORE;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             add.u32 %r_c, %r_c, 1;\n\
             bra L_{lbl}_C;\n\
         L_{lbl}_STORE:\n"
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_{lbl}_ST{bm}_R1;\n\
             \x20   mul.rn.f32 %fa{c0}, %fa{c0}, 0.25; mul.rn.f32 %fa{c2}, %fa{c2}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c2};\n\
             L_{lbl}_ST{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_{lbl}_ST{bm}_DN;\n\
             \x20   mul.rn.f32 %fa{c1}, %fa{c1}, 0.25; mul.rn.f32 %fa{c3}, %fa{c3}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c3};\n\
             L_{lbl}_ST{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = write!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n\n");
}

/// 26. `sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_bm{16,32}_f32` (w2-r36, strict 0-ULP == bm8)
/// Grid: `(N/16 + (N_inj>0?1:0), ceil(M/BM), 8)`, Block: `(128, 1, 1)`.
/// Amortizes NVFP4/BF16 weights and dequants 2x (`BM=16`) or 4x (`BM=32`) while preserving exact
/// sk8 atomic barrier and flat row-major `[M, 256]` F16 output.
fn emit_hc_down_bn16_sk8_fused_f16_bm(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    assert!(bm == 16 || bm == 32);
    let n_halves = bm / 8;
    let r6_shl = if bm == 16 { 4 } else { 5 };
    let sx_bytes = bm * 1024;
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 26. {sym} (w2-r36, strict 0-ULP BM={bm})\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u64 p_out_f16,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_x[{sx_bytes}];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %p_inj, %p_inv, %p_even, %p_ld<4>, %p_h<4>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %r_swz;\n\
             .reg .u64  %rd<30>, %rd_xld, %rd_xstep, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1;\n\
             .reg .f32  %fa<16>, %fb<4>, %fx<4>, %fv0, %fv1, %ft0, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {r6_shl};\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;"
    );
    for h in 0..n_halves {
        let h8 = h * 8;
        let _ = writeln!(
            out,
            "    setp.gt.u32 %p_h{h}, %r24, {h8};\n\
             \x20   add.u32 %r46, %r34, {h8}; setp.lt.u32 %p_ld{h}, %r46, %r24;"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 5;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10;\n\
         \x20   mov.u64 %rd26, s_x;\n\
         \x20   shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;"
    );
    for i in 0..(n_halves * 4) {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    @%p_inj bra L_{lbl}_INJ_SETUP;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
         \x20   mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
         \x20   mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
         \x20   mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
         \x20   mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         L_{lbl}_NV_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
         \x20   add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd21];\n\
         \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd22];\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
         \x20   add.u64 %rd21, %rd7, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9  ld.global.cs.b16 %hsa, [%rd21];\n\
         \x20   @%p10 ld.global.cs.b16 %hsb, [%rd22];\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for h in 0..n_halves {
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_{lbl}_NV_SXDN;\n    add.u64 %rd24, %rd24, %rd_xstep;");
        }
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = h * 8192 + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{h} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{h} cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{h} cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "L_{lbl}_NV_SXDN:\n\
         \x20   bar.sync 0;\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for h in 0..n_halves {
            let (a0, a1, a2, a3) = (h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3);
            let off = h * 8192;
            let pr = if h == 0 { String::new() } else { format!("@%p_h{h} ") };
            let _ = writeln!(
                out,
                "    {pr}ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {off}];\n\
                 \x20   {pr}mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_{lbl}_NV_KB;\n\
         L_{lbl}_INJ_SETUP:\n\
         \x20   mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
         \x20   add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
         \x20   setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
         \x20   shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
         \x20   mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_{lbl}_BF_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 +  0];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 16];\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for h in 0..n_halves {
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_{lbl}_BF_SXDN;\n    add.u64 %rd24, %rd24, %rd_xstep;");
        }
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = h * 8192 + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{h} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{h} cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{h} cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    let _ = writeln!(out, "L_{lbl}_BF_SXDN:\n    bar.sync 0;");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for h in 0..n_halves {
            let (a0, a1, a2, a3) = (h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3);
            let off = h * 8192;
            let pr = if h == 0 { String::new() } else { format!("@%p_h{h} ") };
            let _ = writeln!(
                out,
                "    {pr}ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {off}];\n\
                 \x20   {pr}mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 + 32];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 48];"
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;"
        );
        for h in 0..n_halves {
            let (a0, a1, a2, a3) = (h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3);
            let off = h * 8192;
            let pr = if h == 0 { String::new() } else { format!("@%p_h{h} ") };
            let _ = writeln!(
                out,
                "    {pr}ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {off}];\n\
                 \x20   {pr}mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_{lbl}_BF_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for h in 0..n_halves {
        let (a0, a1, a2, a3) = (h * 4, h * 4 + 1, h * 4 + 2, h * 4 + 3);
        let h8 = h * 8;
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_{lbl}_W0DONE;\n    bar.sync 0;");
        }
        let _ = writeln!(
            out,
            "    st.shared.v2.f32 [%rd9 +    0], {{%fa{a0}, %fa{a1}}};\n\
             \x20   st.shared.v2.f32 [%rd9 + 1024], {{%fa{a2}, %fa{a3}}};\n\
             \x20   bar.sync 0;\n\
             \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_RH_{h}_END;\n\
             \x20   ld.shared.v2.f32 {{%fa{a0}, %fa{a1}}}, [%rd10 +   0];\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 256];\n\
             \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 512];\n\
             \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [%rd10 + 768];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_RH_{h}_END;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9 st.global.f32 [%rd11], %fa{a0};\n\
             \x20   add.u32 %r38, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r38, %r24;\n\
             \x20   @%p4 add.u32 %r29, %r6, %r38;\n\
             \x20   @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             \x20   @%p4 cvt.u64.u32 %rd12, %r7;\n\
             \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             \x20   @%p4 shl.b64 %rd11, %rd11, 3;\n\
             \x20   @%p4 cvt.u64.u32 %rd12, %r31;\n\
             \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             \x20   @%p4 shl.b64 %rd11, %rd11, 2;\n\
             \x20   @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             \x20   and.pred %p5, %p4, %p9;\n\
             \x20   @%p5 st.global.f32 [%rd11], %fa{a1};\n\
             \x20   @%p_inj bra L_{lbl}_RH_{h}_END;\n\
             \x20   add.u64 %rd13, %rd10, 1024;\n\
             \x20   ld.shared.v2.f32 {{%fa{a2}, %fa{a3}}}, [%rd13 +   0];\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd13 + 256];\n\
             \x20   add.rn.f32 %fa{a2}, %fa{a2}, %fx0; add.rn.f32 %fa{a3}, %fa{a3}, %fx1;\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd13 + 512];\n\
             \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [%rd13 + 768];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             \x20   add.rn.f32 %fa{a2}, %fa{a2}, %fx0; add.rn.f32 %fa{a3}, %fa{a3}, %fx1;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p10 st.global.f32 [%rd11], %fa{a2};\n\
             \x20   @!%p4 bra L_{lbl}_RH_{h}_END;\n\
             \x20   add.u32 %r29, %r6, %r38;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p10 st.global.f32 [%rd11], %fa{a3};\n\
             L_{lbl}_RH_{h}_END:"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_W0DONE:\n\
         \x20   setp.eq.u32 %p2, %r1, 0;\n\
         \x20   @%p2 membar.gl;\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p5, %r0, 0; @%p5 bra L_{lbl}_CHK;\n\
         \x20   ld.param.u64 %rd21, [p_ctr];\n\
         \x20   mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
         \x20   mad.lo.u32 %r37, %r38, %r37, %r39;\n\
         \x20   cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
         \x20   atom.global.add.u32 %r40, [%rd21], 1;\n\
         \x20   st.shared.u32 [s_done], %r40;\n\
         \x20   setp.eq.u32 %p6, %r40, 7;\n\
         \x20   @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_{lbl}_CHK:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.u32 %r40, [s_done];\n\
         \x20   setp.ne.u32 %p6, %r40, 7; @%p6 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
         \x20   mov.u32 %r39, %ctaid.x;\n\
         \x20   @%p_inj bra L_{lbl}_RINJ;\n\
         \x20   shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
         \x20   shl.b32 %r43, %r39, 4; add.u32 %r43, %r43, %r42;\n\
         \x20   and.b32 %r46, %r42, 1; setp.eq.u32 %p_even, %r46, 0;\n\
         \x20   setp.gt.f32 %p_inv, %finv, 0.0;\n\
         \x20   ld.param.u64 %rd15, [p_out_f16];"
    );
    for h in 0..n_halves {
        let h8 = h * 8;
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_{lbl}_EXIT;");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r46, %r41, {h8};\n\
             \x20   setp.lt.u32 %p2, %r46, %r24; setp.lt.u32 %p3, %r43, %r11; and.pred %p2, %p2, %p3;\n\
             \x20   mov.f32 %fv0, 0.0;\n\
             \x20   @!%p2 bra L_{lbl}_PACK_{h};\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, %r43;\n\
             \x20   cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fb0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
             L_{lbl}_PACK_{h}:\n\
             \x20   shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   shl.b32 %r45, %r44, 9; shl.b32 %r47, %r43, 1; add.u32 %r45, %r45, %r47;\n\
             \x20   cvt.u64.u32 %rd16, %r45; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   and.pred %p3, %p_even, %p2;\n\
             \x20   @%p3 st.global.b32 [%rd16], %mb0;"
        );
    }
    let _ = writeln!(
        out,
        "    ret;\n\
         L_{lbl}_RINJ:\n\
         \x20   setp.ge.u32 %p2, %r0, 32; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
         \x20   setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.u64 %rd15, [p_out_inj];"
    );
    for h in 0..n_halves {
        let h8 = h * 8;
        let _ = writeln!(
            out,
            "    add.u32 %r46, %r41, {h8};\n\
             \x20   setp.ge.u32 %p3, %r46, %r24; @%p3 bra L_{lbl}_EXIT;\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, 256; add.u32 %r45, %r45, %r42;\n\
             \x20   cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fb0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fv0, %ft0, %ft0;\n\
             \x20   mul.lo.u32 %r45, %r44, %r30; add.u32 %r45, %r45, %r42;\n\
             \x20   cvt.u64.u32 %rd16, %r45; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   st.global.f32 [%rd16], %fv0;"
        );
    }
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// 27. `sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm32_qout_f32` (w2-r36, strict 0-ULP == bm8/bm16)
/// Grid: `(H/16, ceil(M/32), 1)`, Block: `(128, 1, 1)`, SMEM: `16,384 B`.
/// Pre-hoists `%rw0..15` + scales ONCE across 32 rows (4x weight reuse & 4x fewer dequants at M=33..64!).
fn emit_hc_up_from_f16_bn16_bm32_qout(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 27. sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm32_qout_f32 (w2-r36)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_hc_up_gate_mix_from_f16_bn16_bm32_qout_f32(\n\
             .param .u64 p_in_f16,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2_up,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[16384];\n\
             .reg .pred %p<14>, %p_v0, %p_v1, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq, %p_h1, %p_h2, %p_h3;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<46>, %rw<16>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %ft<4>, %fsc2, %fxv;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd_oxq, [p_oxq];\n\
             ld.param.u64 %rd_oxs, [p_oxs];\n\
             ld.param.f32 %fboost, [p_boost];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 5;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2HCUF32_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 32;\n\
             setp.gt.u32 %p_h1, %r24, 8;\n\
             setp.gt.u32 %p_h2, %r24, 16;\n\
             setp.gt.u32 %p_h3, %r24, 24;\n\
             mov.u32 %r0, %tid.x;\n\
             setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
             setp.ne.u64 %p_out, %rd4, 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7; add.u32 %r40, %r18, 8;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8,   %r18; shl.b64 %rd8,   %rd8,   7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8,   %rd1, %rd8;   add.u64 %rd8,   %rd8,   %rd9;\n\
             cvt.u64.u32 %rd_w1, %r40; shl.b64 %rd_w1, %rd_w1, 7; add.u64 %rd_w1, %rd1, %rd_w1; add.u64 %rd_w1, %rd_w1, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10,  %r18; shl.b64 %rd10,  %rd10,  4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10,  %rd2, %rd10;  add.u64 %rd10,  %rd10,  %rd9;\n\
             cvt.u64.u32 %rd_s1, %r40; shl.b64 %rd_s1, %rd_s1, 4; add.u64 %rd_s1, %rd2, %rd_s1; add.u64 %rd_s1, %rd_s1, %rd9;\n\
             mov.u32 %rw0,  0; mov.u32 %rw1,  0; mov.u32 %rw2,  0; mov.u32 %rw3,  0;\n\
             mov.u32 %rw4,  0; mov.u32 %rw5,  0; mov.u32 %rw6,  0; mov.u32 %rw7,  0;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd8   +  0];\n\
             @%p_v0 ld.global.cs.L2::256B.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd8   + 64];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd_w1 +  0];\n\
             @%p_v1 ld.global.cs.L2::256B.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd_w1 + 64];\n\
             @%p_v0 ld.global.cs.b16 %hsa0, [%rd10  + 0];\n\
             @%p_v0 ld.global.cs.b16 %hsa1, [%rd10  + 8];\n\
             @%p_v1 ld.global.cs.b16 %hsb0, [%rd_s1 + 0];\n\
             @%p_v1 ld.global.cs.b16 %hsb1, [%rd_s1 + 8];\n\
             shr.u32 %r14, %r0, 4; and.b32 %r15, %r0, 15;\n\
             shl.b32 %r16, %r13, 14; shl.b32 %r23, %r14, 9; add.u32 %r16, %r16, %r23;\n\
             shl.b32 %r17, %r15, 5; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d;\n",
    );
    for h in 0..4usize {
        let h8 = h * 8;
        let off = h * 4096;
        let off16 = off + 16;
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_W2HCUF32_SYNC;");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r42, %r14, {h8}; setp.lt.u32 %p10, %r42, %r24;\n\
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%p10 ld.global.nc.v4.b32 {{%mb0, %mb1, %mb2, %mb3}}, [%rd5 + {off}];\n\
             \x20   shl.b32 %r16, %r15, 2;\n\
             \x20   xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + {off}], {{%mb0, %mb1}};\n\
             \x20   add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + {off}], {{%mb2, %mb3}};\n\
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0; mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%p10 ld.global.nc.v4.b32 {{%mb0, %mb1, %mb2, %mb3}}, [%rd5 + {off16}];\n\
             \x20   add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + {off}], {{%mb0, %mb1}};\n\
             \x20   add.u32 %r16, %r16, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.v2.b32 [%rd7 + {off}], {{%mb2, %mb3}};"
        );
    }
    out.push_str(
        "L_W2HCUF32_SYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
         \x20   shl.b32 %r22, %r4, 3;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
         \x20   mov.f32 %fc0, 0.0; mov.f32 %fc1, 0.0; mov.f32 %fc2, 0.0; mov.f32 %fc3, 0.0;\n\
         \x20   mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0; mov.f32 %fd2, 0.0; mov.f32 %fd3, 0.0;\n",
    );
    for ch in 0..2usize {
        let hsa = if ch == 0 { "%hsa0" } else { "%hsa1" };
        let hsb = if ch == 0 { "%hsb0" } else { "%hsb1" };
        let wa_base = ch * 4;
        let wb_base = 8 + ch * 4;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {hsa} %sca\n\
             \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12 + 0];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};\n\
                 \x20   @%p_h1 ld.shared.v2.b32 {{%mb2, %mb3}}, [%rd12 + 4096];\n\
                 \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fb0, %fb1, %fb2, %fb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fb0, %fb1, %fb2, %fb3}};\n\
                 \x20   @%p_h2 ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12 + 8192];\n\
                 \x20   @%p_h2 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fc0, %fc1, %fc2, %fc3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fc0, %fc1, %fc2, %fc3}};\n\
                 \x20   @%p_h3 ld.shared.v2.b32 {{%mb2, %mb3}}, [%rd12 + 12288];\n\
                 \x20   @%p_h3 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fd0, %fd1, %fd2, %fd3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fd0, %fd1, %fd2, %fd3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r25, %r11, 2;\n\
         \x20   cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2;\n",
    );
    for (h, acc) in [(0usize, "%fa"), (1, "%fb"), (2, "%fc"), (3, "%fd")] {
        let h8 = h * 8;
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h{h} bra L_W2HCUF32_RED;");
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p2, %r28, %r24; and.pred %p6, %p2, %p_v0; and.pred %p7, %p2, %p_v1;\n\
             \x20   mul.rn.f32 {acc}0, {acc}0, %fsc2;\n\
             \x20   mul.rn.f32 %ft0, {acc}0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   mul.rn.f32 {acc}2, {acc}2, %fsc2;\n\
             \x20   mul.rn.f32 %ft2, {acc}2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             \x20   shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 {acc}0, %ft0, %fxv;\n\
             \x20   mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 {acc}2, %ft2, %fxv;\n\
             \x20   add.u32 %r28, %r28, 1;\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             \x20   mul.rn.f32 {acc}1, {acc}1, %fsc2;\n\
             \x20   mul.rn.f32 %ft1, {acc}1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             \x20   mul.rn.f32 {acc}3, {acc}3, %fsc2;\n\
             \x20   mul.rn.f32 %ft3, {acc}3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             \x20   add.u64 %rd14, %rd14, %rd16;\n\
             \x20   mov.f32 %fxv, 0.0; @%p6 ld.global.nc.f32 %fxv, [%rd14 +  0]; mul.rn.f32 {acc}1, %ft1, %fxv;\n\
             \x20   mov.f32 %fxv, 0.0; @%p7 ld.global.nc.f32 %fxv, [%rd14 + 32]; mul.rn.f32 {acc}3, %ft3, %fxv;"
        );
    }
    out.push_str(
        "L_W2HCUF32_RED:\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u64 %rd18, s_d;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   st.shared.v4.f32 [%rd19 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   @%p_h1 st.shared.v4.f32 [%rd19 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
         \x20   @%p_h2 st.shared.v4.f32 [%rd19 + 4096], {%fc0, %fc1, %fc2, %fc3};\n\
         \x20   @%p_h3 st.shared.v4.f32 [%rd19 + 6144], {%fd0, %fd1, %fd2, %fd3};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p4, %r1, 0; @%p4 bra L_W2HCUF32_EXIT;\n\
         \x20   cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    for (h, acc) in [(0usize, "%fa"), (1, "%fb"), (2, "%fc"), (3, "%fd")] {
        let h8 = h * 8;
        if h > 0 {
            let _ = writeln!(out, "L_W2HCUF32_H{h}:\n    @!%p_h{h} bra L_W2HCUF32_EXIT;\n    add.u64 %rd20, %rd20, 2048;");
        }
        emit_sk4_tree_reduce_v4(out, "%rd20", &format!("{acc}0"), &format!("{acc}1"), &format!("{acc}2"), &format!("{acc}3"));
        let next_lbl = if h + 1 < 4 { format!("L_W2HCUF32_H{}", h + 1) } else { "L_W2HCUF32_EXIT".to_string() };
        let _ = writeln!(
            out,
            "    mul.rn.f32 {acc}0, {acc}0, 0.25; mul.rn.f32 {acc}1, {acc}1, 0.25;\n\
             \x20   mul.rn.f32 {acc}2, {acc}2, 0.25; mul.rn.f32 {acc}3, {acc}3, 0.25;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p2, %r28, %r24;\n\
             \x20   add.u32 %r39, %r28, 1;\n\
             \x20   setp.lt.u32 %p3, %r39, %r24;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   add.u32 %r41, %r6, %r39;\n\
             \x20   @!%p_out bra L_W2HCUF32_CHK_Q{h};\n\
             \x20   @!%p2 bra L_W2HCUF32_CHK_Q{h};\n\
             \x20   mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             \x20   shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             \x20   @%p_v0 st.global.f32 [%rd21 +  0], {acc}0;\n\
             \x20   @%p_v1 st.global.f32 [%rd21 + 32], {acc}2;\n\
             \x20   @!%p3 bra L_W2HCUF32_CHK_Q{h};\n\
             \x20   mul.wide.u32 %rd21, %r41, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             \x20   shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             \x20   @%p_v0 st.global.f32 [%rd21 +  0], {acc}1;\n\
             \x20   @%p_v1 st.global.f32 [%rd21 + 32], {acc}3;\n\
             L_W2HCUF32_CHK_Q{h}:\n\
             \x20   @!%p_oxq bra {next_lbl};\n\
             \x20   and.pred %p_w0, %p_r30, %p2;\n\
             \x20   and.pred %p_w1, %p_r30, %p3;"
        );
        emit_bn16_row_quant_g16(out, &format!("{acc}0"), &format!("{acc}2"), "%r29", "%r5", "%r11", "%p_w0");
        emit_bn16_row_quant_g16(out, &format!("{acc}1"), &format!("{acc}3"), "%r41", "%r5", "%r11", "%p_w1");
    }
    out.push_str("L_W2HCUF32_EXIT:\n    ret;\n}\n\n");
}

/// 28. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm16_bn16_sk4_qout_f32` (w2-r36, strict 0-ULP == bm8_bn16_qout)
/// Grid: `(nr/16 + ish/16 + (wsc!=0), ceil(M/16), 1)`, Block: `(128, 1, 1)`, SMEM: `4,096 B`.
/// 2x weight & dequant reuse across 16 rows + single shared `x` load across Gate & Up in SHGU!
fn emit_fp8_rtr_shgu_bm16_bn16_qout(out: &mut String) {
    let sym = "sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm16_bn16_sk4_qout_f32";
    let lbl = "W2RS16";
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 28. {sym} (w2-r36, strict 0-ULP BM=16 BN=16 + shared x Gate/Up + qout)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<14>, %pr0, %pr1, %p_h1, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq;\n\
             .reg .b16  %hsa, %hsb, %hs<2>, %he0, %he1, %he2, %he3, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %sua, %sua0, %sua1, %sub, %sub0, %sub1, %hf_q;\n\
             .reg .u32  %r<46>, %rw<16>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<28>, %rd_w1, %rd_s1, %rd_wu1, %rd_su1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1, %rd_xstep, %rd_x1;\n\
             .reg .f32  %fg<4>, %fgb<4>, %fu<4>, %fub<4>, %tb<4>, %tc<4>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu, %fsc_a, %fsc_b;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 16;\n\
             setp.gt.u32 %p_h1, %r24, 8;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 5;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 4;\n\
             shr.u32 %r34, %r31, 4;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_{lbl}_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_{lbl}_SHGU;\n\
             bra L_{lbl}_SCALAR;\n\
         \n\
         L_{lbl}_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 4; add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5,   %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5,   %rd5,   %rd6; add.u64 %rd5,   %rd1, %rd5;\n\
             mul.wide.u32 %rd_w1, %r8, %r12; add.u64 %rd_w1, %rd_w1, %rd6; add.u64 %rd_w1, %rd1, %rd_w1;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r7, 7; mul.wide.u32 %rd6,   %r13, %r15; shl.b64 %rd6,   %rd6,   2; add.u64 %rd6,   %rd2, %rd6;\n\
             shr.u32 %r13, %r8, 7; mul.wide.u32 %rd_s1, %r13, %r15; shl.b64 %rd_s1, %rd_s1, 2; add.u64 %rd_s1, %rd2, %rd_s1;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r42, %r3, 8; setp.lt.u32 %pr1, %r42, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fgb0, 0.0; mov.f32 %fgb1, 0.0; mov.f32 %fgb2, 0.0; mov.f32 %fgb3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_{lbl}_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             add.u64 %rd_x1, %rd24, %rd_xstep;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd21 +  0];\n\
             @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd21 + 16];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd22 +  0];\n\
             @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd22 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;\n\
             add.u64 %rd21, %rd6, %rd19; add.u64 %rd22, %rd_s1, %rd19;\n\
             mov.f32 %fsc_a, 0.0; @%p9  ld.global.nc.f32 %fsc_a, [%rd21];\n\
             mov.f32 %fsc_b, 0.0; @%p10 ld.global.nc.f32 %fsc_b, [%rd22];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n\
             mov.f32 %tc0, 0.0; mov.f32 %tc1, 0.0; mov.f32 %tc2, 0.0; mov.f32 %tc3, 0.0;"
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let wb = 8 + sub;
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   mov.b32 {{%he2, %he3}}, %rw{wb};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2\n\
             \x20   // @E4M3X2_F16X2 %he2 %ma1\n\
             \x20   // @E4M3X2_F16X2 %he3 %ma3"
        );
        emit_f16x2_to_bf16x2(out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(out, "%ma2", "%ma2");
        emit_f16x2_to_bf16x2(out, "%ma1", "%ma1");
        emit_f16x2_to_bf16x2(out, "%ma3", "%ma3");
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n\
             \x20   mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%pr1 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_x1 + {x_off}];\n\
             \x20   @%pr1 cvt.rn.bf16x2.f32 %mb2, %fx1, %fx0;\n\
             \x20   @%pr1 cvt.rn.bf16x2.f32 %mb3, %fx3, %fx2;\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tc0, %tc1, %tc2, %tc3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%tc0, %tc1, %tc2, %tc3}};"
        );
    }
    let _ = writeln!(
        out,
        "    fma.rn.f32 %fg0, %tb0, %fsc_a, %fg0; fma.rn.f32 %fg1, %tb1, %fsc_a, %fg1;\n\
         \x20   fma.rn.f32 %fg2, %tb2, %fsc_b, %fg2; fma.rn.f32 %fg3, %tb3, %fsc_b, %fg3;\n\
         \x20   @%p_h1 fma.rn.f32 %fgb0, %tc0, %fsc_a, %fgb0; @%p_h1 fma.rn.f32 %fgb1, %tc1, %fsc_a, %fgb1;\n\
         \x20   @%p_h1 fma.rn.f32 %fgb2, %tc2, %fsc_b, %fgb2; @%p_h1 fma.rn.f32 %fgb3, %tc3, %fsc_b, %fgb3;\n\
         \x20   add.u32 %r25, %r25, 4; bra L_{lbl}_RKB;\n\
         L_{lbl}_RRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v4.f32 [%rd9 +    0], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   @%p_h1 st.shared.v4.f32 [%rd9 + 2048], {{%fgb0, %fgb1, %fgb2, %fgb3}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_RRED_H1;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_RRED_H1;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_{lbl}_RRED_H1:\n\
         \x20   @!%p_h1 bra L_{lbl}_EXIT;\n\
         \x20   add.u64 %rd10, %rd10, 2048;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fgb0", "%fgb1", "%fgb2", "%fgb3");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, 8;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fgb0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fgb2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11 +  0], %fgb1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fgb3;\n\
         \x20   ret;\n\
         \n\
         L_{lbl}_SHGU:\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
         \x20   ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
         \x20   ld.param.u64 %rd3, [p_outsh];\n\
         \x20   ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0; setp.ne.u64 %p_out, %rd3, 0;\n\
         \x20   mov.u32 %r11, %r31;\n\
         \x20   sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 4;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   add.u64 %rd5,   %rd1,  %rd14; add.u64 %rd25,   %rd21, %rd14;\n\
         \x20   mul.wide.u32 %rd14, %r8, %r14; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   add.u64 %rd_w1, %rd1,  %rd14; add.u64 %rd_wu1, %rd21, %rd14;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   add.u64 %rd6,   %rd2,  %rd15; add.u64 %rd26,   %rd22, %rd15;\n\
         \x20   mul.wide.u32 %rd15, %r8, %r13; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   add.u64 %rd_s1, %rd2,  %rd15; add.u64 %rd_su1, %rd22, %rd15;\n\
         \x20   setp.lt.u32 %pr0, %r3, %r24;\n\
         \x20   add.u32 %r42, %r3, 8; setp.lt.u32 %pr1, %r42, %r24;\n\
         \x20   add.u32 %r18, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
         \x20   mov.f32 %fgb0, 0.0; mov.f32 %fgb1, 0.0; mov.f32 %fgb2, 0.0; mov.f32 %fgb3, 0.0;\n\
         \x20   mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
         \x20   mov.f32 %fub0, 0.0; mov.f32 %fub1, 0.0; mov.f32 %fub2, 0.0; mov.f32 %fub3, 0.0;\n\
         \x20   mov.u32 %r25, %r1;\n\
         L_{lbl}_SKB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_SRED;\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   add.u64 %rd_x1, %rd24, %rd_xstep;\n\
         \x20   shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
         \x20   shl.b32 %r29, %r25, 3; cvt.u64.u32 %rd19, %r29;\n\
         \x20   add.u64 %rd14, %rd5, %rd20; add.u64 %rd15, %rd_w1, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd14];\n\
         \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd15];\n\
         \x20   add.u64 %rd14, %rd25, %rd20; add.u64 %rd15, %rd_wu1, %rd20;\n\
         \x20   mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20   mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd14];\n\
         \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd15];\n\
         \x20   add.u64 %rd14, %rd6, %rd19; add.u64 %rd15, %rd_s1, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9  ld.global.cs.b16 %hsa, [%rd14];\n\
         \x20   @%p10 ld.global.cs.b16 %hsb, [%rd15];\n\
         \x20   add.u64 %rd14, %rd26, %rd19; add.u64 %rd15, %rd_su1, %rd19;\n\
         \x20   mov.b16 %hs0, 0; mov.b16 %hs1, 0;\n\
         \x20   @%p9  ld.global.cs.b16 %hs0, [%rd14];\n\
         \x20   @%p10 ld.global.cs.b16 %hs1, [%rd15];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   // @E4M3X2_F16X2 %hs0 %sua\n\
         \x20   // @E4M3X2_F16X2 %hs1 %sub\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
         \x20   prmt.b32 %sua0, %sua, 0, 0x1010; prmt.b32 %sua1, %sua, 0, 0x3232;\n\
         \x20   prmt.b32 %sub0, %sub, 0, 0x1010; prmt.b32 %sub1, %sub, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let x_off = sub * 16;
        let (sca, scb) = if sub < 4 { ("%sca0", "%scb0") } else { ("%sca1", "%scb1") };
        let (sua, s_ub) = if sub < 4 { ("%sua0", "%sub0") } else { ("%sua1", "%sub1") };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%pr1 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_x1 + {x_off}];\n\
             \x20   @%pr1 cvt.rn.f16x2.f32 %mb2, %fx1, %fx0;\n\
             \x20   @%pr1 cvt.rn.f16x2.f32 %mb3, %fx3, %fx2;"
        );
        // Gate MMA (rows 0..7 + rows 8..15)
        let (ga, gb) = (format!("%rw{w_idx}"), format!("%rw{}", 4 + w_idx));
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {ga}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {gb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {ga} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {gb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fgb0, %fgb1, %fgb2, %fgb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fgb0, %fgb1, %fgb2, %fgb3}};"
        );
        // Up MMA (reuses exact %mb0..3 x loads!)
        let (ua, ub) = (format!("%rw{}", 8 + w_idx), format!("%rw{}", 12 + w_idx));
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {ua}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sua}; mul.rn.f16x2 %ma2, %ma2, {sua};\n\
                 \x20   shr.u32 %r37, {ub}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {s_ub}; mul.rn.f16x2 %ma3, %ma3, {s_ub};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {ua} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sua}; mul.rn.f16x2 %ma2, %ma2, {sua};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {ub} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {s_ub}; mul.rn.f16x2 %ma3, %ma3, {s_ub};"
            );
        }
        let _ = writeln!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fu0, %fu1, %fu2, %fu3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fu0, %fu1, %fu2, %fu3}};\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fub0, %fub1, %fub2, %fub3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fub0, %fub1, %fub2, %fub3}};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, 4; bra L_{lbl}_SKB;\n\
         L_{lbl}_SRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for (h, g_acc, u_acc) in [(0usize, "%fg", "%fu"), (1usize, "%fgb", "%fub")] {
        let h8 = h * 8;
        if h == 1 {
            let _ = writeln!(out, "L_{lbl}_SH_H1_BAR:\n    @!%p_h1 bra L_{lbl}_EXIT;\n    bar.sync 0;");
        }
        let end_lbl = if h == 0 { format!("L_{lbl}_SH_H1_BAR") } else { format!("L_{lbl}_EXIT") };
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd9 +    0], {{{g_acc}0, {g_acc}1, {g_acc}2, {g_acc}3}};\n\
             \x20   st.shared.v4.f32 [%rd9 + 2048], {{{u_acc}0, {u_acc}1, {u_acc}2, {u_acc}3}};\n\
             \x20   bar.sync 0;\n\
             \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra {end_lbl};"
        );
        emit_sk4_tree_reduce_v4(out, "%rd10", &format!("{g_acc}0"), &format!("{g_acc}1"), &format!("{g_acc}2"), &format!("{g_acc}3"));
        let _ = writeln!(
            out,
            "    mul.rn.f32 {g_acc}0, {g_acc}0, %fsg; mul.rn.f32 {g_acc}1, {g_acc}1, %fsg;\n\
             \x20   mul.rn.f32 {g_acc}2, {g_acc}2, %fsg; mul.rn.f32 {g_acc}3, {g_acc}3, %fsg;\n\
             \x20   add.u64 %rd13, %rd10, 2048;"
        );
        emit_sk4_tree_reduce_v4(out, "%rd13", &format!("{u_acc}0"), &format!("{u_acc}1"), &format!("{u_acc}2"), &format!("{u_acc}3"));
        let _ = writeln!(
            out,
            "    mul.rn.f32 {u_acc}0, {u_acc}0, %fsu; mul.rn.f32 {u_acc}1, {u_acc}1, %fsu;\n\
             \x20   mul.rn.f32 {u_acc}2, {u_acc}2, %fsu; mul.rn.f32 {u_acc}3, {u_acc}3, %fsu;\n\
             \x20   mul.rn.f32 %ft0, {g_acc}0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 {g_acc}0, {g_acc}0, %ft0; mul.rn.f32 {g_acc}0, {g_acc}0, {u_acc}0;\n\
             \x20   mul.rn.f32 %ft1, {g_acc}1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 {g_acc}1, {g_acc}1, %ft1; mul.rn.f32 {g_acc}1, {g_acc}1, {u_acc}1;\n\
             \x20   mul.rn.f32 %ft2, {g_acc}2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 {g_acc}2, {g_acc}2, %ft2; mul.rn.f32 {g_acc}2, {g_acc}2, {u_acc}2;\n\
             \x20   mul.rn.f32 %ft3, {g_acc}3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 {g_acc}3, {g_acc}3, %ft3; mul.rn.f32 {g_acc}3, {g_acc}3, {u_acc}3;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24;\n\
             \x20   add.u32 %r39, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r39, %r24;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   add.u32 %r41, %r6, %r39;\n\
             \x20   @!%p_out bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   @!%p3 bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g_acc}0;\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g_acc}2;\n\
             \x20   @!%p4 bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   mul.wide.u32 %rd11, %r41, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g_acc}1;\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g_acc}3;\n\
             L_{lbl}_SH_QOUT_{h}:\n\
             \x20   @!%p_oxq bra {end_lbl};\n\
             \x20   and.pred %p_w0, %p_r30, %p3;\n\
             \x20   and.pred %p_w1, %p_r30, %p4;"
        );
        emit_bn16_row_quant_g16(out, &format!("{g_acc}0"), &format!("{g_acc}2"), "%r29", "%r5", "%r11", "%p_w0");
        emit_bn16_row_quant_g16(out, &format!("{g_acc}1"), &format!("{g_acc}3"), "%r41", "%r5", "%r11", "%p_w1");
    }
    let _ = writeln!(
        out,
        "    ret;\n\
         \n\
         L_{lbl}_SCALAR:\n\
         \x20   ld.param.u64 %rd4, [p_wsc_bf16];\n\
         \x20   ld.param.u64 %rd5, [p_outsc];\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
         \x20   min.u32 %r44, %r24, 8; mov.u32 %r45, %r6;\n\
         L_{lbl}_SC_HALF:"
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r18, %r0, 3;\n\
         \x20   mul.wide.u32 %rd7, %r45, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_{lbl}_SCL:\n\
         \x20   setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_{lbl}_SCRED;\n\
         \x20   cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd15];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r44; @!%p2 bra L_{lbl}_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCN:\n\
         \x20   add.u32 %r18, %r18, 1024; bra L_{lbl}_SCL;\n\
         L_{lbl}_SCRED:\n\
         \x20   mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r44; @!%p2 bra L_{lbl}_SCSYNC;");
        }
        emit_warp_reduce_f32(out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.lt.u32 %p4, %r0, %r44;\n\
         \x20   @!%p4 bra L_{lbl}_SCNEXT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
         \x20   add.u32 %r29, %r45, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
         \x20   st.global.f32 [%rd11], %ft0;\n\
         L_{lbl}_SCNEXT:\n\
         \x20   @!%p_h1 bra L_{lbl}_EXIT;\n\
         \x20   setp.ne.u32 %p4, %r45, %r6; @%p4 bra L_{lbl}_EXIT;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r45, %r6, 8; sub.u32 %r44, %r24, 8; bra L_{lbl}_SC_HALF;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// 29. `sm120_w2_q4_hmma_qsa_gqa_prefill_bq1_bkv32_pp64_bf16` (w2-r36, strict 0-ULP == bkv32)
/// Grid: `(tile_m, 2, 1)`, Block: `(32, 1, 1)`. Static SMEM: `12,288 B` (`8` CTAs/SM = 4x occ!).
/// Double-buffers 2x 4 KiB 64-dim KV chunks with full cp.async overlap across all 4 K & 4 V chunks.
fn emit_qsa_gqa_prefill_bq1_bkv32_pp64_bf16(out: &mut String) {
    let emit_cp_chunk = |out: &mut String, phys_reg: &str, base_reg: &str, src_base: &str, chunk: usize, buf_idx: usize| {
        let g_off = chunk * 128;
        let buf_off = buf_idx * 4096;
        for blk in 0..8usize {
            let sptr = if (blk & 1) == 0 { "%rd_kv_e" } else { "%rd_kv_o" };
            let s_off = buf_off + blk * 512;
            let b4 = blk * 4;
            let _ = writeln!(
                out,
                "    shfl.sync.idx.b32 %r_phys_cur, {phys_reg}, {blk}, 0x1f, 0xffffffff;\n\
                 \x20   add.u32 %r39, {base_reg}, {b4}; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;\n\
                 \x20   add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, {src_base}, %rd26;\n\
                 \x20   cp.async.ca.shared.global [{sptr} + {s_off}], [%rd26 + {g_off}], 16, %r_sz;"
            );
        }
        out.push_str("    cp.async.commit_group;\n");
    };
    let emit_qk_chunk = |out: &mut String, chunk: usize, buf_idx: usize| {
        let q_off = chunk * 1024;
        let k_off0 = buf_idx * 4096;
        let k_off1 = k_off0 + 2048;
        for ks in 0..4usize {
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%qa0, %qa1}}, [%rd_q{ks} + {q_off}];\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%kb0, %kb1, %kb2, %kb3}}, [%rd_k{ks} + {k_off0}];\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%kb4, %kb5, %kb6, %kb7}}, [%rd_k{ks} + {k_off1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs0,%fs1,%fd0,%fd1}}, {{%qa0,%r_zero,%qa1,%r_zero}}, {{%kb0,%kb1}}, {{%fs0,%fs1,%fd0,%fd1}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs2,%fs3,%fd0,%fd1}}, {{%qa0,%r_zero,%qa1,%r_zero}}, {{%kb2,%kb3}}, {{%fs2,%fs3,%fd0,%fd1}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs4,%fs5,%fd0,%fd1}}, {{%qa0,%r_zero,%qa1,%r_zero}}, {{%kb4,%kb5}}, {{%fs4,%fs5,%fd0,%fd1}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs6,%fs7,%fd0,%fd1}}, {{%qa0,%r_zero,%qa1,%r_zero}}, {{%kb6,%kb7}}, {{%fs6,%fs7,%fd0,%fd1}};"
            );
        }
    };
    let emit_pv_chunk = |out: &mut String, chunk: usize, buf_idx: usize| {
        let fo_base = chunk * 16;
        let v_off0 = buf_idx * 4096;
        let v_off1 = v_off0 + 2048;
        for j in 0..4usize {
            let (o0, o1, o2, o3) = (fo_base + j * 4, fo_base + j * 4 + 1, fo_base + j * 4 + 2, fo_base + j * 4 + 3);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fo{o0}, %fo{o0}, %fa; mul.rn.f32 %fo{o1}, %fo{o1}, %fa; mul.rn.f32 %fo{o2}, %fo{o2}, %fa; mul.rn.f32 %fo{o3}, %fo{o3}, %fa;\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%vb0, %vb1, %vb2, %vb3}}, [%rd_v{j} + {v_off0}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{o0},%fo{o1},%fd0,%fd1}}, {{%pa0,%r_zero,%pa1,%r_zero}}, {{%vb0,%vb1}}, {{%fo{o0},%fo{o1},%fd0,%fd1}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{o2},%fo{o3},%fd0,%fd1}}, {{%pa0,%r_zero,%pa1,%r_zero}}, {{%vb2,%vb3}}, {{%fo{o2},%fo{o3},%fd0,%fd1}};"
            );
        }
        for j in 0..4usize {
            let (o0, o1, o2, o3) = (fo_base + j * 4, fo_base + j * 4 + 1, fo_base + j * 4 + 2, fo_base + j * 4 + 3);
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%vb0, %vb1, %vb2, %vb3}}, [%rd_v{j} + {v_off1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{o0},%fo{o1},%fd0,%fd1}}, {{%pa2,%r_zero,%pa3,%r_zero}}, {{%vb0,%vb1}}, {{%fo{o0},%fo{o1},%fd0,%fd1}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fo{o2},%fo{o3},%fd0,%fd1}}, {{%pa2,%r_zero,%pa3,%r_zero}}, {{%vb2,%vb3}}, {{%fo{o2},%fo{o3},%fd0,%fd1}};"
            );
        }
    };
    out.push_str(
        "// ============================================================================\n\
         // 29. sm120_w2_q4_hmma_qsa_gqa_prefill_bq1_bkv32_pp64_bf16 (w2-r36, 12 KiB SMEM, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_q4_hmma_qsa_gqa_prefill_bq1_bkv32_pp64_bf16(\n\
             .param .u64 p_q,\n\
             .param .u64 p_gate,\n\
             .param .u64 p_k_cache,\n\
             .param .u64 p_v_cache,\n\
             .param .u64 p_block_tables,\n\
             .param .u64 p_slot_ids,\n\
             .param .u64 p_pos_arr,\n\
             .param .u64 p_topk_idx,\n\
             .param .u64 p_out,\n\
             .param .u32 p_row_off,\n\
             .param .u32 p_max_blocks,\n\
             .param .u32 p_is_batched,\n\
             .param .u32 p_topk\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_q[4096];\n\
             .shared .align 16 .b8 s_kv[8192];\n\
             .reg .pred %p<12>;\n\
             .reg .u32  %r<44>, %r_zero, %r_my_phys, %r_phys_nxt, %r_phys_cur, %r_sz, %r_base, %r_nb;\n\
             .reg .b32  %qa<2>, %kb<8>, %vb<4>, %pa<4>, %hb<4>;\n\
             .reg .u64  %rd<28>, %rd_q<4>, %rd_k<4>, %rd_v<4>, %rd_kv_e, %rd_kv_o;\n\
             .reg .f32  %fo<64>, %fs<8>, %fd<2>, %fx<8>, %fm, %fl, %fmt, %fa, %flt, %fg<2>;\n\
             ld.param.u64 %rd0,  [p_q];\n\
             ld.param.u64 %rd1,  [p_gate];\n\
             ld.param.u64 %rd2,  [p_k_cache];\n\
             ld.param.u64 %rd3,  [p_v_cache];\n\
             ld.param.u64 %rd4,  [p_block_tables];\n\
             ld.param.u64 %rd5,  [p_slot_ids];\n\
             ld.param.u64 %rd6,  [p_pos_arr];\n\
             ld.param.u64 %rd7,  [p_topk_idx];\n\
             ld.param.u64 %rd8,  [p_out];\n\
             ld.param.u32 %r10,  [p_row_off];\n\
             ld.param.u32 %r11,  [p_max_blocks];\n\
             ld.param.u32 %r12,  [p_is_batched];\n\
             ld.param.u32 %r13,  [p_topk];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 2; and.b32 %r2, %r0, 3;\n\
             and.b32 %r3, %r0, 7; shr.u32 %r4, %r0, 3;\n\
             mov.u32 %r5, %ctaid.y; mov.u32 %r6, %ctaid.x; add.u32 %r7, %r10, %r6;\n\
             mov.u32 %r_zero, 0;\n\
             setp.ne.u32 %p0, %r12, 0; selp.u32 %r8, %r7, 0, %p0;\n\
             cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];\n\
             @!%p0 add.u32 %r9, %r9, %r7;\n\
             add.u32 %r14, %r9, 1; shr.u32 %r15, %r14, 2;\n\
             min.u32 %r16, %r15, %r13; setp.gt.u32 %p1, %r15, %r13;\n\
             shl.b32 %r17, %r16, 2; and.b32 %r18, %r14, 3; add.u32 %r19, %r17, %r18;\n\
             shl.b32 %r20, %r15, 2;\n\
             setp.ne.u64 %p2, %rd4, 0; setp.ne.u64 %p10, %rd1, 0;\n\
             mov.u32 %r21, 0;\n\
             @%p2 add.u64 %rd10, %rd5, %rd9; @%p2 ld.global.u32 %r21, [%rd10];\n\
             mul.lo.u32 %r22, %r21, %r11;\n\
             cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;\n\
             mul.lo.u32 %r22, %r6, %r13;\n\
             cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;\n\
             xor.b32 %r23, %r3, %r4; shl.b32 %r23, %r23, 4; shl.b32 %r24, %r4, 7; add.u32 %r23, %r23, %r24;\n\
             xor.b32 %r25, %r4, 4; xor.b32 %r26, %r3, %r25; shl.b32 %r26, %r26, 4; add.u32 %r26, %r26, %r24;\n\
             add.u32 %r27, %r26, 512;\n\
             mov.u64 %rd13, s_q;\n\
             cvt.u64.u32 %rd14, %r23; add.u64 %rd14, %rd13, %rd14;\n\
             cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd13, %rd15;\n\
             shl.b32 %r28, %r5, 3; add.u32 %r28, %r28, %r4;\n\
             shl.b32 %r29, %r7, 12; shl.b32 %r28, %r28, 8; add.u32 %r29, %r29, %r28;\n\
             shl.b32 %r28, %r3, 3; add.u32 %r29, %r29, %r28;\n\
             cvt.u64.u32 %rd16, %r29; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;\n\
             add.u64 %rd17, %rd16, 4096;\n",
    );
    for c in 0..4usize {
        let g0 = c * 256;
        let g1 = g0 + 16;
        let s0 = c * 1024;
        for (src, dst) in [("%rd16", "%rd14"), ("%rd17", "%rd15")] {
            let _ = writeln!(
                out,
                "    ld.global.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{src} + {g0}];\n\
                 \x20   ld.global.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{src} + {g1}];\n\
                 \x20   mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;\n\
                 \x20   mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;\n\
                 \x20   cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
                 \x20   st.shared.v4.b32 [{dst} + {s0}], {{%hb0, %hb1, %hb2, %hb3}};"
            );
        }
    }
    out.push_str(
        "    shl.b32 %r28, %r5, 9; shl.b32 %r29, %r3, 4; add.u32 %r28, %r28, %r29;\n\
         \x20   cvt.u64.u32 %rd18, %r28;\n\
         \x20   add.u64 %rd19, %rd2, %rd18; add.u64 %rd20, %rd3, %rd18;\n\
         \x20   mov.u64 %rd21, s_kv;\n\
         \x20   cvt.u64.u32 %rd23, %r23; cvt.u64.u32 %rd24, %r26;\n\
         \x20   add.u64 %rd_kv_e, %rd21, %rd23; add.u64 %rd_kv_o, %rd21, %rd24;\n\
         \x20   and.b32 %r28, %r4, 1; xor.b32 %r29, %r28, %r3; shl.b32 %r30, %r3, 7;\n\
         \x20   xor.b32 %r31, %r29, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q0, %rd13, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q1, %rd13, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q2, %rd13, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q3, %rd13, %rd25;\n\
         \x20   and.b32 %r32, %r0, 16; shr.u32 %r32, %r32, 1; add.u32 %r32, %r3, %r32; shl.b32 %r32, %r32, 7;\n\
         \x20   xor.b32 %r31, %r29, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k0, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k1, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k2, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r29, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k3, %rd21, %rd25;\n\
         \x20   and.b32 %r33, %r0, 8; add.u32 %r33, %r3, %r33; shl.b32 %r33, %r33, 7;\n\
         \x20   shr.u32 %r34, %r0, 4; and.b32 %r34, %r34, 1; xor.b32 %r34, %r34, %r3;\n\
         \x20   xor.b32 %r31, %r34, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v0, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r34, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v1, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r34, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v2, %rd21, %rd25;\n\
         \x20   xor.b32 %r31, %r34, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v3, %rd21, %rd25;\n\
         \x20   mov.f32 %fm, 0fF149F2CA; mov.f32 %fl, 0.0;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %fo{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p3, %r19, 0; @%p3 bra L_PP64_EPI;\n\
         \x20   setp.lt.u32 %p11, %r0, 8; mov.u32 %r_base, 0;\n\
         \x20   mov.u32 %r_my_phys, 0; @!%p11 bra L_PP64_P0_CPK;\n\
         \x20   mov.u32 %r35, %r0;\n\
         \x20   setp.lt.u32 %p4, %r35, %r16; setp.eq.u32 %p5, %r35, %r16; setp.gt.u32 %p6, %r18, 0;\n\
         \x20   and.pred %p5, %p5, %p6; or.pred %p6, %p4, %p5; @!%p6 bra L_PP64_P0_CPK;\n\
         \x20   mov.u32 %r36, %r20; @!%p4 bra L_PP64_P0_ADR;\n\
         \x20   mov.u32 %r37, %r35;\n\
         \x20   @%p1 cvt.u64.u32 %rd25, %r35; @%p1 shl.b64 %rd25, %rd25, 2; @%p1 add.u64 %rd25, %rd12, %rd25; @%p1 ld.global.u32 %r37, [%rd25];\n\
         \x20   shl.b32 %r36, %r37, 2;\n\
         L_PP64_P0_ADR:\n\
         \x20   mov.u32 %r_my_phys, %r36; @!%p2 bra L_PP64_P0_CPK;\n\
         \x20   shr.u32 %r37, %r36, 6; and.b32 %r38, %r36, 63;\n\
         \x20   cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd11, %rd25; ld.global.u32 %r37, [%rd25];\n\
         \x20   shl.b32 %r37, %r37, 6; or.b32 %r_my_phys, %r37, %r38;\n\
         L_PP64_P0_CPK:\n",
    );
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd19", 0, 0);
    out.push_str(
        "L_PP64_LOOP:\n\
         \x20   mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;\n\
         \x20   mov.f32 %fs4, 0.0; mov.f32 %fs5, 0.0; mov.f32 %fs6, 0.0; mov.f32 %fs7, 0.0;\n\
         \x20   mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0;\n",
    );
    // K chunk 1 -> buf1 while QK chunk 0 runs on buf0
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd19", 1, 1);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_qk_chunk(out, 0, 0);
    // K chunk 2 -> buf0 while QK chunk 1 runs on buf1
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd19", 2, 0);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_qk_chunk(out, 1, 1);
    // K chunk 3 -> buf1 while QK chunk 2 runs on buf0
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd19", 3, 1);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_qk_chunk(out, 2, 0);
    // V chunk 0 -> buf0 while QK chunk 3 runs on buf1
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd20", 0, 0);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_qk_chunk(out, 3, 1);
    // Softmax while V chunk 0 finishes
    out.push_str(
        "    add.u32 %r_nb, %r_base, 32;\n\
         \x20   setp.lt.u32 %p9, %r_nb, %r19;\n\
         \x20   setp.le.u32 %p7, %r_nb, %r19; @%p7 bra L_PP64_NOMASK;\n\
         \x20   shl.b32 %r35, %r2, 1; add.u32 %r35, %r_base, %r35;\n\
         \x20   add.u32 %r36, %r35, 0;  setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs0, %fs0, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 1;  setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs1, %fs1, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 8;  setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs2, %fs2, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 9;  setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs3, %fs3, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 16; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs4, %fs4, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 17; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs5, %fs5, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 24; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs6, %fs6, 0fF149F2CA, %p4;\n\
         \x20   add.u32 %r36, %r35, 25; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs7, %fs7, 0fF149F2CA, %p4;\n\
         L_PP64_NOMASK:\n\
         \x20   max.f32 %fmt, %fs0, %fs1; max.f32 %fx0, %fs2, %fs3; max.f32 %fmt, %fmt, %fx0;\n\
         \x20   max.f32 %fx1, %fs4, %fs5; max.f32 %fx2, %fs6, %fs7; max.f32 %fx1, %fx1, %fx2;\n\
         \x20   max.f32 %fmt, %fmt, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx0, %fmt, 2, 0x1f, 0xffffffff; max.f32 %fmt, %fmt, %fx0;\n\
         \x20   shfl.sync.bfly.b32 %fx0, %fmt, 1, 0x1f, 0xffffffff; max.f32 %fmt, %fmt, %fx0;\n\
         \x20   max.f32 %fmt, %fm, %fmt;\n\
         \x20   sub.rn.f32 %fa, %fm, %fmt; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;\n\
         \x20   mov.f32 %fm, %fmt;\n\
         \x20   sub.rn.f32 %fs0, %fs0, %fm; mul.rn.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0;\n\
         \x20   sub.rn.f32 %fs1, %fs1, %fm; mul.rn.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1;\n\
         \x20   sub.rn.f32 %fs2, %fs2, %fm; mul.rn.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2;\n\
         \x20   sub.rn.f32 %fs3, %fs3, %fm; mul.rn.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3;\n\
         \x20   sub.rn.f32 %fs4, %fs4, %fm; mul.rn.f32 %fs4, %fs4, 0f3FB8AA3B; ex2.approx.f32 %fs4, %fs4;\n\
         \x20   sub.rn.f32 %fs5, %fs5, %fm; mul.rn.f32 %fs5, %fs5, 0f3FB8AA3B; ex2.approx.f32 %fs5, %fs5;\n\
         \x20   sub.rn.f32 %fs6, %fs6, %fm; mul.rn.f32 %fs6, %fs6, 0f3FB8AA3B; ex2.approx.f32 %fs6, %fs6;\n\
         \x20   sub.rn.f32 %fs7, %fs7, %fm; mul.rn.f32 %fs7, %fs7, 0f3FB8AA3B; ex2.approx.f32 %fs7, %fs7;\n\
         \x20   add.rn.f32 %flt, %fs0, %fs1; add.rn.f32 %fx0, %fs2, %fs3; add.rn.f32 %flt, %flt, %fx0;\n\
         \x20   add.rn.f32 %fx1, %fs4, %fs5; add.rn.f32 %fx2, %fs6, %fs7; add.rn.f32 %fx1, %fx1, %fx2;\n\
         \x20   add.rn.f32 %flt, %flt, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx0, %flt, 2, 0x1f, 0xffffffff; add.rn.f32 %flt, %flt, %fx0;\n\
         \x20   shfl.sync.bfly.b32 %fx0, %flt, 1, 0x1f, 0xffffffff; add.rn.f32 %flt, %flt, %fx0;\n\
         \x20   fma.rn.f32 %fl, %fl, %fa, %flt;\n\
         \x20   cvt.rn.bf16x2.f32 %pa0, %fs1, %fs0; cvt.rn.bf16x2.f32 %pa1, %fs3, %fs2;\n\
         \x20   cvt.rn.bf16x2.f32 %pa2, %fs5, %fs4; cvt.rn.bf16x2.f32 %pa3, %fs7, %fs6;\n",
    );
    // V chunk 1 -> buf1 while PV chunk 0 runs on buf0
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd20", 1, 1);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_pv_chunk(out, 0, 0);
    // V chunk 2 -> buf0 while PV chunk 1 runs on buf1
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd20", 2, 0);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_pv_chunk(out, 1, 1);
    // V chunk 3 -> buf1 while PV chunk 2 runs on buf0
    emit_cp_chunk(out, "%r_my_phys", "%r_base", "%rd20", 3, 1);
    out.push_str("    cp.async.wait_group 1;\n");
    emit_pv_chunk(out, 2, 0);
    // If has_next: resolve next 8 blocks & issue K_next chunk 0 -> buf0; else wait_group 0
    out.push_str(
        "    @!%p9 bra L_PP64_WAITV3;\n\
         \x20   mov.u32 %r_phys_nxt, 0; @!%p11 bra L_PP64_NXT_CPK;\n\
         \x20   shr.u32 %r35, %r_nb, 2; add.u32 %r35, %r35, %r0;\n\
         \x20   setp.lt.u32 %p4, %r35, %r16; setp.eq.u32 %p5, %r35, %r16; setp.gt.u32 %p6, %r18, 0;\n\
         \x20   and.pred %p5, %p5, %p6; or.pred %p6, %p4, %p5; @!%p6 bra L_PP64_NXT_CPK;\n\
         \x20   mov.u32 %r36, %r20; @!%p4 bra L_PP64_NXT_ADR;\n\
         \x20   mov.u32 %r37, %r35;\n\
         \x20   @%p1 cvt.u64.u32 %rd25, %r35; @%p1 shl.b64 %rd25, %rd25, 2; @%p1 add.u64 %rd25, %rd12, %rd25; @%p1 ld.global.u32 %r37, [%rd25];\n\
         \x20   shl.b32 %r36, %r37, 2;\n\
         L_PP64_NXT_ADR:\n\
         \x20   mov.u32 %r_phys_nxt, %r36; @!%p2 bra L_PP64_NXT_CPK;\n\
         \x20   shr.u32 %r37, %r36, 6; and.b32 %r38, %r36, 63;\n\
         \x20   cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd11, %rd25; ld.global.u32 %r37, [%rd25];\n\
         \x20   shl.b32 %r37, %r37, 6; or.b32 %r_phys_nxt, %r37, %r38;\n\
         L_PP64_NXT_CPK:\n",
    );
    emit_cp_chunk(out, "%r_phys_nxt", "%r_nb", "%rd19", 0, 0);
    out.push_str(
        "    cp.async.wait_group 1;\n\
         \x20   bra L_PP64_PV3;\n\
         L_PP64_WAITV3:\n\
         \x20   cp.async.wait_group 0;\n\
         L_PP64_PV3:\n",
    );
    emit_pv_chunk(out, 3, 1);
    out.push_str(
        "    @!%p9 bra L_PP64_EPI;\n\
         \x20   mov.u32 %r_base, %r_nb; mov.u32 %r_my_phys, %r_phys_nxt;\n\
         \x20   bra L_PP64_LOOP;\n\
         L_PP64_EPI:\n\
         \x20   setp.gt.f32 %p4, %fl, 0.0; rcp.approx.f32 %fa, %fl; selp.f32 %fa, %fa, 0.0, %p4;\n\
         \x20   shl.b32 %r35, %r5, 3; add.u32 %r35, %r35, %r1;\n\
         \x20   shl.b32 %r36, %r7, 12; shl.b32 %r35, %r35, 8; add.u32 %r36, %r36, %r35;\n\
         \x20   shl.b32 %r35, %r2, 1; add.u32 %r36, %r36, %r35;\n\
         \x20   cvt.u64.u32 %rd25, %r36; shl.b64 %rd25, %rd25, 2;\n\
         \x20   add.u64 %rd26, %rd1, %rd25; add.u64 %rd27, %rd8, %rd25;\n",
    );
    for i in 0..32usize {
        let (o0, o1, off) = (i * 2, i * 2 + 1, i * 32);
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fo{o0}, %fo{o0}, %fa; mul.rn.f32 %fo{o1}, %fo{o1}, %fa;\n\
             \x20   @!%p10 bra L_PP64_ST_{i};\n\
             \x20   ld.global.v2.f32 {{%fg0, %fg1}}, [%rd26 + {off}];\n\
             \x20   mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;\n\
             \x20   mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;\n\
             \x20   mul.rn.f32 %fo{o0}, %fo{o0}, %fg0; mul.rn.f32 %fo{o1}, %fo{o1}, %fg1;\n\
             L_PP64_ST_{i}:\n\
             \x20   st.global.v2.f32 [%rd27 + {off}], {{%fo{o0}, %fo{o1}}};"
        );
    }
    out.push_str("    ret;\n}\n\n");
}

/// 30. `sm120_w2_bf16_ab_pair_bn2_bm8_f32` (w2-r37, Lean-verified strict 0-ULP == q4_bf16_gemm_ab_pair_f32)
/// Grid: `((na + nb) / 2, ceil(M / 8), 1)`, Block: `(128, 1, 1)`, SMEM: `256 B`, ZERO inner barriers!
/// Computes 2 output rows x up to 8 input rows per CTA (requires `na % 2 == 0 && nb % 2 == 0`).
/// Eliminates `bn2_bm4`'s 16 KiB SMEM + 10 barriers & `bn1_bm2`'s 4x W reads across M=2..32 on Qwen3.8!
fn emit_bf16_ab_pair_bn2_bm8(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 30. sm120_w2_bf16_ab_pair_bn2_bm8_f32 (w2-r37, 256B SMEM, 0 inner barriers, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_bf16_ab_pair_bn2_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa,\n\
             .param .u64 p_oa,\n\
             .param .u32 p_na,\n\
             .param .u64 p_wb,\n\
             .param .u64 p_ob,\n\
             .param .u32 p_nb,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_warp[64];\n\
             .reg .pred %p<6>, %pq<8>;\n\
             .reg .u32  %r<30>;\n\
             .reg .u64  %rd<24>, %rd_w1;\n\
             .reg .f32  %fa<8>, %fb<8>, %fx<8>, %fw<8>, %fg<8>, %ft;\n\
         \n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r14, [p_na];\n\
             ld.param.u32 %r15, [p_nb];\n\
         \n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 1;\n\
             setp.lt.u32 %p0, %r16, %r14;\n\
             @%p0 bra L_W2AB28_SEL_A;\n\
             sub.u32 %r17, %r16, %r14;\n\
             ld.param.u64 %rd1, [p_wb];\n\
             ld.param.u64 %rd2, [p_ob];\n\
             mov.u32 %r18, %r15;\n\
             bra L_W2AB28_GO;\n\
         L_W2AB28_SEL_A:\n\
             mov.u32 %r17, %r16;\n\
             ld.param.u64 %rd1, [p_wa];\n\
             ld.param.u64 %rd2, [p_oa];\n\
             mov.u32 %r18, %r14;\n\
         L_W2AB28_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             mov.u32 %r4, %ctaid.y; shl.b32 %r4, %r4, 3;\n\
             setp.ge.u32 %p0, %r4, %r10;\n\
             @%p0 bra L_W2AB28_EXIT;\n\
             sub.u32 %r6, %r10, %r4; min.u32 %r6, %r6, 8;\n\
         \n\
             cvt.u64.u32 %rd3, %r12; shl.b64 %rd3, %rd3, 1;\n\
             mul.wide.u32 %rd19, %r17, %r12; shl.b64 %rd19, %rd19, 1; add.u64 %rd1, %rd1, %rd19;\n\
             add.u64 %rd_w1, %rd1, %rd3;\n\
             cvt.u64.u32 %rd4, %r12; shl.b64 %rd4, %rd4, 2;\n\
             mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd10, %rd0, %rd5;\n\
             add.u64 %rd11, %rd10, %rd4;\n\
             add.u64 %rd12, %rd11, %rd4;\n\
             add.u64 %rd13, %rd12, %rd4;\n\
             add.u64 %rd14, %rd13, %rd4;\n\
             add.u64 %rd15, %rd14, %rd4;\n\
             add.u64 %rd16, %rd15, %rd4;\n\
             add.u64 %rd17, %rd16, %rd4;\n\
             setp.gt.u32 %pq0, %r6, 0; setp.gt.u32 %pq1, %r6, 1;\n\
             setp.gt.u32 %pq2, %r6, 2; setp.gt.u32 %pq3, %r6, 3;\n\
             setp.gt.u32 %pq4, %r6, 4; setp.gt.u32 %pq5, %r6, 5;\n\
             setp.gt.u32 %pq6, %r6, 6; setp.gt.u32 %pq7, %r6, 7;\n\
         \n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;\n\
             shl.b32 %r5, %r0, 3;\n\
         \n\
         L_W2AB28_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12;\n\
             @%p0 bra L_W2AB28_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd9, %rd1, %rd7;\n\
             ld.global.nc.L2::256B.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];\n\
             add.u64 %rd9, %rd_w1, %rd7;\n\
             ld.global.nc.L2::256B.v4.u32 {%r25, %r26, %r27, %r28}, [%rd9];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             shl.b32 %r24, %r25, 16; mov.b32 %fg0, %r24; and.b32 %r24, %r25, 0xFFFF0000; mov.b32 %fg1, %r24;\n\
             shl.b32 %r24, %r26, 16; mov.b32 %fg2, %r24; and.b32 %r24, %r26, 0xFFFF0000; mov.b32 %fg3, %r24;\n\
             shl.b32 %r24, %r27, 16; mov.b32 %fg4, %r24; and.b32 %r24, %r27, 0xFFFF0000; mov.b32 %fg5, %r24;\n\
             shl.b32 %r24, %r28, 16; mov.b32 %fg6, %r24; and.b32 %r24, %r28, 0xFFFF0000; mov.b32 %fg7, %r24;\n\
             shl.b64 %rd8, %rd6, 2;\n",
    );
    for mi in 0..8usize {
        let rd_i = 10 + mi;
        let _ = write!(
            out,
            "    add.u64 %rd9, %rd{rd_i}, %rd8;\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9 +  0];\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd9 + 16];\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, %fx0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, %fx1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, %fx2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, %fx3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, %fx4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, %fx5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, %fx6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, %fx7, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fb{mi}, %fg0, %fx0, %fb{mi}; @%pq{mi} fma.rn.f32 %fb{mi}, %fg1, %fx1, %fb{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fb{mi}, %fg2, %fx2, %fb{mi}; @%pq{mi} fma.rn.f32 %fb{mi}, %fg3, %fx3, %fb{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fb{mi}, %fg4, %fx4, %fb{mi}; @%pq{mi} fma.rn.f32 %fb{mi}, %fg5, %fx5, %fb{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fb{mi}, %fg6, %fx6, %fb{mi}; @%pq{mi} fma.rn.f32 %fb{mi}, %fg7, %fx7, %fb{mi};\n"
        );
    }
    out.push_str(
        "    add.u32 %r5, %r5, 1024;\n\
             bra L_W2AB28_LOOP;\n\
         \n\
         L_W2AB28_RED:\n",
    );
    for mi in 0..8usize {
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft, %fa{mi}, {d}, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft;\n\
                 \x20   shfl.sync.bfly.b32 %ft, %fb{mi}, {d}, 0x1f, 0xffffffff; add.f32 %fb{mi}, %fb{mi}, %ft;"
            );
        }
    }
    out.push_str(
        "    setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 5; add.u64 %rd6, %rd6, %rd7;\n\
             @%p1 st.shared.v4.f32 [%rd6 +   0], {%fa0, %fa1, %fa2, %fa3};\n\
             @%p1 st.shared.v4.f32 [%rd6 +  16], {%fa4, %fa5, %fa6, %fa7};\n\
             @%p1 st.shared.v4.f32 [%rd6 + 128], {%fb0, %fb1, %fb2, %fb3};\n\
             @%p1 st.shared.v4.f32 [%rd6 + 144], {%fb4, %fb5, %fb6, %fb7};\n\
             bar.sync 0;\n\
         \n\
             setp.lt.u32 %p2, %r0, %r6;\n\
             @!%p2 bra L_W2AB28_EXIT;\n\
             mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;\n\
             ld.shared.f32 %fa0, [%rd6 +   0]; ld.shared.f32 %fa1, [%rd6 +  32];\n\
             ld.shared.f32 %fa2, [%rd6 +  64]; ld.shared.f32 %fa3, [%rd6 +  96];\n\
             add.f32 %fa0, %fa0, %fa1; add.f32 %fa2, %fa2, %fa3; add.f32 %fa0, %fa0, %fa2;\n\
             ld.shared.f32 %fb0, [%rd6 + 128]; ld.shared.f32 %fb1, [%rd6 + 160];\n\
             ld.shared.f32 %fb2, [%rd6 + 192]; ld.shared.f32 %fb3, [%rd6 + 224];\n\
             add.f32 %fb0, %fb0, %fb1; add.f32 %fb2, %fb2, %fb3; add.f32 %fb0, %fb0, %fb2;\n\
             add.u32 %r7, %r4, %r0;\n\
             mad.lo.u32 %r8, %r7, %r18, %r17;\n\
             cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             st.global.f32 [%rd8 + 0], %fa0;\n\
             st.global.f32 [%rd8 + 4], %fb0;\n\
         L_W2AB28_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 31. `sm120_w2_nvfp4_hc_down_inj_bn64_sk8_fused_f16_bm16_f32` (w2-r37, Lean-verified strict 0-ULP == bn16)
/// Grid: `(N/64 + (n_inj!=0), ceil(M/16), 8)`, Block: `(128, 1, 1)`, SMEM: `18,436 B` (5 CTAs/SM).
/// Shares 1x `s_x[16, 512]` FP16 load across 4 x 16-col NVFP4 sub-tiles (`3.4x` fewer FP32 X reads & f16 cvts!).
fn emit_hc_down_bn64_sk8_fused_f16_bm16(out: &mut String) {
    let sym = "sm120_w2_nvfp4_hc_down_inj_bn64_sk8_fused_f16_bm16_f32";
    let lbl = "W2HCD64";
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 31. {sym} (w2-r37, BN=64 BM=16 SK=8, 3.4x less FP32 X reads, strict 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn,\n\
             .param .f32 p_inv_hc,\n\
             .param .u64 p_out_inj,\n\
             .param .u64 p_out_f16,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %p_inj, %p_inv, %p_even, %p_ld<2>, %p_h<2>;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %r_swz;\n\
             .reg .u64  %rd<30>, %rd_xld, %rd_xstep, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_w1, %rd_s1, %rd_wstep, %rd_sstep;\n\
             .reg .f32  %fa<32>, %fb<4>, %fx<4>, %fv0, %fv1, %ft0, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 16;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.gt.u32 %p_h0, %r24, 0; setp.lt.u32 %p_ld0, %r34, %r24;\n\
             setp.gt.u32 %p_h1, %r24, 8; add.u32 %r46, %r34, 8; setp.lt.u32 %p_ld1, %r46, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 5;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;"
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    @%p_inj bra L_{lbl}_INJ_SETUP;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
         \x20   mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
         \x20   mul.wide.u32 %rd_w1, %r8, %r14; add.u64 %rd_w1, %rd_w1, %rd8; add.u64 %rd_w1, %rd1, %rd_w1;\n\
         \x20   cvt.u64.u32 %rd_wstep, %r14; shl.b64 %rd_wstep, %rd_wstep, 4;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
         \x20   mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
         \x20   mul.wide.u32 %rd_s1, %r8, %r13; add.u64 %rd_s1, %rd_s1, %rd8; add.u64 %rd_s1, %rd2, %rd_s1;\n\
         \x20   cvt.u64.u32 %rd_sstep, %r13; shl.b64 %rd_sstep, %rd_sstep, 4;\n\
         L_{lbl}_NV_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_{lbl}_NV_RED;\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for h in 0..2usize {
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h1 bra L_{lbl}_NV_SXDN;\n    add.u64 %rd24, %rd24, %rd_xstep;");
        }
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = h * 8192 + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{h} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{h} cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{h} cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    let _ = writeln!(
        out,
        "L_{lbl}_NV_SXDN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28;\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28;\n\
         \x20   add.u64 %rd21, %rd6, %rd20; add.u64 %rd22, %rd_w1, %rd20;\n\
         \x20   add.u64 %rd23, %rd7, %rd19; add.u64 %rd25, %rd_s1, %rd19;"
    );
    for nt in 0..4usize {
        let base = nt * 8;
        let nt16 = nt * 16;
        if nt > 0 {
            out.push_str(
                "    add.u64 %rd21, %rd21, %rd_wstep; add.u64 %rd22, %rd22, %rd_wstep;\n\
                 \x20   add.u64 %rd23, %rd23, %rd_sstep; add.u64 %rd25, %rd25, %rd_sstep;\n",
            );
        }
        let _ = writeln!(
            out,
            "    add.u32 %r40, %r7, {nt16}; add.u32 %r41, %r8, {nt16};\n\
             \x20   setp.lt.u32 %p9, %r40, %r11; setp.lt.u32 %p10, %r41, %r11;\n\
             \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd21];\n\
             \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd22];\n\
             \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             \x20   @%p9  ld.global.cs.b16 %hsa, [%rd23];\n\
             \x20   @%p10 ld.global.cs.b16 %hsb, [%rd25];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   // @E4M3X2_F16X2 %hsb %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let wb_idx = 4 + w_idx;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let wb = format!("%rw{wb_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r37, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            }
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 0];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};\n\
                 \x20   @%p_h1 ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 8192];\n\
                 \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{b0}, %fa{b1}, %fa{b2}, %fa{b3}}};",
                a0 = base, a1 = base + 1, a2 = base + 2, a3 = base + 3,
                b0 = base + 4, b1 = base + 5, b2 = base + 6, b3 = base + 7
            );
        }
    }
    let _ = writeln!(
        out,
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_{lbl}_NV_KB;\n\
         L_{lbl}_NV_RED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for nt in 0..4usize {
        let nt16 = nt * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r40, %r7, {nt16}; add.u32 %r41, %r8, {nt16};\n\
             \x20   setp.lt.u32 %p9, %r40, %r11; setp.lt.u32 %p10, %r41, %r11;"
        );
        for h in 0..2usize {
            let base = nt * 8 + h * 4;
            let (a0, a1, a2, a3) = (base, base + 1, base + 2, base + 3);
            let h8 = h * 8;
            if nt > 0 || h > 0 {
                let _ = writeln!(out, "    bar.sync 0;");
            }
            if h == 1 {
                let _ = writeln!(out, "    @!%p_h1 bra L_{lbl}_RN_{nt}_END;");
            }
            let _ = writeln!(
                out,
                "    st.shared.v2.f32 [%rd9 +    0], {{%fa{a0}, %fa{a1}}};\n\
                 \x20   st.shared.v2.f32 [%rd9 + 1024], {{%fa{a2}, %fa{a3}}};\n\
                 \x20   bar.sync 0;\n\
                 \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_RN_{nt}_{h}_END;\n\
                 \x20   ld.shared.v2.f32 {{%fa{a0}, %fa{a1}}}, [%rd10 +   0];\n\
                 \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 256];\n\
                 \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
                 \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 512];\n\
                 \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [%rd10 + 768];\n\
                 \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
                 \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
                 \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
                 \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_RN_{nt}_{h}_END;\n\
                 \x20   add.u32 %r29, %r6, %r28;\n\
                 \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r40; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
                 \x20   @%p9 st.global.f32 [%rd11], %fa{a0};\n\
                 \x20   add.u32 %r38, %r28, 1;\n\
                 \x20   setp.lt.u32 %p4, %r38, %r24;\n\
                 \x20   @%p4 add.u32 %r29, %r6, %r38;\n\
                 \x20   @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
                 \x20   @%p4 cvt.u64.u32 %rd12, %r40;\n\
                 \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   @%p4 shl.b64 %rd11, %rd11, 3;\n\
                 \x20   @%p4 cvt.u64.u32 %rd12, %r31;\n\
                 \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   @%p4 shl.b64 %rd11, %rd11, 2;\n\
                 \x20   @%p4 add.u64 %rd11, %rd3, %rd11;\n\
                 \x20   and.pred %p5, %p4, %p9;\n\
                 \x20   @%p5 st.global.f32 [%rd11], %fa{a1};\n\
                 \x20   add.u64 %rd13, %rd10, 1024;\n\
                 \x20   ld.shared.v2.f32 {{%fa{a2}, %fa{a3}}}, [%rd13 +   0];\n\
                 \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd13 + 256];\n\
                 \x20   add.rn.f32 %fa{a2}, %fa{a2}, %fx0; add.rn.f32 %fa{a3}, %fa{a3}, %fx1;\n\
                 \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd13 + 512];\n\
                 \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [%rd13 + 768];\n\
                 \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
                 \x20   add.rn.f32 %fa{a2}, %fa{a2}, %fx0; add.rn.f32 %fa{a3}, %fa{a3}, %fx1;\n\
                 \x20   add.u32 %r29, %r6, %r28;\n\
                 \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r41; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
                 \x20   @%p10 st.global.f32 [%rd11], %fa{a2};\n\
                 \x20   @!%p4 bra L_{lbl}_RN_{nt}_{h}_END;\n\
                 \x20   add.u32 %r29, %r6, %r38;\n\
                 \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r41; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
                 \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
                 \x20   @%p10 st.global.f32 [%rd11], %fa{a3};\n\
                 L_{lbl}_RN_{nt}_{h}_END:"
            );
        }
        let _ = writeln!(out, "L_{lbl}_RN_{nt}_END:");
    }
    let _ = writeln!(
        out,
        "    bra L_{lbl}_W0DONE;\n\
         L_{lbl}_INJ_SETUP:\n\
         \x20   mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
         \x20   add.u32 %r7, %r11, %r3; mov.u32 %r8, %r11;\n\
         \x20   setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r11, %r11;\n\
         \x20   shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
         \x20   mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_{lbl}_BF_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_{lbl}_BF_RED;\n\
         \x20   shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 +  0];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 16];\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for h in 0..2usize {
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h1 bra L_{lbl}_BF_SXDN;\n    add.u64 %rd24, %rd24, %rd_xstep;");
        }
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = h * 8192 + s * 128;
            let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%p_ld{h} ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
                 \x20   @%p_ld{h} cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
                 \x20   @%p_ld{h} cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
            );
        }
    }
    let _ = writeln!(out, "L_{lbl}_BF_SXDN:\n    bar.sync 0;");
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};\n\
             \x20   @%p_h1 ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 8192];\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa4, %fa5, %fa6, %fa7}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa4, %fa5, %fa6, %fa7}};"
        );
    }
    let _ = writeln!(
        out,
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 + 32];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 48];"
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 0];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};\n\
             \x20   @%p_h1 ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + 8192];\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa4, %fa5, %fa6, %fa7}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa4, %fa5, %fa6, %fa7}};"
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_{lbl}_BF_KB;\n\
         L_{lbl}_BF_RED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;"
    );
    for h in 0..2usize {
        let (a0, a1) = (h * 4, h * 4 + 1);
        let h8 = h * 8;
        if h > 0 {
            let _ = writeln!(out, "    @!%p_h1 bra L_{lbl}_W0DONE;\n    bar.sync 0;");
        }
        let _ = writeln!(
            out,
            "    st.shared.v2.f32 [%rd9 + 0], {{%fa{a0}, %fa{a1}}};\n\
             \x20   bar.sync 0;\n\
             \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_RB_{h}_END;\n\
             \x20   ld.shared.v2.f32 {{%fa{a0}, %fa{a1}}}, [%rd10 +   0];\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 256];\n\
             \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
             \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd10 + 512];\n\
             \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [%rd10 + 768];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
             \x20   add.rn.f32 %fa{a0}, %fa{a0}, %fx0; add.rn.f32 %fa{a1}, %fa{a1}, %fx1;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_RB_{h}_END;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9 st.global.f32 [%rd11], %fa{a0};\n\
             \x20   add.u32 %r38, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r38, %r24;\n\
             \x20   @%p4 add.u32 %r29, %r6, %r38;\n\
             \x20   @%p4 mul.wide.u32 %rd11, %r29, %r33;\n\
             \x20   @%p4 cvt.u64.u32 %rd12, %r7;\n\
             \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             \x20   @%p4 shl.b64 %rd11, %rd11, 3;\n\
             \x20   @%p4 cvt.u64.u32 %rd12, %r31;\n\
             \x20   @%p4 add.u64 %rd11, %rd11, %rd12;\n\
             \x20   @%p4 shl.b64 %rd11, %rd11, 2;\n\
             \x20   @%p4 add.u64 %rd11, %rd3, %rd11;\n\
             \x20   and.pred %p5, %p4, %p9;\n\
             \x20   @%p5 st.global.f32 [%rd11], %fa{a1};\n\
             L_{lbl}_RB_{h}_END:"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_W0DONE:\n\
         \x20   setp.eq.u32 %p2, %r1, 0;\n\
         \x20   @%p2 membar.gl;\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p5, %r0, 0; @%p5 bra L_{lbl}_CHK;\n\
         \x20   ld.param.u64 %rd21, [p_ctr];\n\
         \x20   mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
         \x20   mad.lo.u32 %r37, %r38, %r37, %r39;\n\
         \x20   cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
         \x20   atom.global.add.u32 %r40, [%rd21], 1;\n\
         \x20   st.shared.u32 [s_done], %r40;\n\
         \x20   setp.eq.u32 %p6, %r40, 7;\n\
         \x20   @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_{lbl}_CHK:\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.u32 %r40, [s_done];\n\
         \x20   setp.ne.u32 %p6, %r40, 7; @%p6 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
         \x20   @%p_inj bra L_{lbl}_RINJ;\n\
         \x20   shr.u32 %r41, %r0, 6; and.b32 %r42, %r0, 63;\n\
         \x20   add.u32 %r43, %r5, %r42;\n\
         \x20   and.b32 %r46, %r42, 1; setp.eq.u32 %p_even, %r46, 0;\n\
         \x20   setp.gt.f32 %p_inv, %finv, 0.0;\n\
         \x20   ld.param.u64 %rd15, [p_out_f16];"
    );
    // 128 threads = 2 rows x 64 cols per iter -> 8 iters cover 16 rows x 64 cols with zero warp waste!
    for it in 0..8usize {
        let row_add = it * 2;
        let _ = writeln!(
            out,
            "    add.u32 %r46, %r41, {row_add};\n\
             \x20   setp.lt.u32 %p2, %r46, %r24; setp.lt.u32 %p3, %r43, %r11; and.pred %p2, %p2, %p3;\n\
             \x20   mov.f32 %fv0, 0.0;\n\
             \x20   @!%p2 bra L_{lbl}_PACK_{it};\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, %r43;\n\
             \x20   cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fb0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
             L_{lbl}_PACK_{it}:\n\
             \x20   shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   shl.b32 %r45, %r44, 9; shl.b32 %r47, %r43, 1; add.u32 %r45, %r45, %r47;\n\
             \x20   cvt.u64.u32 %rd16, %r45; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   and.pred %p3, %p_even, %p2;\n\
             \x20   @%p3 st.global.b32 [%rd16], %mb0;"
        );
    }
    let _ = writeln!(
        out,
        "    ret;\n\
         L_{lbl}_RINJ:\n\
         \x20   setp.ge.u32 %p2, %r0, 32; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
         \x20   setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.u64 %rd15, [p_out_inj];"
    );
    for h in 0..2usize {
        let h8 = h * 8;
        let _ = writeln!(
            out,
            "    add.u32 %r46, %r41, {h8};\n\
             \x20   setp.ge.u32 %p3, %r46, %r24; @%p3 bra L_{lbl}_EXIT;\n\
             \x20   add.u32 %r44, %r6, %r46;\n\
             \x20   mul.lo.u32 %r45, %r44, %r33; add.u32 %r45, %r45, 256; add.u32 %r45, %r45, %r42;\n\
             \x20   cvt.u64.u32 %rd14, %r45; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fb0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   add.rn.f32 %fv0, %ft0, %ft0;\n\
             \x20   mul.lo.u32 %r45, %r44, %r30; add.u32 %r45, %r45, %r42;\n\
             \x20   cvt.u64.u32 %rd16, %r45; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   st.global.f32 [%rd16], %fv0;"
        );
    }
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// 32. `sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm16_bn16_2wg_sk4_qout_f32` (w2-r37, Lean-verified strict 0-ULP == bm8_bn16_qout)
/// Grid: `(nr/16 + ish/16 + (wsc!=0), ceil(M/16), 1)`, Block: `(256, 1, 1)`, SMEM: `8,192 B`.
/// 2 warp-groups (`wg0=Gate / cols 0..7`, `wg1=Up / cols 8..15`) across BM=16 rows: halves live registers
/// (`<= 64` regs -> 3 CTAs/SM -> ZERO tail wave on 196 CTAs @ M=64!) and halves SHGU critical path!
fn emit_fp8_rtr_shgu_bm16_bn16_2wg_qout(out: &mut String) {
    let sym = "sm120_w2_fp8_rtr_nvfp4_shgu_shs_bm16_bn16_2wg_sk4_qout_f32";
    let lbl = "W2RS16W";
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // 32. {sym} (w2-r37, 256T 2WG BM=16 BN=16 + fused qout, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry {sym}(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u64 p_oxq,\n\
             .param .u64 p_oxs,\n\
             .param .f32 p_boost,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {{\n\
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<14>, %pr0, %pr1, %p_h1, %p_oxq, %p_out, %p_r30, %p_w0, %p_w1, %p_nz, %pq, %p_wg1;\n\
             .reg .b16  %hsa, %hsb, %hs0, %hs1, %he0, %he1, %he_q, %hs_q0, %hs_q1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1, %hf_q;\n\
             .reg .u32  %r<46>, %r_wg, %r_lt, %rw<8>, %qn0, %qn1, %qnt, %rsb, %rq<3>;\n\
             .reg .u64  %rd<28>, %rd_w1, %rd_s1, %rd_oxq, %rd_oxs, %rd_q0, %rd_q1, %rd_xstep, %rd_x1;\n\
             .reg .f32  %fg<4>, %fgb<4>, %fu<4>, %fub<4>, %tb<4>, %tc<4>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu, %fsc_a;\n\
             .reg .f32  %fboost, %fq0, %fq1, %fmax, %ftq, %fa_q, %fsc_q, %fsq, %finv_q, %fzero_q;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r_wg, %r0, 7; setp.ne.u32 %p_wg1, %r_wg, 0;\n\
             and.b32 %r_lt, %r0, 127;\n\
             shr.u32 %r1, %r_lt, 5; and.b32 %r2, %r_lt, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_r30, %r3, 0;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 16;\n\
             setp.gt.u32 %p_h1, %r24, 8;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 5;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 4;\n\
             shr.u32 %r34, %r31, 4;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_{lbl}_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_{lbl}_SHGU;\n\
             bra L_{lbl}_SCALAR;\n\
         \n\
         L_{lbl}_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 4; shl.b32 %r38, %r_wg, 3; add.u32 %r7, %r5, %r38; add.u32 %r7, %r7, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r7, 7; mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r42, %r3, 8; setp.lt.u32 %pr1, %r42, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fgb0, 0.0; mov.f32 %fgb1, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_{lbl}_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             add.u64 %rd_x1, %rd24, %rd_xstep;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd21 +  0];\n\
             @%p9 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd21 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;\n\
             add.u64 %rd21, %rd6, %rd19;\n\
             mov.f32 %fsc_a, 0.0; @%p9 ld.global.nc.f32 %fsc_a, [%rd21];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n\
             mov.f32 %tc0, 0.0; mov.f32 %tc1, 0.0; mov.f32 %tc2, 0.0; mov.f32 %tc3, 0.0;"
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             \x20   mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tb0, %tb1, %tb2, %tb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%tb0, %tb1, %tb2, %tb3}};\n\
             \x20   mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%pr1 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_x1 + {x_off}];\n\
             \x20   @%pr1 cvt.rn.bf16x2.f32 %mb2, %fx1, %fx0;\n\
             \x20   @%pr1 cvt.rn.bf16x2.f32 %mb3, %fx3, %fx2;\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%tc0, %tc1, %tc2, %tc3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%tc0, %tc1, %tc2, %tc3}};"
        );
    }
    let _ = writeln!(
        out,
        "    fma.rn.f32 %fg0, %tb0, %fsc_a, %fg0; fma.rn.f32 %fg1, %tb1, %fsc_a, %fg1;\n\
         \x20   @%p_h1 fma.rn.f32 %fgb0, %tc0, %fsc_a, %fgb0; @%p_h1 fma.rn.f32 %fgb1, %tc1, %fsc_a, %fgb1;\n\
         \x20   add.u32 %r25, %r25, 4; bra L_{lbl}_RKB;\n\
         L_{lbl}_RRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r38, %r_wg, 10; shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3;\n\
         \x20   add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r38;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v2.f32 [%rd9 +    0], {{%fg0, %fg1}};\n\
         \x20   @%p_h1 st.shared.v2.f32 [%rd9 + 2048], {{%fgb0, %fgb1}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r26, %r38, %r27; cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fg0", "%fg1");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_RRED_H1;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_RRED_H1;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fg1;\n\
         L_{lbl}_RRED_H1:\n\
         \x20   @!%p_h1 bra L_{lbl}_EXIT;\n\
         \x20   add.u64 %rd10, %rd10, 2048;"
    );
    emit_sk4_tree_reduce_v2(out, "%rd10", "%fgb0", "%fgb1");
    let _ = writeln!(
        out,
        "    shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, 8;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fgb0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9 st.global.f32 [%rd11], %fgb1;\n\
         \x20   ret;\n\
         \n\
         L_{lbl}_SHGU:\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
         \x20   ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
         \x20   selp.u64 %rd1, %rd21, %rd1, %p_wg1;\n\
         \x20   selp.u64 %rd2, %rd22, %rd2, %p_wg1;\n\
         \x20   selp.f32 %fsg, %fsu, %fsg, %p_wg1;\n\
         \x20   ld.param.u64 %rd3, [p_outsh];\n\
         \x20   ld.param.u64 %rd_oxq, [p_oxq]; ld.param.u64 %rd_oxs, [p_oxs]; ld.param.f32 %fboost, [p_boost];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0; setp.ne.u64 %p_out, %rd3, 0;\n\
         \x20   mov.u32 %r11, %r31;\n\
         \x20   sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 4;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8; add.u64 %rd5, %rd1, %rd14;\n\
         \x20   mul.wide.u32 %rd14, %r8, %r14; add.u64 %rd14, %rd14, %rd8; add.u64 %rd_w1, %rd1, %rd14;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8; add.u64 %rd6, %rd2, %rd15;\n\
         \x20   mul.wide.u32 %rd15, %r8, %r13; add.u64 %rd15, %rd15, %rd8; add.u64 %rd_s1, %rd2, %rd15;\n\
         \x20   setp.lt.u32 %pr0, %r3, %r24;\n\
         \x20   add.u32 %r42, %r3, 8; setp.lt.u32 %pr1, %r42, %r24;\n\
         \x20   add.u32 %r18, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
         \x20   shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
         \x20   mov.f32 %fgb0, 0.0; mov.f32 %fgb1, 0.0; mov.f32 %fgb2, 0.0; mov.f32 %fgb3, 0.0;\n\
         \x20   mov.u32 %r25, %r1;\n\
         L_{lbl}_SKB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_SRED;\n\
         \x20   cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   add.u64 %rd_x1, %rd24, %rd_xstep;\n\
         \x20   shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
         \x20   shl.b32 %r29, %r25, 3; cvt.u64.u32 %rd19, %r29;\n\
         \x20   add.u64 %rd14, %rd5, %rd20; add.u64 %rd15, %rd_w1, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9  ld.global.cs.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd14];\n\
         \x20   @%p10 ld.global.cs.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd15];\n\
         \x20   add.u64 %rd14, %rd6, %rd19; add.u64 %rd15, %rd_s1, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9  ld.global.cs.b16 %hsa, [%rd14];\n\
         \x20   @%p10 ld.global.cs.b16 %hsb, [%rd15];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let wb_idx = 4 + w_idx;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{wb_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let x_off = sub * 16;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r37, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r37 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
            );
        }
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};\n\
             \x20   mov.b32 %mb2, 0; mov.b32 %mb3, 0;\n\
             \x20   @%pr1 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_x1 + {x_off}];\n\
             \x20   @%pr1 cvt.rn.f16x2.f32 %mb2, %fx1, %fx0;\n\
             \x20   @%pr1 cvt.rn.f16x2.f32 %mb3, %fx3, %fx2;\n\
             \x20   @%p_h1 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fgb0, %fgb1, %fgb2, %fgb3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%fgb0, %fgb1, %fgb2, %fgb3}};"
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r25, %r25, 4; bra L_{lbl}_SKB;\n\
         L_{lbl}_SRED:\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r38, %r_wg, 11; shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4;\n\
         \x20   add.u32 %r26, %r26, %r27; add.u32 %r26, %r26, %r38;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   st.shared.v4.f32 [%rd9 +    0], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   @%p_h1 st.shared.v4.f32 [%rd9 + 4096], {{%fgb0, %fgb1, %fgb2, %fgb3}};\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{lbl}_SJOIN;\n\
         \x20   add.u32 %r26, %r38, %r27; cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
         \x20   mul.rn.f32 %fg2, %fg2, %fsg; mul.rn.f32 %fg3, %fg3, %fsg;\n\
         \x20   @%p_wg1 st.shared.v4.f32 [%rd10 + 0], {{%fg0, %fg1, %fg2, %fg3}};\n\
         \x20   @!%p_h1 bra L_{lbl}_SJOIN;\n\
         \x20   add.u64 %rd13, %rd10, 4096;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd13", "%fgb0", "%fgb1", "%fgb2", "%fgb3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fgb0, %fgb0, %fsg; mul.rn.f32 %fgb1, %fgb1, %fsg;\n\
         \x20   mul.rn.f32 %fgb2, %fgb2, %fsg; mul.rn.f32 %fgb3, %fgb3, %fsg;\n\
         \x20   @%p_wg1 st.shared.v4.f32 [%rd13 + 0], {{%fgb0, %fgb1, %fgb2, %fgb3}};\n\
         L_{lbl}_SJOIN:\n\
         \x20   bar.sync 0;\n\
         \x20   or.b32 %r38, %r_wg, %r1; setp.ne.u32 %p2, %r38, 0; @%p2 bra L_{lbl}_EXIT;"
    );
    for (h, g_acc, u_acc, s_off) in [(0usize, "%fg", "%fu", 2048usize), (1usize, "%fgb", "%fub", 6144usize)] {
        let h8 = h * 8;
        if h == 1 {
            let _ = writeln!(out, "L_{lbl}_SH_H1:\n    @!%p_h1 bra L_{lbl}_EXIT;");
        }
        let next_lbl = if h == 0 { format!("L_{lbl}_SH_H1") } else { format!("L_{lbl}_EXIT") };
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{{u_acc}0, {u_acc}1, {u_acc}2, {u_acc}3}}, [%rd10 + {s_off}];\n\
             \x20   mul.rn.f32 %ft0, {g_acc}0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 {g_acc}0, {g_acc}0, %ft0; mul.rn.f32 {g_acc}0, {g_acc}0, {u_acc}0;\n\
             \x20   mul.rn.f32 %ft1, {g_acc}1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 {g_acc}1, {g_acc}1, %ft1; mul.rn.f32 {g_acc}1, {g_acc}1, {u_acc}1;\n\
             \x20   mul.rn.f32 %ft2, {g_acc}2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 {g_acc}2, {g_acc}2, %ft2; mul.rn.f32 {g_acc}2, {g_acc}2, {u_acc}2;\n\
             \x20   mul.rn.f32 %ft3, {g_acc}3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 {g_acc}3, {g_acc}3, %ft3; mul.rn.f32 {g_acc}3, {g_acc}3, {u_acc}3;\n\
             \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r28, {h8};\n\
             \x20   setp.lt.u32 %p3, %r28, %r24;\n\
             \x20   add.u32 %r39, %r28, 1;\n\
             \x20   setp.lt.u32 %p4, %r39, %r24;\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   add.u32 %r41, %r6, %r39;\n\
             \x20   @!%p_out bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   @!%p3 bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g_acc}0;\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g_acc}2;\n\
             \x20   @!%p4 bra L_{lbl}_SH_QOUT_{h};\n\
             \x20   mul.wide.u32 %rd11, %r41, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @%p9  st.global.f32 [%rd11 +  0], {g_acc}1;\n\
             \x20   @%p10 st.global.f32 [%rd11 + 32], {g_acc}3;\n\
             L_{lbl}_SH_QOUT_{h}:\n\
             \x20   @!%p_oxq bra {next_lbl};\n\
             \x20   and.pred %p_w0, %p_r30, %p3;\n\
             \x20   and.pred %p_w1, %p_r30, %p4;"
        );
        emit_bn16_row_quant_g16(out, &format!("{g_acc}0"), &format!("{g_acc}2"), "%r29", "%r5", "%r11", "%p_w0");
        emit_bn16_row_quant_g16(out, &format!("{g_acc}1"), &format!("{g_acc}3"), "%r41", "%r5", "%r11", "%p_w1");
    }
    let _ = writeln!(
        out,
        "    ret;\n\
         \n\
         L_{lbl}_SCALAR:\n\
         \x20   ld.param.u64 %rd4, [p_wsc_bf16];\n\
         \x20   ld.param.u64 %rd5, [p_outsc];\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
         \x20   min.u32 %r44, %r24, 8; mov.u32 %r45, %r6;\n\
         L_{lbl}_SC_HALF:\n\
         \x20   @%p_wg1 bra L_{lbl}_SCSYNC;"
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r18, %r_lt, 3;\n\
         \x20   mul.wide.u32 %rd7, %r45, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_{lbl}_SCL:\n\
         \x20   setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_{lbl}_SCRED;\n\
         \x20   cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd15];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r44; @!%p2 bra L_{lbl}_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCN:\n\
         \x20   add.u32 %r18, %r18, 1024; bra L_{lbl}_SCL;\n\
         L_{lbl}_SCRED:\n\
         \x20   mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;"
    );
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r44; @!%p2 bra L_{lbl}_SCSYNC;");
        }
        emit_warp_reduce_f32(out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    let _ = writeln!(
        out,
        "L_{lbl}_SCSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.lt.u32 %p4, %r0, %r44;\n\
         \x20   @!%p4 bra L_{lbl}_SCNEXT;\n\
         \x20   mov.u64 %rd8, s_red;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
         \x20   add.u32 %r29, %r45, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
         \x20   st.global.f32 [%rd11], %ft0;\n\
         L_{lbl}_SCNEXT:\n\
         \x20   @!%p_h1 bra L_{lbl}_EXIT;\n\
         \x20   setp.ne.u32 %p4, %r45, %r6; @%p4 bra L_{lbl}_EXIT;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r45, %r6, 8; sub.u32 %r44, %r24, 8; bra L_{lbl}_SC_HALF;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

fn build_raw_body() -> String {
    let mut out = String::with_capacity(320 * 1024);
    emit_s8_row_gemm_64m32n(&mut out);
    emit_hc_post_down_s8row(&mut out);
    emit_hc_down_bm16_bn16_sk8(&mut out);
    emit_hc_up_from_sk8_bn16_qout(
        &mut out,
        "sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm8_bn16_qout_f32",
        "W2HCU8",
        8,
    );
    emit_hc_up_from_sk8_bn16_qout(
        &mut out,
        "sm120_w2_nvfp4_hc_up_gate_mix_from_sk8_zstc_bm16_bn16_qout_f32",
        "W2HCU16",
        16,
    );
    emit_fp8_rtr_shgu_bm8_bn16_qout(&mut out);
    emit_rmsnorm_gated_sigmoid_nvfp4_boost(&mut out);
    emit_bf16_ab_pair_bn1_bm8(&mut out);
    emit_staged_filter_vram_tiles(&mut out);
    emit_quant_act_tiles_nvfp4_g16_boost(&mut out);
    emit_hc_down_bn16_sk8_fused_f16(&mut out);
    emit_hc_up_from_f16_bn16_bm8_qout(&mut out);
    emit_hc_up_from_f16_bn16_bm16_qout(&mut out);
    emit_bf16_ab_pair_bn4_bm8(&mut out);
    emit_hc_down_bm8_bn16_sk8(&mut out);
    emit_hc_up_from_sk8_bm8_bn8(&mut out);
    emit_fp8_rtr_shgu_bm8_bn8(&mut out);
    emit_hc_combine_norm_nvfp4_inj(&mut out);
    emit_mxf4_hc_up_gate_mix_64x64_k256(&mut out);
    emit_hc_up_from_sk8_bm8_bn16_2wg_qout(&mut out);
    emit_fp8_rtr_shgu_bm8_bn16_2wg_qout(&mut out);
    emit_bf16_ab_pair_bn1_bm2(&mut out);
    emit_bf16_ab_pair_bn2_bm4(&mut out);
    emit_hc_combine_norm_nvfp4_inj_bf16xn(&mut out);
    emit_mxf4_hc_up_gate_mix_64x64_k256_bf16xn(&mut out);
    emit_hc_combine_norm_nvfp4_inj_noxn(&mut out);
    emit_mxf4_hc_up_gate_mix_64x64_k256_noxn(&mut out);
    emit_hc_down_bn16_sk8_fused_f16_bm(
        &mut out,
        "sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_bm16_f32",
        "W2HCDF16",
        16,
    );
    emit_hc_down_bn16_sk8_fused_f16_bm(
        &mut out,
        "sm120_w2_nvfp4_hc_down_inj_bn16_sk8_fused_f16_bm32_f32",
        "W2HCDF32",
        32,
    );
    emit_hc_up_from_f16_bn16_bm32_qout(&mut out);
    emit_fp8_rtr_shgu_bm16_bn16_qout(&mut out);
    emit_qsa_gqa_prefill_bq1_bkv32_pp64_bf16(&mut out);
    emit_bf16_ab_pair_bn2_bm8(&mut out);
    emit_hc_down_bn64_sk8_fused_f16_bm16(&mut out);
    emit_fp8_rtr_shgu_bm16_bn16_2wg_qout(&mut out);
    out
}

/// Build Blackwell-only (`sm_120a` / `sm_121a`) Wave 2 Qwen4 PTX with native `e2m1x2` & `e4m3x2`.
pub fn build_sm120_w2_q4_ptx(target_arch: &str) -> String {
    let raw = build_raw_body();
    let mut pre = String::with_capacity(raw.len() + 16_384);
    let _ = writeln!(pre, ".version 8.7\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(pre, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let (src, dlo, dhi) = (t[0], t[1], t[2]);
            let _ = writeln!(
                pre,
                "    {{\n\
                 \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                 \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                 \x20   }}"
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    pre
}
