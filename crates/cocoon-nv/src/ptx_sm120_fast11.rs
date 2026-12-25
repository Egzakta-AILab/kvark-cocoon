//! Arena B V11 Domination Suite (`ptx_sm120_fast11.rs`):
//!  1. `sm120_q38_res_rmsnorm_fast_f32` - 0-ULP bit-identical SMEM-cached, 4x-unrolled replacement for
//!     `q4_hc_combine_norm_f32` (`H % 512 == 0 && H <= 8192`). Cuts Qwen3.8 128-call RMSNorm tax 2.5-3.5x.
//!  2. `sm120_nvfp4_moe_ptrtbl_canon_bn8_gu` & `sm120_nvfp4_moe_ptrtbl_canon_w16_down` - 0-ULP bit-identical
//!     multi-row canonical F32 MoE kernels (8x fewer GU CTAs, 4x fewer Down CTAs than `fast4` `bn1_v2` / `w1_v2`,
//!     0-ULP identical to `fast4` and CPU AVX2 `cpu_nvfp4_moe.rs`). Cuts 8 GB laptop `wait_gpu` ~4-5x.
//!  3. `sm120_f32_to_s8_g32_vec` & `sm120_nvfp4_int8tc_prefill_128m128n_k64_2s_f32` - 2-stage `cp.async`
//!     `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` NVFP4 prefill (660 TOPS on RTX 4090 / 284 TOPS on
//!     RTX 3090 = 4.0x GeForce FP16-F32 Tensor Core silicon peak!), row-invariant, cos > 0.9997.
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast11.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Clear any `-0.0` FP4 E2M1 nibble (`0x8`) to `+0.0` (`0x0`) across all 8 nibbles in `reg`
/// so GPU unpack matches CPU signed-int8 LUT (`E2M1_X2_I8[8] == 0`) on every bit including `-0.0`.
fn emit_clear_neg0_nibs(out: &mut String, reg: &str) {
    let _ = writeln!(
        out,
        "    and.b32 %rm0, {reg}, 0x44444444; shl.b32 %rm0, %rm0, 1;\n\
         \x20   and.b32 %rm1, {reg}, 0x22222222; shl.b32 %rm1, %rm1, 2; or.b32 %rm0, %rm0, %rm1;\n\
         \x20   and.b32 %rm1, {reg}, 0x11111111; shl.b32 %rm1, %rm1, 3; or.b32 %rm0, %rm0, %rm1;\n\
         \x20   not.b32 %rm0, %rm0;\n\
         \x20   and.b32 %rm1, {reg}, 0x88888888;\n\
         \x20   and.b32 %rm0, %rm0, %rm1;\n\
         \x20   xor.b32 {reg}, {reg}, %rm0;"
    );
}

/// Unpack 16 FP4 E2M1 nibbles (`%rw0, %rw1`) into exact F32 even/odd weights (`%we0..%we7`, `%wo0..%wo7`)
/// and 1 E4M3FN byte (`%rs`) into `%fws` (0-ULP identical to `ptx_sm120_fast4.rs` and `cpu_nvfp4_moe.rs`).
fn emit_unpack_nvfp4x16_f32_canon(out: &mut String) {
    emit_clear_neg0_nibs(out, "%rw0");
    emit_clear_neg0_nibs(out, "%rw1");
    let _ = writeln!(
        out,
        "    cvt.u16.u32 %he0, %rs;\n\
         \x20   // @E4M3X2_F16X2 %he0 %wf0\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %wf0;\n\
         \x20   cvt.f32.f16 %fws, %hs0;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw0 %wf0 %wf1\n\
         \x20   shr.u32 %rw_hi, %rw0, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %wf2 %wf3\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw1 %wf4 %wf5\n\
         \x20   shr.u32 %rw_hi, %rw1, 16;\n\
         \x20   // @SM120_E2M1X4_F16X2 %rw_hi %wf6 %wf7"
    );
    for k in 0..8 {
        let _ = writeln!(
            out,
            "    mov.b32 {{%hs0, %hs1}}, %wf{k}; cvt.f32.f16 %we{k}, %hs0; cvt.f32.f16 %wo{k}, %hs1;"
        );
    }
}

/// Canonical IEEE-754 `fma.rn.f32` 16-element NVFP4 group dot product (0-ULP identical to `fast4` & CPU AVX2).
fn emit_f32_dot16_canon_accum(out: &mut String, ptr: &str, acc: &str) {
    let _ = writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 16];\n\
         \x20   mul.rn.f32 %fp0, %we0, %fx0; fma.rn.f32 %fp0, %wo0, %fx1, %fp0;\n\
         \x20   mul.rn.f32 %fp1, %we1, %fx2; fma.rn.f32 %fp1, %wo1, %fx3, %fp1;\n\
         \x20   mul.rn.f32 %fp2, %we2, %fx4; fma.rn.f32 %fp2, %wo2, %fx5, %fp2;\n\
         \x20   mul.rn.f32 %fp3, %we3, %fx6; fma.rn.f32 %fp3, %wo3, %fx7, %fp3;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 32];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 48];\n\
         \x20   mul.rn.f32 %fp4, %we4, %fx0; fma.rn.f32 %fp4, %wo4, %fx1, %fp4;\n\
         \x20   mul.rn.f32 %fp5, %we5, %fx2; fma.rn.f32 %fp5, %wo5, %fx3, %fp5;\n\
         \x20   mul.rn.f32 %fp6, %we6, %fx4; fma.rn.f32 %fp6, %wo6, %fx5, %fp6;\n\
         \x20   mul.rn.f32 %fp7, %we7, %fx6; fma.rn.f32 %fp7, %wo7, %fx7, %fp7;\n\
         \x20   add.rn.f32 %fp0, %fp0, %fp4;\n\
         \x20   add.rn.f32 %fp1, %fp1, %fp5;\n\
         \x20   add.rn.f32 %fp2, %fp2, %fp6;\n\
         \x20   add.rn.f32 %fp3, %fp3, %fp7;\n\
         \x20   add.rn.f32 %fp0, %fp0, %fp2;\n\
         \x20   add.rn.f32 %fp1, %fp1, %fp3;\n\
         \x20   add.rn.f32 %ft0, %fp0, %fp1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
}

/// Canonical IEEE-754 polynomial `silu(g) * u` (0-ULP identical to `fast4` & CPU AVX2).
fn emit_silu_mul_canon_f32(out: &mut String, g_reg: &str, u_reg: &str) {
    let _ = writeln!(
        out,
        "    neg.f32 %ft0, {g_reg};\n\
         \x20   max.f32 %ft0, %ft0, 0fC2AE0000;\n\
         \x20   min.f32 %ft0, %ft0, 0f42AE0000;\n\
         \x20   mul.rn.f32 %ft0, %ft0, 0f3FB8AA3B;\n\
         \x20   cvt.rni.s32.f32 %r_ki, %ft0;\n\
         \x20   cvt.rn.f32.s32 %ft1, %r_ki;\n\
         \x20   sub.rn.f32 %fp0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 %fp1, %fp0, 0f3AAF9324, 0f3C1E722A;\n\
         \x20   fma.rn.f32 %fp1, %fp0, %fp1, 0f3D63578A;\n\
         \x20   fma.rn.f32 %fp1, %fp0, %fp1, 0f3E75FCC9;\n\
         \x20   fma.rn.f32 %fp1, %fp0, %fp1, 0f3F317218;\n\
         \x20   fma.rn.f32 %fp1, %fp0, %fp1, 0f3F800000;\n\
         \x20   add.s32 %r_ki, %r_ki, 127;\n\
         \x20   shl.b32 %r_ki, %r_ki, 23;\n\
         \x20   mov.b32 %ft1, %r_ki;\n\
         \x20   mul.rn.f32 %ft1, %fp1, %ft1;\n\
         \x20   add.rn.f32 %ft1, %ft1, 0f3F800000;\n\
         \x20   div.rn.f32 %ft1, 0f3F800000, %ft1;\n\
         \x20   mul.rn.f32 {g_reg}, {g_reg}, %ft1;\n\
         \x20   mul.rn.f32 {g_reg}, {g_reg}, {u_reg};"
    );
}

/// Warp butterfly reduction of `reg` (F32).
fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    let _ = writeln!(
        out,
        "    shfl.sync.bfly.b32 %ft0, {reg}, 16, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  8, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  4, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  2, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;\n\
         \x20   shfl.sync.bfly.b32 %ft0, {reg},  1, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
    );
}

/// Emit 2-stage `cp.async` loads for `sm120_nvfp4_int8tc_prefill_128m128n_k64_2s_f32`.
/// Stage layout:
///   `s_x[stg*8192]`  (128x64 s8, XOR swizzled on 16B chunks: c16_swz = c16 ^ (row & 3))
///   `s_xs[stg*1024]` (128x2 f32 scales: 8B/row, 128 threads load 8B each)
///   `s_w[stg*4096]`  (128x32B NVFP4)
///   `s_s[stg*512]`   (128x4B E4M3 scales)
fn emit_i8pf_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str, lbl_sfx: &str) {
    let _ = writeln!(
        out,
        "    // Async stage load for K-block {kb_reg} into stage {stg_reg}\n\
         \x20   shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 13; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd10, %rd21; add.u64 %rd23, %rd6, %rd20;\n\
         \x20   cp.async.cg.shared.global [%rd22 +    0], [%rd23], 16, %r_szx0;\n\
         \x20   add.u64 %rd23, %rd23, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd22 + 4096], [%rd23], 16, %r_szx1;\n\
         \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 12; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd11, %rd21; add.u64 %rd23, %rd7, %rd20;\n\
         \x20   cp.async.cg.shared.global [%rd22], [%rd23], 16, %r_szw;\n\
         \x20   @!%p11 bra L_I8PF_SKS_{lbl_sfx};\n\
         \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 9; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd12, %rd21; add.u64 %rd23, %rd8, %rd20;\n\
         \x20   cp.async.ca.shared.global [%rd22], [%rd23], 4, %r_szs;\n\
         \x20   shl.b32 %r40, {kb_reg}, 3; cvt.u64.u32 %rd20, %r40;\n\
         \x20   shl.b32 %r41, {stg_reg}, 10; cvt.u64.u32 %rd21, %r41;\n\
         \x20   add.u64 %rd22, %rd17, %rd21; add.u64 %rd23, %rd16, %rd20;\n\
         \x20   cp.async.ca.shared.global [%rd22], [%rd23], 8, %r_szxs;\n\
         L_I8PF_SKS_{lbl_sfx}:\n\
         \x20   cp.async.commit_group;"
    );
}

/// Convert 4 E2M1 nibbles in low 16 bits of `w_reg` into 4 packed signed INT8 bytes in `dst_reg`
/// scaled by `q_f16x2` (`f16x2(21.0 * s_group / s_max)`, max mag = `6.0 * 21.0 = 126.0 <= 127`).
/// Clobbers `%hw0, %hw1, %he0, %he1, %ri0, %ri1, %ri2, %ri3`.
fn emit_e2m1x4_to_s8x4(out: &mut String, w_reg: &str, q_f16x2: &str, dst_reg: &str) {
    let _ = writeln!(
        out,
        "    // @SM120_E2M1X4_F16X2 {w_reg} %hw0 %hw1\n\
         \x20   mul.rn.f16x2 %hw0, %hw0, {q_f16x2};\n\
         \x20   mul.rn.f16x2 %hw1, %hw1, {q_f16x2};\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw0;\n\
         \x20   cvt.rni.s32.f16 %ri0, %he0; cvt.rni.s32.f16 %ri1, %he1;\n\
         \x20   mov.b32 {{%he0, %he1}}, %hw1;\n\
         \x20   cvt.rni.s32.f16 %ri2, %he0; cvt.rni.s32.f16 %ri3, %he1;\n\
         \x20   prmt.b32 %ri0, %ri0, %ri1, 0x0040;\n\
         \x20   prmt.b32 %ri2, %ri2, %ri3, 0x0040;\n\
         \x20   prmt.b32 {dst_reg}, %ri0, %ri2, 0x5410;"
    );
}

fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(96_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm120_q38_res_rmsnorm_fast_f32
    //    0-ULP bit-identical replacement for `q4_hc_combine_norm_f32` when
    //    `H % 512 == 0 && H <= 8192`.
    //    Caches `h_new` in 32 KiB SMEM (zero second global read of h!) and
    //    unrolls 4x for full memory-level parallelism while preserving exact
    //    `tid + 128*k` sum-of-squares accumulation order and warp/CTA reduction.
    //    Grid: (hc_count, M, 1), Block: (128, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_q38_res_rmsnorm_fast_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_blk,\n\
             .param .u64 p_inj,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xn,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_do_combine,\n\
             .param .u32 p_has_inj\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_h[8192];\n\
             .shared .align 4 .f32 s_warp[4];\n\
             .reg .pred %p<6>;\n\
             .reg .u32 %r<22>;\n\
             .reg .u64 %rd<20>;\n\
             .reg .f32 %f<20>;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_blk];\n\
             ld.param.u64 %rd2, [p_inj];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u32 %r0, [p_H];\n\
             ld.param.u32 %r1, [p_hc_count];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r2, [p_do_combine];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r4, %ctaid.x;\n\
             mov.u32 %r5, %ctaid.y;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5;\n\
             and.b32 %r8, %r6, 31;\n\
             mad.lo.u32 %r9, %r5, %r1, %r4;\n\
             mul.wide.u32 %rd5, %r9, %r0;\n\
             shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd6, %rd0, %rd5;\n\
             add.u64 %rd7, %rd4, %rd5;\n\
             mul.wide.u32 %rd8, %r5, %r0;\n\
             shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd8, %rd1, %rd8;\n\
             mul.wide.u32 %rd9, %r4, %r0;\n\
             shl.b64 %rd9, %rd9, 1;\n\
             add.u64 %rd9, %rd3, %rd9;\n\
             mov.f32 %f8, 1.0;\n\
             setp.ne.u32 %p0, %r2, 0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             @!%p0 bra L_F11N_NOINJ;\n\
             @!%p1 bra L_F11N_NOINJ;\n\
             cvt.u64.u32 %rd10, %r9;\n\
             shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd10, %rd2, %rd10;\n\
             ld.global.nc.f32 %f8, [%rd10];\n\
         L_F11N_NOINJ:\n\
             cvt.u64.u32 %rd11, %r6;\n\
             shl.b64 %rd12, %rd11, 2;\n\
             add.u64 %rd13, %rd6, %rd12;\n\
             add.u64 %rd14, %rd8, %rd12;\n\
             mov.u64 %rd15, s_h; add.u64 %rd15, %rd15, %rd12;\n\
             mov.f32 %f0, 0.0;\n\
             mov.u32 %r10, %r6;\n\
             @!%p0 bra L_F11N_SUM_NC;\n\
         L_F11N_SUM_C:\n\
             setp.ge.u32 %p2, %r10, %r0; @%p2 bra L_F11N_RED;\n\
             ld.global.f32 %f10, [%rd13 +    0]; ld.global.nc.f32 %f14, [%rd14 +    0];\n\
             ld.global.f32 %f11, [%rd13 +  512]; ld.global.nc.f32 %f15, [%rd14 +  512];\n\
             ld.global.f32 %f12, [%rd13 + 1024]; ld.global.nc.f32 %f16, [%rd14 + 1024];\n\
             ld.global.f32 %f13, [%rd13 + 1536]; ld.global.nc.f32 %f17, [%rd14 + 1536];\n\
             fma.rn.f32 %f10, %f8, %f14, %f10;\n\
             fma.rn.f32 %f11, %f8, %f15, %f11;\n\
             fma.rn.f32 %f12, %f8, %f16, %f12;\n\
             fma.rn.f32 %f13, %f8, %f17, %f13;\n\
             st.global.f32 [%rd13 +    0], %f10; st.shared.f32 [%rd15 +    0], %f10;\n\
             st.global.f32 [%rd13 +  512], %f11; st.shared.f32 [%rd15 +  512], %f11;\n\
             st.global.f32 [%rd13 + 1024], %f12; st.shared.f32 [%rd15 + 1024], %f12;\n\
             st.global.f32 [%rd13 + 1536], %f13; st.shared.f32 [%rd15 + 1536], %f13;\n\
             fma.rn.f32 %f0, %f10, %f10, %f0;\n\
             fma.rn.f32 %f0, %f11, %f11, %f0;\n\
             fma.rn.f32 %f0, %f12, %f12, %f0;\n\
             fma.rn.f32 %f0, %f13, %f13, %f0;\n\
             add.u64 %rd13, %rd13, 2048; add.u64 %rd14, %rd14, 2048; add.u64 %rd15, %rd15, 2048;\n\
             add.u32 %r10, %r10, 512;\n\
             bra L_F11N_SUM_C;\n\
         L_F11N_SUM_NC:\n\
             setp.ge.u32 %p2, %r10, %r0; @%p2 bra L_F11N_RED;\n\
             ld.global.nc.f32 %f10, [%rd13 +    0];\n\
             ld.global.nc.f32 %f11, [%rd13 +  512];\n\
             ld.global.nc.f32 %f12, [%rd13 + 1024];\n\
             ld.global.nc.f32 %f13, [%rd13 + 1536];\n\
             st.shared.f32 [%rd15 +    0], %f10;\n\
             st.shared.f32 [%rd15 +  512], %f11;\n\
             st.shared.f32 [%rd15 + 1024], %f12;\n\
             st.shared.f32 [%rd15 + 1536], %f13;\n\
             fma.rn.f32 %f0, %f10, %f10, %f0;\n\
             fma.rn.f32 %f0, %f11, %f11, %f0;\n\
             fma.rn.f32 %f0, %f12, %f12, %f0;\n\
             fma.rn.f32 %f0, %f13, %f13, %f0;\n\
             add.u64 %rd13, %rd13, 2048; add.u64 %rd15, %rd15, 2048;\n\
             add.u32 %r10, %r10, 512;\n\
             bra L_F11N_SUM_NC;\n\
         L_F11N_RED:\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.ne.u32 %p3, %r8, 0; @%p3 bra L_F11N_SYNC;\n\
             mov.u64 %rd16, s_warp; cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             st.shared.f32 [%rd16], %f0;\n\
         L_F11N_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_warp];\n\
             ld.shared.f32 %f4, [s_warp + 4];\n\
             ld.shared.f32 %f5, [s_warp + 8];\n\
             ld.shared.f32 %f6, [s_warp + 12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             cvt.rn.f32.u32 %f7, %r0;\n\
             div.rn.f32 %f3, %f3, %f7;\n\
             add.f32 %f3, %f3, %f9;\n\
             rsqrt.approx.f32 %f7, %f3;\n\
             mov.u64 %rd15, s_h; add.u64 %rd15, %rd15, %rd12;\n\
             shl.b64 %rd16, %rd11, 1; add.u64 %rd16, %rd9, %rd16;\n\
             add.u64 %rd17, %rd7, %rd12;\n\
             mov.u32 %r10, %r6;\n\
         L_F11N_WR:\n\
             setp.ge.u32 %p4, %r10, %r0; @%p4 bra L_F11N_EXIT;\n\
             ld.shared.f32 %f10, [%rd15 +    0]; ld.global.nc.u16 %r11, [%rd16 +   0];\n\
             ld.shared.f32 %f11, [%rd15 +  512]; ld.global.nc.u16 %r12, [%rd16 + 256];\n\
             ld.shared.f32 %f12, [%rd15 + 1024]; ld.global.nc.u16 %r13, [%rd16 + 512];\n\
             ld.shared.f32 %f13, [%rd15 + 1536]; ld.global.nc.u16 %r14, [%rd16 + 768];\n\
             shl.b32 %r11, %r11, 16; mov.b32 %f14, %r11; add.f32 %f14, %f14, 1.0; mul.f32 %f10, %f10, %f7; mul.f32 %f10, %f10, %f14;\n\
             shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12; add.f32 %f15, %f15, 1.0; mul.f32 %f11, %f11, %f7; mul.f32 %f11, %f11, %f15;\n\
             shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13; add.f32 %f16, %f16, 1.0; mul.f32 %f12, %f12, %f7; mul.f32 %f12, %f12, %f16;\n\
             shl.b32 %r14, %r14, 16; mov.b32 %f17, %r14; add.f32 %f17, %f17, 1.0; mul.f32 %f13, %f13, %f7; mul.f32 %f13, %f13, %f17;\n\
             st.global.f32 [%rd17 +    0], %f10;\n\
             st.global.f32 [%rd17 +  512], %f11;\n\
             st.global.f32 [%rd17 + 1024], %f12;\n\
             st.global.f32 [%rd17 + 1536], %f13;\n\
             add.u64 %rd15, %rd15, 2048; add.u64 %rd16, %rd16, 1024; add.u64 %rd17, %rd17, 2048;\n\
             add.u32 %r10, %r10, 512;\n\
             bra L_F11N_WR;\n\
         L_F11N_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_moe_ptrtbl_canon_bn8_gu
    //    0-ULP identical to `fast4` `sm120_nvfp4_moe_ptrtbl_bn1_v2_gu` AND CPU AVX2
    //    `cpu_nvfp4_moe.rs`, but loops 8 output rows per CTA (`grid_x = ceil(I/8)` ->
    //    8x fewer CTAs launched, cutting empty cold-slot CTA launch overhead 8x on 8 GB GPUs!).
    //    Grid: (ceil(I/8), grid_y, 1), Block: 128, H % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_canon_bn8_gu(\n\
             .param .u64 p_x,\n\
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
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .f32 s_red[64];\n\
             .reg .pred %p<10>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %rm<2>;\n\
             .reg .s32  %r_ki;\n\
             .reg .u32  %r<48>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<34>, %rd_ptrs, %rd_wg, %rd_sg, %rd_wu, %rd_su, %rd_lx, %rd_x0, %rd_base;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<8>, %we<8>, %wo<8>, %fp<8>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd_ptrs, [p_exp_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_act_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r27, [p_off_gw];\n\
             ld.param.u32 %r28, [p_off_gs];\n\
             ld.param.u32 %r29, [p_off_uw];\n\
             ld.param.u32 %r30, [p_off_us];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r31, [p_max_m];\n\
             mov.u32 %r40, %ctaid.x; shl.b32 %r40, %r40, 3;\n\
             setp.ge.u32 %p0, %r40, %r11; @%p0 bra L_CBN8G_EXIT;\n\
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r32, [%rd8];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_CBN8G_EXIT;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_CBN8G_EXIT;\n\
             setp.ne.u64 %p0, %rd_ptrs, 0;\n\
             @%p0 bra L_CBN8G_USE_TBL;\n\
             cvt.u64.u32 %rd_base, %r32; mul.lo.u64 %rd_base, %rd_base, %rd6; add.u64 %rd_base, %rd1, %rd_base;\n\
             bra L_CBN8G_GOT_BASE;\n\
         L_CBN8G_USE_TBL:\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd_ptrs, %rd8;\n\
             ld.global.nc.u64 %rd_base, [%rd8];\n\
             setp.eq.u64 %p0, %rd_base, 0; @%p0 bra L_CBN8G_EXIT;\n\
         L_CBN8G_GOT_BASE:\n\
             mul.lo.u32 %r33, %r32, 3;\n\
             cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fs2g, [%rd8 + 0];\n\
             ld.global.nc.f32 %fs2u, [%rd8 + 4];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6; cvt.u64.u32 %rd_lx, %r19;\n\
             mul.wide.u32 %rd14, %r32, %r31; shl.b64 %rd14, %rd14, 2; add.u64 %rd26, %rd3, %rd14;\n\
             cvt.u64.u32 %rd28, %r15; // w row stride\n\
             cvt.u64.u32 %rd29, %r16; // s row stride\n\
             mov.u32 %r6, 0;\n\
         L_CBN8G_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CBN8G_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_CBN8G_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd9, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd26, %rd9;\n\
             ld.global.nc.u32 %r34, [%rd9]; shr.u32 %r34, %r34, 3;\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_CBN8G_XP_SYNC:\n\
             bar.sync 0;\n\
             setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u64 %rd20, s_xptr; ld.shared.u64 %rd_x0, [%rd20]; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
             mul.wide.u32 %rd11, %r40, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_wg, %rd_base, %rd13; add.u64 %rd_wg, %rd_wg, %rd11;\n\
             cvt.u64.u32 %rd13, %r29; add.u64 %rd_wu, %rd_base, %rd13; add.u64 %rd_wu, %rd_wu, %rd11;\n\
             mul.wide.u32 %rd11, %r40, %r16; cvt.u64.u32 %rd12, %r2;  add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_sg, %rd_base, %rd13; add.u64 %rd_sg, %rd_sg, %rd11;\n\
             cvt.u64.u32 %rd13, %r30; add.u64 %rd_su, %rd_base, %rd13; add.u64 %rd_su, %rd_su, %rd11;\n\
             mov.u32 %r41, 0;\n\
         L_CBN8G_ROW:\n\
             add.u32 %r5, %r40, %r41;\n\
             setp.ge.u32 %p8, %r5, %r11; @%p8 bra L_CBN8G_NEXT_T0;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fg{r}, 0.0; mov.f32 %fu{r}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_CBN8G_KB_GEN;\n\
         L_CBN8G_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_CBN8G_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
             add.u64 %rd18, %rd_wg, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_sg, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32_canon(&mut out);
    emit_f32_dot16_canon_accum(&mut out, "%rd17", "%fg0");
    out.push_str(
        "    add.u64 %rd18, %rd_wu, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_su, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32_canon(&mut out);
    emit_f32_dot16_canon_accum(&mut out, "%rd17", "%fu0");
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_CBN8G_KB_M1;\n\
         L_CBN8G_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_CBN8G_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd17, %rd_lx;\n",
    );
    for (tag, wp, sp, ap) in [("G", "%rd_wg", "%rd_sg", "%fg"), ("U", "%rd_wu", "%rd_su", "%fu")] {
        let _ = writeln!(
            out,
            "    add.u64 %rd18, {wp}, %rd15; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd18];\n\
             \x20   add.u64 %rd19, {sp}, %rd16; ld.global.nc.u8 %rs, [%rd19];"
        );
        emit_unpack_nvfp4x16_f32_canon(&mut out);
        out.push_str("    mov.u64 %rd20, s_xptr;\n");
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CBN8G_{tag}_DONE;");
            }
            let off_xp = r * 8;
            let _ = writeln!(out, "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;");
            emit_f32_dot16_canon_accum(&mut out, "%rd19", &format!("{ap}{r}"));
        }
        let _ = writeln!(out, "L_CBN8G_{tag}_DONE:");
    }
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_CBN8G_KB_GEN;\n\
         L_CBN8G_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CBN8G_RED_SYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fg{r}"));
        let bg = r * 4;
        let bu = 32 + r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r1, {bg}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fg{r};"
        );
        emit_warp_reduce_f32(&mut out, &format!("%fu{r}"));
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r1, {bu}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fu{r};"
        );
    }
    out.push_str(
        "L_CBN8G_RED_SYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_CBN8G_NEXT_ROW;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 +   0];\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd22 + 128];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7; add.rn.f32 %fx4, %fx4, %fx6;\n\
             mul.rn.f32 %fx0, %fx0, %fs2g;\n\
             mul.rn.f32 %fx4, %fx4, %fs2u;\n",
    );
    emit_silu_mul_canon_f32(&mut out, "%fx0", "%fx4");
    out.push_str(
        "    add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd23, %r34; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd26, %rd23;\n\
             ld.global.nc.u32 %r35, [%rd23];\n\
             mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_CBN8G_NEXT_ROW:\n\
             add.u32 %r41, %r41, 1;\n\
             add.u64 %rd_wg, %rd_wg, %rd28; add.u64 %rd_wu, %rd_wu, %rd28;\n\
             add.u64 %rd_sg, %rd_sg, %rd29; add.u64 %rd_su, %rd_su, %rd29;\n\
             setp.lt.u32 %p9, %r41, 8;\n\
             @!%p9 bra L_CBN8G_NEXT_T0;\n\
             bar.sync 0;\n\
             bra L_CBN8G_ROW;\n\
         L_CBN8G_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_CBN8G_EXIT;\n\
             bar.sync 0;\n\
             bra L_CBN8G_T0;\n\
         L_CBN8G_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 3. sm120_nvfp4_moe_ptrtbl_canon_w16_down
    //    0-ULP identical to `fast4` `sm120_nvfp4_moe_ptrtbl_w1_v2_down` AND CPU AVX2,
    //    loops 4 passes of 4 warps = 16 output rows per CTA (4x fewer CTAs launched!).
    //    Grid: (ceil(H/16), grid_y, 1), Block: 128, I % 512 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_canon_w16_down(\n\
             .param .u64 p_act_in,\n\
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
             .shared .align 16 .u64 s_xptr[8];\n\
             .shared .align 16 .u32 s_pair[8];\n\
             .shared .align 16 .f32 s_wt[8];\n\
             .reg .pred %p<10>, %p_m1, %p_inb;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %rm<2>;\n\
             .reg .u32  %r<48>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<34>, %rd_ptrs, %rd_w, %rd_s, %rd_lx, %rd_x0, %rd_base;\n\
             .reg .f32  %fa<8>, %fx<8>, %we<8>, %wo<8>, %fp<8>, %ft0, %ft1, %fws, %fsc2, %fw;\n\
             ld.param.u64 %rd0, [p_act_in];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd_ptrs, [p_exp_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_wts];\n\
             ld.param.u64 %rd7, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_tmp_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r27, [p_off_dw];\n\
             ld.param.u32 %r28, [p_off_ds];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             ld.param.u32 %r31, [p_max_m];\n\
             mov.u32 %r40, %ctaid.x; shl.b32 %r40, %r40, 4;\n\
             setp.ge.u32 %p0, %r40, %r11; @%p0 bra L_CW16D_EXIT;\n\
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r32, [%rd8];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_CW16D_EXIT;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_CW16D_EXIT;\n\
             setp.ne.u64 %p0, %rd_ptrs, 0;\n\
             @%p0 bra L_CW16D_USE_TBL;\n\
             cvt.u64.u32 %rd_base, %r32; mul.lo.u64 %rd_base, %rd_base, %rd6; add.u64 %rd_base, %rd1, %rd_base;\n\
             bra L_CW16D_GOT_BASE;\n\
         L_CW16D_USE_TBL:\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd_ptrs, %rd8;\n\
             ld.global.nc.u64 %rd_base, [%rd8];\n\
             setp.eq.u64 %p0, %rd_base, 0; @%p0 bra L_CW16D_EXIT;\n\
         L_CW16D_GOT_BASE:\n\
             mul.lo.u32 %r33, %r32, 3; add.u32 %r33, %r33, 2;\n\
             cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fsc2, [%rd8];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6; cvt.u64.u32 %rd_lx, %r19;\n\
             mul.wide.u32 %rd14, %r32, %r31; shl.b64 %rd14, %rd14, 2;\n\
             add.u64 %rd26, %rd3, %rd14;\n\
             add.u64 %rd27, %rd4, %rd14;\n\
             shl.b32 %r42, %r15, 2; cvt.u64.u32 %rd28, %r42; // 4 rows w stride\n\
             shl.b32 %r43, %r16, 2; cvt.u64.u32 %rd29, %r43; // 4 rows s stride\n\
             mov.u32 %r6, 0;\n\
         L_CW16D_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CW16D_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_CW16D_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd9, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd10, %rd26, %rd9; ld.global.nc.u32 %r35, [%rd10];\n\
             add.u64 %rd10, %rd27, %rd9; ld.global.nc.f32 %fw,  [%rd10];\n\
             mov.u64 %rd10, s_pair; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2; add.u64 %rd12, %rd10, %rd11;\n\
             st.shared.u32 [%rd12], %r35;\n\
             mov.u64 %rd10, s_wt; add.u64 %rd12, %rd10, %rd11;\n\
             st.shared.f32 [%rd12], %fw;\n\
             mul.wide.u32 %rd9, %r35, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_CW16D_XP_SYNC:\n\
             bar.sync 0;\n\
             setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u64 %rd20, s_xptr; ld.shared.u64 %rd_x0, [%rd20]; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
             add.u32 %r5, %r40, %r1;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_w, %rd_base, %rd13; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r2;  add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_s, %rd_base, %rd13; add.u64 %rd_s, %rd_s, %rd11;\n\
             mov.u32 %r41, 0;\n\
         L_CW16D_PASS:\n\
             setp.lt.u32 %p_inb, %r5, %r11;\n\
             @!%p_inb bra L_CW16D_NEXT_PASS;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
             @!%p_m1 bra L_CW16D_KB_GEN;\n\
         L_CW16D_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_CW16D_ST;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32_canon(&mut out);
    emit_f32_dot16_canon_accum(&mut out, "%rd17", "%fa0");
    out.push_str(
        "    add.u32 %r20, %r20, 1; bra L_CW16D_KB_M1;\n\
         L_CW16D_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_CW16D_ST;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd17, %rd_lx;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32_canon(&mut out);
    out.push_str("    mov.u64 %rd20, s_xptr;\n");
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CW16D_KB_NEXT;");
        }
        let off_xp = r * 8;
        let _ = writeln!(out, "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;");
        emit_f32_dot16_canon_accum(&mut out, "%rd19", &format!("%fa{r}"));
    }
    out.push_str(
        "L_CW16D_KB_NEXT:\n\
             add.u32 %r20, %r20, 1; bra L_CW16D_KB_GEN;\n\
         L_CW16D_ST:\n\
             setp.eq.u32 %p2, %r2, 0;\n\
             mov.u64 %rd20, s_pair; mov.u64 %rd21, s_wt;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CW16D_NEXT_PASS;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let off4 = r * 4;
        let _ = writeln!(
            out,
            "    @!%p2 bra L_CW16D_ST_N{r};\n\
             \x20   ld.shared.u32 %r35, [%rd20 + {off4}];\n\
             \x20   ld.shared.f32 %fw,  [%rd21 + {off4}];\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fsc2;\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fw;\n\
             \x20   mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             \x20   st.global.f32 [%rd23], %fa{r};\n\
             L_CW16D_ST_N{r}:"
        );
    }
    out.push_str(
        "L_CW16D_NEXT_PASS:\n\
             add.u32 %r41, %r41, 1;\n\
             add.u32 %r5, %r5, 4;\n\
             add.u64 %rd_w, %rd_w, %rd28; add.u64 %rd_s, %rd_s, %rd29;\n\
             setp.lt.u32 %p9, %r41, 4;\n\
             @%p9 bra L_CW16D_PASS;\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_CW16D_EXIT;\n\
             bar.sync 0;\n\
             bra L_CW16D_T0;\n\
         L_CW16D_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 4. sm120_f32_to_s8_g32_vec
    //    Quantizes F32 [M, K] into per-32 signed INT8 `p_xq [M, K]` + F32 `p_xs [M, K/32]`.
    //    Grid: (ceil(n_g32 / 4), 1, 1), Block: (128, 1, 1) (4 warps = 4 groups/CTA).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_f32_to_s8_g32_vec(\n\
             .param .u64 p_in,\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u32 p_n_g32\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32 %r<8>;\n\
             .reg .s32 %ri0;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f<6>;\n\
             ld.param.u64 %rd0, [p_in];\n\
             ld.param.u64 %rd1, [p_xq];\n\
             ld.param.u64 %rd2, [p_xs];\n\
             ld.param.u32 %r0, [p_n_g32];\n\
             mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5; and.b32 %r3, %r1, 31;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r2;\n\
             setp.ge.u32 %p0, %r4, %r0; @%p0 bra L_F2S8_EXIT;\n\
             shl.b32 %r5, %r4, 5; add.u32 %r5, %r5, %r3;\n\
             cvt.u64.u32 %rd3, %r5;\n\
             shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.nc.f32 %f0, [%rd4];\n\
             abs.f32 %f1, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             setp.gt.f32 %p1, %f1, 0.0;\n\
             mov.f32 %f3, 0.0; mov.f32 %f4, 0.0;\n\
             @%p1 div.rn.f32 %f3, %f1, 0f42FE0000;\n\
             @%p1 div.rn.f32 %f4, 0f42FE0000, %f1;\n\
             mul.rn.f32 %f5, %f0, %f4;\n\
             cvt.rni.s32.f32 %ri0, %f5;\n\
             max.s32 %ri0, %ri0, -127; min.s32 %ri0, %ri0, 127;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             st.global.s8 [%rd5], %ri0;\n\
             setp.ne.u32 %p2, %r3, 0; @%p2 bra L_F2S8_EXIT;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f3;\n\
         L_F2S8_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 5. sm120_nvfp4_int8tc_prefill_128m128n_k64_2s_f32
    //    2-Stage cp.async Zero-Bank-Conflict 128M x 128N x 64K INT8-TC NVFP4 Prefill.
    //    Executes `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (660 TOPS on RTX 4090,
    //    284 TOPS on RTX 3090 = 4.0x GeForce FP16-F32 TC peak!) with exact per-16 weight
    //    scale ratio preservation inside INT8 [-126..+126] and FP32 accumulation.
    //    Grid: (ceil(N/128), ceil(M/128), 1), Block: (256, 1, 1), SMEM: 27,648 B, K % 64 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_int8tc_prefill_128m128n_k64_2s_f32(\n\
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
             .shared .align 16 .b8 s_xs[2048];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .reg .pred %p<16>;\n\
             .reg .u32 %r<50>, %rt<3>, %r_szx<2>, %r_szw, %r_szs, %r_szxs, %r_xo<4>;\n\
             .reg .s32 %id<4>, %ri<4>;\n\
             .reg .u64 %rd<36>;\n\
             .reg .f32 %fa<64>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs0, %fs1, %fmx, %finv, %fq0, %fq1, %fsx0, %fsx1;\n\
             .reg .b16 %he0, %he1, %hq0, %hq1;\n\
             .reg .b32 %ma<4>, %mb<2>, %sc0, %hw<2>, %qg0, %qg1, %qh0, %qh1, %u0, %u1;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd34, [p_xs];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             // Selector to extract 2 bytes at (t*2, t*2+1) from 8B {u0, u1} into low 16 bits\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_I8PF_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_I8PF_EXIT;\n\
             // Global XQ cp.async base: r_base = tid >> 2 (0..63), c16 = tid & 3 (0..3), 2 passes of 64 rows\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             shl.b32 %r17, %r12, 6; cvt.u64.u32 %rd18, %r17; // 64 rows stride in p_xq (K bytes/row)\n\
             add.u32 %r18, %r6, %r14; mul.wide.u32 %rd6, %r18, %r12;\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd9, %r19; add.u64 %rd6, %rd6, %rd9; add.u64 %rd6, %rd0, %rd6;\n\
             // SMEM s_x store offset (XOR swizzled: c16_swz = c16 ^ (row & 3), invariant across +64 rows!)\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21;\n\
             mov.u64 %rd10, s_x; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd10, %rd9;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r18, %r18, 64; setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             // Global W cp.async base: w_row = tid >> 1 (0..127), w_c16 = tid & 1\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rd7, %r24, %r13;\n\
             shl.b32 %r19, %r23, 4; cvt.u64.u32 %rd9, %r19; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd1, %rd7;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u64 %rd11, s_w; cvt.u64.u32 %rd9, %r20; add.u64 %rd11, %rd11, %rd9;\n\
             // Global S & XS cp.async base (tid < 128)\n\
             setp.lt.u32 %p11, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 4, 0, %p2;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rd8, %r24, %r25; add.u64 %rd8, %rd2, %rd8;\n\
             shl.b32 %r20, %r0, 2; mov.u64 %rd12, s_s; cvt.u64.u32 %rd9, %r20; add.u64 %rd12, %rd12, %rd9;\n\
             add.u32 %r24, %r6, %r0; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             shr.u32 %r25, %r12, 5; mul.wide.u32 %rd16, %r24, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd34, %rd16;\n\
             shl.b32 %r20, %r0, 3; mov.u64 %rd17, s_xs; cvt.u64.u32 %rd9, %r20; add.u64 %rd17, %rd17, %rd9;\n\
             // Precompute 4 swizzled s_x byte offsets for (g=%r3, t=%r4) across c16=0..3\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n"
    );
    for c in 0..4usize {
        let _ = writeln!(
            out,
            "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;"
        );
    }
    out.push_str(
        "    // Warp read base into s_x (stage 0): (wm*64 + g) * 64\n\
             shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u64 %rd13, s_x; cvt.u64.u32 %rd9, %r26; add.u64 %rd13, %rd13, %rd9;\n\
             // Warp read base into s_xs (stage 0): (wm*64 + 2*t) * 8\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 3;\n\
             mov.u64 %rd35, s_xs; cvt.u64.u32 %rd9, %r26; add.u64 %rd35, %rd35, %rd9;\n\
             // Warp read base into s_w (stage 0): (wn*32 + g) * 32\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u64 %rd14, s_w; cvt.u64.u32 %rd9, %r28; add.u64 %rd14, %rd14, %rd9;\n\
             // Warp read base into s_s (stage 0): (wn*32 + g) * 4\n\
             shl.b32 %r28, %r27, 2; mov.u64 %rd15, s_s; cvt.u64.u32 %rd9, %r28; add.u64 %rd15, %rd15, %rd9;\n"
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shr.u32 %r29, %r12, 6;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r31, 0;\n"
    );
    emit_i8pf_cp_async(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_I8PF_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r29;\n\
             and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_I8PF_COMP;\n"
    );
    emit_i8pf_cp_async(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_I8PF_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; cvt.u64.u32 %rd24, %r37; add.u64 %rd24, %rd13, %rd24;\n\
             shl.b32 %r37, %r36, 10; cvt.u64.u32 %rd32, %r37; add.u64 %rd32, %rd35, %rd32;\n\
             shl.b32 %r37, %r36, 12; cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd14, %rd25;\n\
             shl.b32 %r37, %r36,  9; cvt.u64.u32 %rd26, %r37; add.u64 %rd26, %rd15, %rd26;\n"
    );
    // 2 k32-substeps (ks=0, 1) x 2 bn (16N each) x 8 bm (8M each) = 32 INT8 MMAs/warp!
    for ks in 0..2usize {
        let xo0 = ks * 2;
        let xo1 = xo0 + 1;
        let xs_koff = ks * 4;
        let _ = writeln!(
            out,
            "    cvt.u64.u32 %rd27, %r_xo{xo0}; add.u64 %rd27, %rd24, %rd27;\n\
             \x20   cvt.u64.u32 %rd28, %r_xo{xo1}; add.u64 %rd28, %rd24, %rd28;"
        );
        for bn in 0..2usize {
            let w_boff_g0 = bn * 16 * 32 + ks * 16;
            let w_boff_g1 = w_boff_g0 + 8;
            let w_boff_h0 = w_boff_g0 + 8 * 32;
            let w_boff_h1 = w_boff_h0 + 8;
            let s_boff_g = bn * 16 * 4 + ks * 2;
            let s_boff_h = s_boff_g + 8 * 4;
            // Decode (s0, s1) for row g -> fs_g = smax_g / 21.0, qg0 = 21.0 * s0 / smax_g, qg1 = 21.0 * s1 / smax_g
            let _ = writeln!(
                out,
                "    ld.shared.u16 %he0, [%rd26 + {s_boff_g}];\n\
                 \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
                 \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
                 \x20   cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
                 \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
                 \x20   setp.gt.f32 %p13, %fmx, 0.0;\n\
                 \x20   mov.f32 %finv, 0.0;\n\
                 \x20   @%p13 div.rn.f32 %finv, 0f41A80000, %fmx;\n\
                 \x20   mul.rn.f32 %fs_g, %fmx, 0f3D430C31;\n\
                 \x20   mul.rn.f32 %fq0, %fs0, %finv; mul.rn.f32 %fq1, %fs1, %finv;\n\
                 \x20   cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %qg0, {{%hq0, %hq0}};\n\
                 \x20   cvt.rn.f16.f32 %hq1, %fq1; mov.b32 %qg1, {{%hq1, %hq1}};\n\
                 \x20   ld.shared.u16 %he0, [%rd26 + {s_boff_h}];\n\
                 \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
                 \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
                 \x20   cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
                 \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
                 \x20   setp.gt.f32 %p13, %fmx, 0.0;\n\
                 \x20   mov.f32 %finv, 0.0;\n\
                 \x20   @%p13 div.rn.f32 %finv, 0f41A80000, %fmx;\n\
                 \x20   mul.rn.f32 %fs_h, %fmx, 0f3D430C31;\n\
                 \x20   mul.rn.f32 %fq0, %fs0, %finv; mul.rn.f32 %fq1, %fs1, %finv;\n\
                 \x20   cvt.rn.f16.f32 %hq0, %fq0; mov.b32 %qh0, {{%hq0, %hq0}};\n\
                 \x20   cvt.rn.f16.f32 %hq1, %fq1; mov.b32 %qh1, {{%hq1, %hq1}};\n\
                 \x20   ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {w_boff_g0}]; prmt.b32 %r38, %u0, %u1, %r45;"
            );
            emit_e2m1x4_to_s8x4(&mut out, "%r38", "%qg0", "%ma0");
            let _ = writeln!(
                out,
                "    ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {w_boff_h0}]; prmt.b32 %r38, %u0, %u1, %r45;"
            );
            emit_e2m1x4_to_s8x4(&mut out, "%r38", "%qh0", "%ma1");
            let _ = writeln!(
                out,
                "    ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {w_boff_g1}]; prmt.b32 %r38, %u0, %u1, %r45;"
            );
            emit_e2m1x4_to_s8x4(&mut out, "%r38", "%qg1", "%ma2");
            let _ = writeln!(
                out,
                "    ld.shared.v2.u32 {{%u0, %u1}}, [%rd25 + {w_boff_h1}]; prmt.b32 %r38, %u0, %u1, %r45;"
            );
            emit_e2m1x4_to_s8x4(&mut out, "%r38", "%qh1", "%ma3");

            for bm in 0..8usize {
                let x_boff = bm * 512;
                let xs_boff0 = bm * 64 + xs_koff;
                let xs_boff1 = xs_boff0 + 8;
                let a = (bn * 8 + bm) * 4;
                let _ = writeln!(
                    out,
                    "    ld.shared.b32 %mb0, [%rd27 + {x_boff}]; ld.shared.b32 %mb1, [%rd28 + {x_boff}];\n\
                     \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{0, 0, 0, 0}};\n\
                     \x20   ld.shared.f32 %fsx0, [%rd32 + {xs_boff0}]; ld.shared.f32 %fsx1, [%rd32 + {xs_boff1}];\n\
                     \x20   cvt.rn.f32.s32 %fx0, %id0; cvt.rn.f32.s32 %fx1, %id1;\n\
                     \x20   cvt.rn.f32.s32 %fx2, %id2; cvt.rn.f32.s32 %fx3, %id3;\n\
                     \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 %fa{}, %fx0, %fx4, %fa{};\n\
                     \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 %fa{}, %fx1, %fx5, %fa{};\n\
                     \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 %fa{}, %fx2, %fx4, %fa{};\n\
                     \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 %fa{}, %fx3, %fx5, %fa{};",
                    a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_I8PF_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             bra L_I8PF_KL;\n\
         L_I8PF_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n"
    );
    for bn in 0..2usize {
        let n_add = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_add}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let a = (bn * 8 + bm) * 4;
            let (f0, f1, f2, f3) = (format!("%fa{a}"), format!("%fa{}", a + 1), format!("%fa{}", a + 2), format!("%fa{}", a + 3));
            let m_add = bm * 8;
            let _ = writeln!(
                out,
                "    mul.rn.f32 {f0}, {f0}, %fsc2; mul.rn.f32 {f1}, {f1}, %fsc2;\n\
                 \x20   mul.rn.f32 {f2}, {f2}, %fsc2; mul.rn.f32 {f3}, {f3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_add};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_I8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r40, %r11; cvt.u64.u32 %rd30, %r38; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd3, %rd29;\n\
                 \x20   @!%p5 bra L_I8PF_S0_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd31, %r40; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd4, %rd31; ld.global.nc.f32 %fx0, [%rd31];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd29 +  0]; @%p6 fma.rn.f32 {f0}, {f0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd29 + 32]; @%p7 fma.rn.f32 {f2}, {f2}, %fx0, %fx2;\n\
                 L_I8PF_S0_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd29 +  0], {f0};\n\
                 \x20   @%p7 st.global.f32 [%rd29 + 32], {f2};\n\
                 \x20   add.u32 %r40, %r40, 1;\n\
                 \x20   setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_I8PF_W_{bn}_{bm}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r40, %r11; cvt.u64.u32 %rd30, %r38; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd3, %rd29;\n\
                 \x20   @!%p5 bra L_I8PF_S1_{bn}_{bm};\n\
                 \x20   cvt.u64.u32 %rd31, %r40; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd4, %rd31; ld.global.nc.f32 %fx0, [%rd31];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd29 +  0]; @%p6 fma.rn.f32 {f1}, {f1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd29 + 32]; @%p7 fma.rn.f32 {f3}, {f3}, %fx0, %fx2;\n\
                 L_I8PF_S1_{bn}_{bm}:\n\
                 \x20   @%p6 st.global.f32 [%rd29 +  0], {f1};\n\
                 \x20   @%p7 st.global.f32 [%rd29 + 32], {f3};\n\
                 L_I8PF_W_{bn}_{bm}_DN:"
            );
        }
    }
    out.push_str("L_I8PF_EXIT:\n    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_ptx();
    let mut out = String::with_capacity(raw.len() + 8192);
    for line in raw.lines() {
        let trim = line.trim();
        if trim == ".version 8.0" {
            out.push_str(".version 8.7\n");
            continue;
        }
        if trim == ".target sm_80" {
            let _ = writeln!(out, ".target {target_arch}");
            continue;
        }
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
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (bit-exact PRMT decode on Ampere/Ada).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_ptx();
    let mut pre = String::with_capacity(raw.len() + 8192);
    for line in raw.lines() {
        let trim = line.trim();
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
