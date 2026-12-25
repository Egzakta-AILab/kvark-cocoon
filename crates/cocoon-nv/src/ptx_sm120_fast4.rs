//! Blackwell V4 Zero-Spill Decode, Unified Pointer-Table Zero-Copy MoE, and 2-Stage Prefill (`ptx_sm120_fast4.rs`).
//!
//! Never loaded on Hopper (`use_hopper_wgmma`), leaving all frozen Hopper PTX module hashes
//! and H200 `Qwen4` numerics 0-ULP untouched.
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`) kernels:
//! 1. `sm120_nvfp4_decode_bn1_v2_sk4_bm8_f32`   - Zero-spill BN=1 v2.u32 SK=4 BM=8 NVFP4 dense decode (8 accs, K%512==0)
//! 2. `sm120_nvfp4_swiglu_gu_bn1_v2_sk4_bm8_f32` - Zero-spill BN=1 v2.u32 SK=4 BM=8 fused Gate+Up+SwiGLU (16 accs, K%512==0)
//! 3. `sm120_fp8_decode_bn2_v2_sk4_bm8_f32`     - Zero-spill BN=2 v2.u32 SK=4 BM=8 FP8-b128 dense decode (16 accs, K%256==0)
//! 4. `sm120_nvfp4_moe_ptrtbl_bn1_v2_gu`        - Dual-mode (VRAM slab OR DEVICEMAP ptr table) BN=1 v2.u32 MoE GU+SwiGLU
//! 5. `sm120_nvfp4_moe_ptrtbl_w1_v2_down`       - Dual-mode 1-warp-per-row v2.u32 MoE Down+Weight+Scatter (0 SMEM red, 8 accs)
//! 6. `sm120_nvfp4_moe_ptrtbl_build_tasks`      - 100% GPU Qwen4ExpertTask builder from ptrtbl for 0-ULP prefill tasks_tc
//!
//! Native Blackwell (`sm_120a`/`sm_121a`) ONLY 2-stage `cp.async` prefill kernels (PTX 8.7 `mxf4nvf4`):
//! 7. `sm120_mxf4_prefill_128x64_2s_f32`        - 128N x 64M x 64K 2-stage cp.async.cg mxf4nvf4 prefill (256 th, 13.5 KiB SMEM)
//! 8. `sm120_mxf4_swiglu_gu_64x64_2s_f32`       - 64I x 64M x 64K 2-stage cp.async.cg fused Gate+Up+SwiGLU (256 th, 13.5 KiB SMEM)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast4.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Unpack 16 FP4 E2M1 nibbles (`%rw0, %rw1`) into 8 `f16x2` (`%wf0..%wf7`) and 1 E4M3FN byte (`%rs`) into `%fws`.
fn emit_unpack_nvfp4x16(out: &mut String) {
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
}

/// Load 16 F32 activations from `[ptr + 0..64]`, convert to 8 `f16x2` (`%xh0..%xh7`),
/// compute deterministic 16-element dot product against `%wf0..%wf7`, and accumulate `* %fws` into `acc`.
fn emit_load_x16_to_xh(out: &mut String, ptr: &str) {
    let _ = writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  0];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 16];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
         \x20   cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 32];\n\
         \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 48];\n\
         \x20   cvt.rn.f16x2.f32 %xh4, %fx1, %fx0; cvt.rn.f16x2.f32 %xh5, %fx3, %fx2;\n\
         \x20   cvt.rn.f16x2.f32 %xh6, %fx5, %fx4; cvt.rn.f16x2.f32 %xh7, %fx7, %fx6;"
    );
}

/// Deterministic 16-element `f16x2` dot (`%wf0..%wf7` . `%xh0..%xh7`) scaled by `%fws` into FP32 `acc`.
fn emit_f16x2_dot16_accum(out: &mut String, acc: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f16x2 %hp0, %wf0, %xh0;\n\
         \x20   fma.rn.f16x2 %hp0, %wf1, %xh1, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %wf2, %xh2, %hp0;\n\
         \x20   fma.rn.f16x2 %hp0, %wf3, %xh3, %hp0;\n\
         \x20   mul.rn.f16x2 %hp1, %wf4, %xh4;\n\
         \x20   fma.rn.f16x2 %hp1, %wf5, %xh5, %hp1;\n\
         \x20   fma.rn.f16x2 %hp1, %wf6, %xh6, %hp1;\n\
         \x20   fma.rn.f16x2 %hp1, %wf7, %xh7, %hp1;\n\
         \x20   add.rn.f16x2 %hp0, %hp0, %hp1;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
         \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
         \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
    );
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
/// and 1 E4M3FN byte (`%rs`) into `%fws` (0-ULP identical to CPU `E2M1_X2_I8 * 0.5` & `build_e4m3_lut()`).
fn emit_unpack_nvfp4x16_f32_canon(out: &mut String) {
    emit_clear_neg0_nibs(out, "%rw0");
    emit_clear_neg0_nibs(out, "%rw1");
    emit_unpack_nvfp4x16(out);
    for k in 0..8 {
        let _ = writeln!(
            out,
            "    mov.b32 {{%hs0, %hs1}}, %wf{k}; cvt.f32.f16 %we{k}, %hs0; cvt.f32.f16 %wo{k}, %hs1;"
        );
    }
}

/// Canonical IEEE-754 `fma.rn.f32` 16-element NVFP4 group dot product (0-ULP bit-identical to CPU AVX2+FMA3):
///   `p[k] = fma.rn.f32(w_odd[k], x[2k+1], mul.rn.f32(w_even[k], x[2k]))` for `k = 0..7`
///   `gdot = ((p0+p4)+(p2+p6)) + ((p1+p5)+(p3+p7))`
///   `acc  = fma.rn.f32(gdot, fws, acc)`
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

/// Canonical IEEE-754 polynomial `silu(g) * u` (0-ULP bit-identical on GPU PTX & CPU x86/ARM64, max rel err 3.55e-7).
/// Clobbers `%ft0, %ft1, %fp0, %fp1, %r_ki`; writes result into `g_reg`.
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

/// Raw PTX containing the 6 portable/Blackwell decode & unified pointer-table MoE kernels.
fn build_raw_decode_moe_ptx() -> String {
    let mut out = String::with_capacity(48_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm120_nvfp4_decode_bn1_v2_sk4_bm8_f32
    //    Grid: (N, ceil(M/8), 1), Block: 128 (4 warps = SK=4), K % 512 == 0
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_decode_bn1_v2_sk4_bm8_f32(\n\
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
             .shared .align 16 .f32 s_red[32];\n\
             .reg .pred %p<8>, %p_m1, %p_acc;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<44>, %rw<2>, %rw_hi, %rs;\n\
             .reg .u64  %rd<28>, %rd_w, %rd_s, %rd_x0, %rd_xstep;\n\
             .reg .f32  %fa<8>, %fx<8>, %ft0, %ft1, %fws, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r5, %ctaid.x;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_D4_EXIT;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D4_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 9;\n\
             shr.u32 %r15, %r12, 1;\n\
             shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3;\n\
             shl.b32 %r19, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_D4_KB_GEN;\n\
         L_D4_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_D4_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n\
             add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_load_x16_to_xh(&mut out, "%rd20");
    emit_f16x2_dot16_accum(&mut out, "%fa0");
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_D4_KB_M1;\n\
         L_D4_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_D4_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    out.push_str("    add.u64 %rd20, %rd_x0, %rd17;\n");
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_D4_KB_NEXT;");
            out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
        }
        emit_load_x16_to_xh(&mut out, "%rd20");
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{r}"));
    }
    out.push_str(
        "L_D4_KB_NEXT:\n\
             add.u32 %r20, %r20, 4; bra L_D4_KB_GEN;\n\
         L_D4_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_D4_RED_SYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             \x20   @%p2 st.shared.f32 [%rd21], %fa{r};"
        );
    }
    out.push_str(
        "L_D4_RED_SYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_D4_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %fx0, %fx0, %fsc2;\n\
             add.u32 %r24, %r6, %r0;\n\
             mul.wide.u32 %rd23, %r24, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
             @!%p_acc bra L_D4_ST;\n\
             cvt.u64.u32 %rd25, %r24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             ld.global.nc.f32 %fa_sc, [%rd25];\n\
             ld.global.f32 %f_old, [%rd23];\n\
             fma.rn.f32 %fx0, %fx0, %fa_sc, %f_old;\n\
         L_D4_ST:\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_D4_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_swiglu_gu_bn1_v2_sk4_bm8_f32
    //    Grid: (I, ceil(M/8), 1), Block: 128 (4 warps = SK=4), K % 512 == 0
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_swiglu_gu_bn1_v2_sk4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_wgs,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_wus,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[64];\n\
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<44>, %rw<2>, %rw_hi, %rs;\n\
             .reg .u64  %rd<28>, %rd_wg, %rd_sg, %rd_wu, %rd_su, %rd_x0, %rd_xstep;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg];\n\
             ld.param.u64 %rd2, [p_wgs];\n\
             ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu];\n\
             ld.param.u64 %rd4, [p_wus];\n\
             ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r5, %ctaid.x;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_SW4_EXIT;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SW4_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 9;\n\
             shr.u32 %r15, %r12, 1;\n\
             shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3;\n\
             shl.b32 %r19, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_wg, %rd1, %rd10; add.u64 %rd_wu, %rd3, %rd10;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_sg, %rd2, %rd10; add.u64 %rd_su, %rd4, %rd10;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fg{r}, 0.0; mov.f32 %fu{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_SW4_KB_GEN;\n\
         L_SW4_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_SW4_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    emit_load_x16_to_xh(&mut out, "%rd20");
    out.push_str(
        "    add.u64 %rd18, %rd_wg, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_sg, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_f16x2_dot16_accum(&mut out, "%fg0");
    out.push_str(
        "    add.u64 %rd18, %rd_wu, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_su, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_f16x2_dot16_accum(&mut out, "%fu0");
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_SW4_KB_M1;\n\
         L_SW4_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_SW4_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n",
    );
    for (tag, wp, sp, ap) in [("G", "%rd_wg", "%rd_sg", "%fg"), ("U", "%rd_wu", "%rd_su", "%fu")] {
        let _ = writeln!(
            out,
            "    add.u64 %rd18, {wp}, %rd15; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd18];\n\
             \x20   add.u64 %rd19, {sp}, %rd16; ld.global.nc.u8 %rs, [%rd19];"
        );
        emit_unpack_nvfp4x16(&mut out);
        out.push_str("    add.u64 %rd20, %rd_x0, %rd17;\n");
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_SW4_{tag}_DONE;");
                out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
            }
            emit_load_x16_to_xh(&mut out, "%rd20");
            emit_f16x2_dot16_accum(&mut out, &format!("{ap}{r}"));
        }
        let _ = writeln!(out, "L_SW4_{tag}_DONE:");
    }
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_SW4_KB_GEN;\n\
         L_SW4_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_SW4_RED_SYNC;");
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
        "L_SW4_RED_SYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_SW4_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 +   0];\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd22 + 128];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.rn.f32 %fx4, %fx4, %fx5; add.rn.f32 %fx6, %fx6, %fx7; add.rn.f32 %fx4, %fx4, %fx6;\n\
             mul.rn.f32 %fx0, %fx0, %fs2g;\n\
             mul.rn.f32 %fx4, %fx4, %fs2u;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft0; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fx0, %fx0, %ft1; mul.rn.f32 %fx0, %fx0, %fx4;\n\
             add.u32 %r24, %r6, %r0;\n\
             mul.wide.u32 %rd23, %r24, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_SW4_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 3. sm120_fp8_decode_bn2_v2_sk4_bm8_f32
    //    Grid: (ceil(N/2), ceil(M/8), 1), Block: 128 (SK=4), K % 256 == 0
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_fp8_decode_bn2_v2_sk4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[64];\n\
             .reg .pred %p<8>, %p_m1, %p_n1, %p_acc;\n\
             .reg .b16  %he<2>, %hs<2>;\n\
             .reg .b32  %wf<4>, %xh<4>, %hp0;\n\
             .reg .u32  %r<44>, %rw<2>;\n\
             .reg .u64  %rd<28>, %rd_w0, %rd_w1, %rd_s, %rd_x0, %rd_xstep;\n\
             .reg .f32  %fa<16>, %fx<8>, %ft0, %ft1, %fws, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 1;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_F8D_EXIT;\n\
             add.u32 %r7, %r5, 1; setp.lt.u32 %p_n1, %r7, %r11;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_F8D_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 8;\n\
             shr.u32 %r16, %r12, 7;\n\
             shl.b32 %r17, %r2, 3;\n\
             shr.u32 %r18, %r2, 4;\n\
             shl.b32 %r19, %r2, 5;\n\
             mul.wide.u32 %rd10, %r5, %r12; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w0, %rd1, %rd10; add.u64 %rd_w0, %rd_w0, %rd11;\n\
             cvt.u64.u32 %rd10, %r12; add.u64 %rd_w1, %rd_w0, %rd10;\n\
             shr.u32 %r8, %r5, 7;\n\
             mul.lo.u32 %r9, %r8, %r16; add.u32 %r9, %r9, %r18;\n\
             cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd_s, %rd2, %rd10;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let emit_fp8_unpack8 = |o: &mut String| {
        o.push_str(
            "    mov.b32 {%he0, %he1}, %rw0;\n\
                 // @E4M3X2_F16X2 %he0 %wf0\n\
                 // @E4M3X2_F16X2 %he1 %wf1\n\
                 mov.b32 {%he0, %he1}, %rw1;\n\
                 // @E4M3X2_F16X2 %he0 %wf2\n\
                 // @E4M3X2_F16X2 %he1 %wf3\n",
        );
    };
    let emit_fp8_dot8 = |o: &mut String, acc: &str| {
        let _ = writeln!(
            o,
            "    mul.rn.f16x2 %hp0, %wf0, %xh0;\n\
             \x20   fma.rn.f16x2 %hp0, %wf1, %xh1, %hp0;\n\
             \x20   fma.rn.f16x2 %hp0, %wf2, %xh2, %hp0;\n\
             \x20   fma.rn.f16x2 %hp0, %wf3, %xh3, %hp0;\n\
             \x20   mov.b32 {{%hs0, %hs1}}, %hp0;\n\
             \x20   cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1;\n\
             \x20   add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   fma.rn.f32 {acc}, %ft0, %fws, {acc};"
        );
    };
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_F8D_KB_GEN;\n\
         L_F8D_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_F8D_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 3;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.f32 %fws, [%rd19];\n\
             add.u64 %rd20, %rd_x0, %rd17;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 16];\n\
             cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
             cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n\
             add.u64 %rd18, %rd_w0, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n",
    );
    emit_fp8_unpack8(&mut out);
    emit_fp8_dot8(&mut out, "%fa0");
    out.push_str(
        "    @!%p_n1 bra L_F8D_M1_NEXT;\n\
             add.u64 %rd18, %rd_w1, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n",
    );
    emit_fp8_unpack8(&mut out);
    emit_fp8_dot8(&mut out, "%fa1");
    out.push_str(
        "L_F8D_M1_NEXT:\n\
             add.u32 %r20, %r20, 4; bra L_F8D_KB_M1;\n\
         L_F8D_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_F8D_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 3;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23;\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.f32 %fws, [%rd19];\n",
    );
    for j in 0..2 {
        if j == 1 {
            out.push_str("    @!%p_n1 bra L_F8D_GEN_NEXT;\n");
        }
        let _ = writeln!(out, "    add.u64 %rd18, %rd_w{j}, %rd15; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd18];");
        emit_fp8_unpack8(&mut out);
        out.push_str("    add.u64 %rd20, %rd_x0, %rd17;\n");
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_F8D_J{j}_DONE;");
                out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
            }
            out.push_str(
                "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 +  0];\n\
                     ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 16];\n\
                     cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
                     cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n",
            );
            emit_fp8_dot8(&mut out, &format!("%fa{}", r * 2 + j));
        }
        let _ = writeln!(out, "L_F8D_J{j}_DONE:");
    }
    out.push_str(
        "L_F8D_GEN_NEXT:\n\
             add.u32 %r20, %r20, 4; bra L_F8D_KB_GEN;\n\
         L_F8D_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_F8D_RED_SYNC;");
        }
        for j in 0..2 {
            let fa = r * 2 + j;
            let base = fa * 4;
            emit_warp_reduce_f32(&mut out, &format!("%fa{fa}"));
            let _ = writeln!(
                out,
                "    add.u32 %r22, %r1, {base}; cvt.u64.u32 %rd21, %r22; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
                 \x20   @%p2 st.shared.f32 [%rd21], %fa{fa};"
            );
        }
    }
    out.push_str(
        "L_F8D_RED_SYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, 16; @%p3 bra L_F8D_EXIT;\n\
             shr.u32 %r23, %r0, 1; and.b32 %r24, %r0, 1;\n\
             setp.ge.u32 %p4, %r23, %r13; @%p4 bra L_F8D_EXIT;\n\
             add.u32 %r25, %r5, %r24; setp.ge.u32 %p5, %r25, %r11; @%p5 bra L_F8D_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r27, %r6, %r23;\n\
             mul.wide.u32 %rd23, %r27, %r11; cvt.u64.u32 %rd24, %r25; add.u64 %rd23, %rd23, %rd24;\n\
             shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
             @!%p_acc bra L_F8D_ST;\n\
             cvt.u64.u32 %rd25, %r27; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             ld.global.nc.f32 %fa_sc, [%rd25];\n\
             ld.global.f32 %f_old, [%rd23];\n\
             fma.rn.f32 %fx0, %fx0, %fa_sc, %f_old;\n\
         L_F8D_ST:\n\
             st.global.f32 [%rd23], %fx0;\n\
         L_F8D_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_moe_ptrtbl_bn1_v2_gu
    //    Dual-mode (p_exp_ptrs != 0 OR p_slab + eid*stride): 0-ULP placement invariant!
    //    Grid: (I, grid_y, 1), Block: 128 (SK=4), H % 512 == 0
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_bn1_v2_gu(\n\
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
             .reg .pred %p<8>, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %rm<2>;\n\
             .reg .s32  %r_ki;\n\
             .reg .u32  %r<44>, %rw<2>, %rw_hi, %rs;\n\
             .reg .u64  %rd<30>, %rd_ptrs, %rd_wg, %rd_sg, %rd_wu, %rd_su, %rd_lx, %rd_x0;\n\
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
             mov.u32 %r5, %ctaid.x;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_PTGU_EXIT;\n\
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r32, [%rd8];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_PTGU_EXIT;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_PTGU_EXIT;\n\
             mul.lo.u32 %r33, %r32, 3;\n\
             cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fs2g, [%rd8 + 0];\n\
             ld.global.nc.f32 %fs2u, [%rd8 + 4];\n\
             setp.ne.u64 %p0, %rd_ptrs, 0;\n\
             @%p0 bra L_PTGU_USE_TBL;\n\
             cvt.u64.u32 %rd8, %r32; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_PTGU_GOT_BASE;\n\
         L_PTGU_USE_TBL:\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd_ptrs, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_PTGU_EXIT;\n\
         L_PTGU_GOT_BASE:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6; cvt.u64.u32 %rd_lx, %r19;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_wg, %rd8, %rd13; add.u64 %rd_wg, %rd_wg, %rd11;\n\
             cvt.u64.u32 %rd13, %r29; add.u64 %rd_wu, %rd8, %rd13; add.u64 %rd_wu, %rd_wu, %rd11;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r2;  add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_sg, %rd8, %rd13; add.u64 %rd_sg, %rd_sg, %rd11;\n\
             cvt.u64.u32 %rd13, %r30; add.u64 %rd_su, %rd8, %rd13; add.u64 %rd_su, %rd_su, %rd11;\n\
             mul.wide.u32 %rd14, %r32, %r31; shl.b64 %rd14, %rd14, 2; add.u64 %rd26, %rd3, %rd14;\n\
             mov.u32 %r6, 0;\n\
         L_PTGU_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_PTGU_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_PTGU_XP_SYNC;\n\
             add.u32 %r34, %r6, %r0;\n\
             cvt.u64.u32 %rd9, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd26, %rd9;\n\
             ld.global.nc.u32 %r34, [%rd9]; shr.u32 %r34, %r34, 3;\n\
             mul.wide.u32 %rd9, %r34, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u64 %rd10, s_xptr; cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 3; add.u64 %rd10, %rd10, %rd11;\n\
             st.shared.u64 [%rd10], %rd9;\n\
         L_PTGU_XP_SYNC:\n\
             bar.sync 0;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fg{r}, 0.0; mov.f32 %fu{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u32 %r20, %r1;\n\
             @!%p_m1 bra L_PTGU_KB_GEN;\n\
             mov.u64 %rd20, s_xptr; ld.shared.u64 %rd_x0, [%rd20]; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
         L_PTGU_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_PTGU_RED;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n",
    );
    out.push_str(
        "    add.u64 %rd18, %rd_wg, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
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
        "    add.u32 %r20, %r20, 4; bra L_PTGU_KB_M1;\n\
         L_PTGU_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_PTGU_RED;\n\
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
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_PTGU_{tag}_DONE;");
            }
            let off_xp = r * 8;
            let _ = writeln!(out, "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;");
            emit_f32_dot16_canon_accum(&mut out, "%rd19", &format!("{ap}{r}"));
        }
        let _ = writeln!(out, "L_PTGU_{tag}_DONE:");
    }
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_PTGU_KB_GEN;\n\
         L_PTGU_RED:\n\
             mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_PTGU_RED_SYNC;");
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
        "L_PTGU_RED_SYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_PTGU_NEXT_T0;\n\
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
         L_PTGU_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_PTGU_EXIT;\n\
             bar.sync 0;\n\
             bra L_PTGU_T0;\n\
         L_PTGU_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 5. sm120_nvfp4_moe_ptrtbl_w1_v2_down
    //    1-warp-per-row v2.u32 (4 output rows/CTA, 512 K-elems/iter, 0 SMEM red!)
    //    Grid: (ceil(H/4), grid_y, 1), Block: 128, I % 512 == 0
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_w1_v2_down(\n\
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
             .reg .pred %p<8>, %p_m1, %p_inb;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %rm<2>;\n\
             .reg .u32  %r<44>, %rw<2>, %rw_hi, %rs;\n\
             .reg .u64  %rd<30>, %rd_ptrs, %rd_w, %rd_s, %rd_lx, %rd_x0;\n\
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
             mov.u32 %r32, %ctaid.y; add.u32 %r32, %r32, 256;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r32, [%rd8];\n\
             setp.eq.u32 %p0, %r32, 0xffffffff; @%p0 bra L_PTDN_EXIT;\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_PTDN_EXIT;\n\
             mul.lo.u32 %r33, %r32, 3; add.u32 %r33, %r33, 2;\n\
             cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             ld.global.nc.f32 %fsc2, [%rd8];\n\
             setp.ne.u64 %p0, %rd_ptrs, 0;\n\
             @%p0 bra L_PTDN_USE_TBL;\n\
             cvt.u64.u32 %rd8, %r32; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_PTDN_GOT_BASE;\n\
         L_PTDN_USE_TBL:\n\
             cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd_ptrs, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_PTDN_EXIT;\n\
         L_PTDN_GOT_BASE:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r1;\n\
             setp.lt.u32 %p_inb, %r5, %r11;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6; cvt.u64.u32 %rd_lx, %r19;\n\
             mul.wide.u32 %rd11, %r5, %r15; cvt.u64.u32 %rd12, %r17; add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r27; add.u64 %rd_w, %rd8, %rd13; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd11, %r5, %r16; cvt.u64.u32 %rd12, %r2;  add.u64 %rd11, %rd11, %rd12;\n\
             cvt.u64.u32 %rd13, %r28; add.u64 %rd_s, %rd8, %rd13; add.u64 %rd_s, %rd_s, %rd11;\n\
             mul.wide.u32 %rd14, %r32, %r31; shl.b64 %rd14, %rd14, 2;\n\
             add.u64 %rd26, %rd3, %rd14;\n\
             add.u64 %rd27, %rd4, %rd14;\n\
             mov.u32 %r6, 0;\n\
         L_PTDN_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_PTDN_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_PTDN_XP_SYNC;\n\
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
         L_PTDN_XP_SYNC:\n\
             bar.sync 0;\n\
             @!%p_inb bra L_PTDN_NEXT_T0;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
             mov.u32 %r20, 0;\n\
             @!%p_m1 bra L_PTDN_KB_GEN;\n\
             mov.u64 %rd20, s_xptr; ld.shared.u64 %rd_x0, [%rd20]; add.u64 %rd_x0, %rd_x0, %rd_lx;\n\
         L_PTDN_KB_M1:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_PTDN_ST;\n\
             shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
             shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
             shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23; add.u64 %rd17, %rd_x0, %rd17;\n\
             add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
             add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16_f32_canon(&mut out);
    emit_f32_dot16_canon_accum(&mut out, "%rd17", "%fa0");
    out.push_str(
        "    add.u32 %r20, %r20, 1; bra L_PTDN_KB_M1;\n\
         L_PTDN_KB_GEN:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_PTDN_ST;\n\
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
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_PTDN_KB_NEXT;");
        }
        let off_xp = r * 8;
        let _ = writeln!(out, "    ld.shared.u64 %rd19, [%rd20 + {off_xp}]; add.u64 %rd19, %rd19, %rd17;");
        emit_f32_dot16_canon_accum(&mut out, "%rd19", &format!("%fa{r}"));
    }
    out.push_str(
        "L_PTDN_KB_NEXT:\n\
             add.u32 %r20, %r20, 1; bra L_PTDN_KB_GEN;\n\
         L_PTDN_ST:\n\
             setp.eq.u32 %p2, %r2, 0;\n\
             mov.u64 %rd20, s_pair; mov.u64 %rd21, s_wt;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_PTDN_NEXT_T0;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let off4 = r * 4;
        let _ = writeln!(
            out,
            "    @!%p2 bra L_PTDN_ST_N{r};\n\
             \x20   ld.shared.u32 %r35, [%rd20 + {off4}];\n\
             \x20   ld.shared.f32 %fw,  [%rd21 + {off4}];\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fsc2;\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fw;\n\
             \x20   mul.wide.u32 %rd23, %r35, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
             \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
             \x20   st.global.f32 [%rd23], %fa{r};\n\
             L_PTDN_ST_N{r}:"
        );
    }
    out.push_str(
        "L_PTDN_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p5, %r6, %r10; @%p5 bra L_PTDN_EXIT;\n\
             bar.sync 0;\n\
             bra L_PTDN_T0;\n\
         L_PTDN_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 6. sm120_nvfp4_moe_ptrtbl_build_tasks
    //    Grid: (1, 1, 1), Block: 256. Builds Qwen4ExpertTask[0..max_tasks] on GPU
    //    from (d_exp_ptrs, d_scale2, d_bucket_pairs, d_bucket_wts, d_bucket_cnt)
    //    so mapped-tiered prefill calls tasks_tc with 0 CPU sync & 0-ULP == compact_tc!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_build_tasks(\n\
             .param .u64 p_exp_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_tasks,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_max_m,\n\
             .param .u32 p_max_tasks\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_cnt[256];\n\
             .shared .align 16 .u32 s_ch[256];\n\
             .shared .align 16 .u32 s_off[256];\n\
             .shared .align 16 .u32 s_row[256];\n\
             .shared .align 4  .u32 s_tot;\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<36>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %f<4>;\n\
             ld.param.u64 %rd0, [p_exp_ptrs];\n\
             ld.param.u64 %rd1, [p_scale2];\n\
             ld.param.u64 %rd2, [p_bucket_pairs];\n\
             ld.param.u64 %rd3, [p_bucket_wts];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_tasks];\n\
             ld.param.u32 %r10, [p_off_gw];\n\
             ld.param.u32 %r11, [p_off_gs];\n\
             ld.param.u32 %r12, [p_off_uw];\n\
             ld.param.u32 %r13, [p_off_us];\n\
             ld.param.u32 %r14, [p_off_dw];\n\
             ld.param.u32 %r15, [p_off_ds];\n\
             ld.param.u32 %r16, [p_max_m];\n\
             ld.param.u32 %r17, [p_max_tasks];\n\
             mov.u32 %r0, %tid.x;\n\
             cvt.u64.u32 %rd6, %r0; shl.b64 %rd6, %rd6, 2;\n\
             add.u64 %rd7, %rd4, %rd6; ld.global.nc.u32 %r1, [%rd7];\n\
             add.u32 %r2, %r1, 7; shr.u32 %r2, %r2, 3;\n\
             mov.u64 %rd8, s_cnt; add.u64 %rd8, %rd8, %rd6; st.shared.u32 [%rd8], %r1;\n\
             mov.u64 %rd8, s_ch;  add.u64 %rd8, %rd8, %rd6; st.shared.u32 [%rd8], %r2;\n\
             bar.sync 0;\n\
             setp.ne.u32 %p0, %r0, 0; @%p0 bra L_BT_SCAN_DONE;\n\
             mov.u32 %r3, 0; mov.u32 %r4, 0; mov.u32 %r5, 0;\n\
             mov.u64 %rd8, s_cnt; mov.u64 %rd9, s_ch; mov.u64 %rd10, s_off; mov.u64 %rd11, s_row;\n\
         L_BT_SCAN:\n\
             setp.ge.u32 %p1, %r5, 256; @%p1 bra L_BT_SCAN_END;\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2;\n\
             add.u64 %rd13, %rd10, %rd12; st.shared.u32 [%rd13], %r3;\n\
             add.u64 %rd13, %rd11, %rd12; st.shared.u32 [%rd13], %r4;\n\
             add.u64 %rd13, %rd9,  %rd12; ld.shared.u32 %r6, [%rd13]; add.u32 %r3, %r3, %r6;\n\
             add.u64 %rd13, %rd8,  %rd12; ld.shared.u32 %r7, [%rd13]; add.u32 %r4, %r4, %r7;\n\
             add.u32 %r5, %r5, 1; bra L_BT_SCAN;\n\
         L_BT_SCAN_END:\n\
             mov.u64 %rd12, s_tot; st.shared.u32 [%rd12], %r3;\n\
         L_BT_SCAN_DONE:\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %r1, 0; @%p0 bra L_BT_ZERO;\n\
             mov.u64 %rd10, s_off; add.u64 %rd10, %rd10, %rd6; ld.shared.u32 %r20, [%rd10];\n\
             mov.u64 %rd11, s_row; add.u64 %rd11, %rd11, %rd6; ld.shared.u32 %r21, [%rd11];\n\
             cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 3; add.u64 %rd7, %rd0, %rd7; ld.global.nc.u64 %rd14, [%rd7];\n\
             mul.lo.u32 %r22, %r0, 3; cvt.u64.u32 %rd7, %r22; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;\n\
             ld.global.nc.f32 %f0, [%rd7 + 0]; ld.global.nc.f32 %f1, [%rd7 + 4]; ld.global.nc.f32 %f2, [%rd7 + 8];\n\
             cvt.u64.u32 %rd15, %r10; add.u64 %rd15, %rd14, %rd15;\n\
             cvt.u64.u32 %rd16, %r11; add.u64 %rd16, %rd14, %rd16;\n\
             cvt.u64.u32 %rd17, %r12; add.u64 %rd17, %rd14, %rd17;\n\
             cvt.u64.u32 %rd18, %r13; add.u64 %rd18, %rd14, %rd18;\n\
             cvt.u64.u32 %rd19, %r14; add.u64 %rd19, %rd14, %rd19;\n\
             cvt.u64.u32 %rd20, %r15; add.u64 %rd20, %rd14, %rd20;\n\
             mul.wide.u32 %rd21, %r0, %r16; shl.b64 %rd21, %rd21, 2;\n\
             add.u64 %rd22, %rd2, %rd21; add.u64 %rd23, %rd3, %rd21;\n\
             mov.u32 %r23, 0;\n\
         L_BT_CH:\n\
             setp.ge.u32 %p1, %r23, %r2; @%p1 bra L_BT_ZERO;\n\
             add.u32 %r24, %r20, %r23;\n\
             setp.ge.u32 %p2, %r24, %r17; @%p2 bra L_BT_ZERO;\n\
             mul.wide.u32 %rd24, %r24, 144; add.u64 %rd24, %rd5, %rd24;\n\
             shl.b32 %r25, %r23, 3;\n\
             sub.u32 %r26, %r1, %r25; min.u32 %r26, %r26, 8;\n\
             add.u32 %r27, %r21, %r25;\n\
             st.global.u64 [%rd24 +  0], %rd15; st.global.u64 [%rd24 +  8], %rd16;\n\
             st.global.u64 [%rd24 + 16], %rd17; st.global.u64 [%rd24 + 24], %rd18;\n\
             st.global.u64 [%rd24 + 32], %rd19; st.global.u64 [%rd24 + 40], %rd20;\n\
             st.global.f32 [%rd24 + 48], %f0;   st.global.f32 [%rd24 + 52], %f1; st.global.f32 [%rd24 + 56], %f2;\n\
             st.global.u32 [%rd24 + 60], %r26;  st.global.u32 [%rd24 + 64], %r27; st.global.u32 [%rd24 + 68], 8;\n\
             mov.u32 %r28, 0;\n\
         L_BT_ITEM:\n\
             setp.ge.u32 %p3, %r28, %r26; @%p3 bra L_BT_CH_NEXT;\n\
             add.u32 %r29, %r25, %r28; cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2;\n\
             add.u64 %rd26, %rd22, %rd25; ld.global.nc.u32 %r30, [%rd26];\n\
             add.u64 %rd26, %rd23, %rd25; ld.global.nc.f32 %f3,  [%rd26];\n\
             shr.u32 %r31, %r30, 3; and.b32 %r32, %r30, 7;\n\
             cvt.u64.u32 %rd25, %r28; shl.b64 %rd26, %rd25, 2;\n\
             add.u64 %rd27, %rd24, %rd26; st.global.u32 [%rd27 +  72], %r31; st.global.f32 [%rd27 + 104], %f3;\n\
             add.u64 %rd27, %rd24, %rd25; st.global.u8  [%rd27 + 136], %r32;\n\
             add.u32 %r28, %r28, 1; bra L_BT_ITEM;\n\
         L_BT_CH_NEXT:\n\
             add.u32 %r23, %r23, 1; bra L_BT_CH;\n\
         L_BT_ZERO:\n\
             mov.u64 %rd12, s_tot; ld.shared.u32 %r33, [%rd12];\n\
             add.u32 %r34, %r33, %r0;\n\
         L_BT_ZL:\n\
             setp.ge.u32 %p4, %r34, %r17; @%p4 bra L_BT_EXIT;\n\
             mul.wide.u32 %rd24, %r34, 144; add.u64 %rd24, %rd5, %rd24;\n\
             st.global.u32 [%rd24 + 60], 0;\n\
             add.u32 %r34, %r34, 256; bra L_BT_ZL;\n\
         L_BT_EXIT:\n\
             ret;\n\
         }\n\n\
         .visible .entry sm120_acc_u32_256(\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_acc\n\
         )\n\
         {\n\
             .reg .u32 %r<4>;\n\
             .reg .u64 %rd<4>;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             ld.param.u64 %rd1, [p_acc];\n\
             mov.u32 %r0, %tid.x;\n\
             cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.nc.u32 %r1, [%rd3];\n\
             add.u64 %rd3, %rd1, %rd2; ld.global.u32 %r2, [%rd3];\n\
             add.u32 %r2, %r2, %r1;\n\
             st.global.u32 [%rd3], %r2;\n\
             ret;\n\
         }\n\n\
         .visible .entry sm120_scatter_cold_moe_rows(\n\
             .param .u64 p_src,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_tmp_out,\n\
             .param .u32 p_H,\n\
             .param .u32 p_n_cold\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32 %r<8>;\n\
             .reg .u64 %rd<8>;\n\
             .reg .f32 %f0;\n\
             ld.param.u64 %rd0, [p_src];\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd2, [p_tmp_out];\n\
             ld.param.u32 %r0, [p_H];\n\
             ld.param.u32 %r1, [p_n_cold];\n\
             mov.u32 %r2, %ctaid.y;\n\
             setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_SCAT_EXIT;\n\
             mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 7; mov.u32 %r5, %tid.x; add.u32 %r3, %r3, %r5;\n\
             setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_SCAT_EXIT;\n\
             cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;\n\
             ld.global.nc.u32 %r4, [%rd3];\n\
             mul.wide.u32 %rd4, %r2, %r0; cvt.u64.u32 %rd5, %r3; add.u64 %rd4, %rd4, %rd5;\n\
             shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.nc.f32 %f0, [%rd4];\n\
             mul.wide.u32 %rd6, %r4, %r0; add.u64 %rd6, %rd6, %rd5;\n\
             shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             st.global.f32 [%rd6], %f0;\n\
         L_SCAT_EXIT:\n\
             ret;\n\
         }\n\n\
         .visible .entry sm120_hybrid_signal_cpu(\n\
             .param .u64 p_x_src,\n\
             .param .u64 p_eids_src,\n\
             .param .u64 p_wts_src,\n\
             .param .u64 p_mb_x,\n\
             .param .u64 p_mb_eids,\n\
             .param .u64 p_mb_wts,\n\
             .param .u64 p_mb_ready_elem,\n\
             .param .u32 p_n_vec4_x,\n\
             .param .u32 p_n_pairs\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32 %r<10>;\n\
             .reg .u64 %rd<10>;\n\
             ld.param.u64 %rd0, [p_x_src];\n\
             ld.param.u64 %rd1, [p_eids_src];\n\
             ld.param.u64 %rd2, [p_wts_src];\n\
             ld.param.u64 %rd3, [p_mb_x];\n\
             ld.param.u64 %rd4, [p_mb_eids];\n\
             ld.param.u64 %rd5, [p_mb_wts];\n\
             ld.param.u64 %rd6, [p_mb_ready_elem];\n\
             ld.param.u32 %r0, [p_n_vec4_x];\n\
             ld.param.u32 %r1, [p_n_pairs];\n\
             mov.u32 %r2, %tid.x;\n\
             mov.u32 %r3, %r2;\n\
         L_HSIG_X:\n\
             setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_HSIG_PAIR;\n\
             cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 4;\n\
             add.u64 %rd8, %rd0, %rd7;\n\
             ld.global.v4.u32 {%r4, %r5, %r6, %r7}, [%rd8];\n\
             add.u64 %rd9, %rd3, %rd7;\n\
             st.global.wt.v4.u32 [%rd9], {%r4, %r5, %r6, %r7};\n\
             add.u32 %r3, %r3, 256;\n\
             bra L_HSIG_X;\n\
         L_HSIG_PAIR:\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_HSIG_BAR;\n\
             cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2;\n\
             add.u64 %rd8, %rd1, %rd7; ld.global.u32 %r4, [%rd8];\n\
             add.u64 %rd9, %rd4, %rd7; st.global.wt.u32 [%rd9], %r4;\n\
             add.u64 %rd8, %rd2, %rd7; ld.global.u32 %r5, [%rd8];\n\
             add.u64 %rd9, %rd5, %rd7; st.global.wt.u32 [%rd9], %r5;\n\
         L_HSIG_BAR:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p0, %r2, 0; @%p0 bra L_HSIG_DONE;\n\
             membar.sys;\n\
             mov.u32 %r8, 1;\n\
             st.release.sys.global.u32 [%rd6], %r8;\n\
         L_HSIG_DONE:\n\
             ret;\n\
         }\n\n\
         .visible .entry sm120_hybrid_wait_scatter_cold(\n\
             .param .u64 p_mb_cpu_done_elem,\n\
             .param .u64 p_mb_cold_cnt_elem,\n\
             .param .u64 p_mb_cold_pairs,\n\
             .param .u64 p_mb_cold_out,\n\
             .param .u64 p_tmp_out,\n\
             .param .u32 p_H_vec4\n\
         )\n\
         {\n\
             .shared .u32 s_ncold;\n\
             .reg .pred %p<2>;\n\
             .reg .u32 %r<16>;\n\
             .reg .u64 %rd<12>;\n\
             ld.param.u64 %rd0, [p_mb_cpu_done_elem];\n\
             ld.param.u64 %rd1, [p_mb_cold_cnt_elem];\n\
             ld.param.u64 %rd2, [p_mb_cold_pairs];\n\
             ld.param.u64 %rd3, [p_mb_cold_out];\n\
             ld.param.u64 %rd4, [p_tmp_out];\n\
             ld.param.u32 %r0, [p_H_vec4];\n\
             mov.u32 %r1, %tid.x;\n\
             setp.ne.u32 %p0, %r1, 0; @%p0 bra L_HWAIT_SYNC;\n\
             mov.u32 %r2, 0;\n\
         L_HWAIT_POLL:\n\
             ld.acquire.sys.global.u32 %r3, [%rd0];\n\
             setp.ne.u32 %p0, %r3, 0; @%p0 bra L_HWAIT_GOT;\n\
             add.u32 %r2, %r2, 1;\n\
             setp.ge.u32 %p0, %r2, 2500000; @%p0 bra L_HWAIT_TIMEOUT;\n\
             nanosleep.u32 500;\n\
             bra L_HWAIT_POLL;\n\
         L_HWAIT_TIMEOUT:\n\
             mov.u32 %r4, 0;\n\
             st.shared.u32 [s_ncold], %r4;\n\
             bra L_HWAIT_SYNC;\n\
         L_HWAIT_GOT:\n\
             ld.global.cv.u32 %r4, [%rd1];\n\
             st.shared.u32 [s_ncold], %r4;\n\
         L_HWAIT_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r5, [s_ncold];\n\
             mov.u32 %r6, %ctaid.x;\n\
             mov.u32 %r7, %nctaid.x;\n\
         L_HSCAT_ROW:\n\
             setp.ge.u32 %p0, %r6, %r5; @%p0 bra L_HWAIT_EXIT;\n\
             cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;\n\
             ld.global.cv.u32 %r8, [%rd5];\n\
             mul.wide.u32 %rd6, %r6, %r0; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd3, %rd6;\n\
             mul.wide.u32 %rd7, %r8, %r0; shl.b64 %rd7, %rd7, 4; add.u64 %rd7, %rd4, %rd7;\n\
             mov.u32 %r9, %r1;\n\
         L_HSCAT_COL:\n\
             setp.ge.u32 %p0, %r9, %r0; @%p0 bra L_HSCAT_NEXT;\n\
             cvt.u64.u32 %rd8, %r9; shl.b64 %rd8, %rd8, 4;\n\
             add.u64 %rd9, %rd6, %rd8;\n\
             ld.global.cv.v4.u32 {%r10, %r11, %r12, %r13}, [%rd9];\n\
             add.u64 %rd10, %rd7, %rd8;\n\
             st.global.v4.u32 [%rd10], {%r10, %r11, %r12, %r13};\n\
             add.u32 %r9, %r9, 256;\n\
             bra L_HSCAT_COL;\n\
         L_HSCAT_NEXT:\n\
             add.u32 %r6, %r6, %r7;\n\
             bra L_HSCAT_ROW;\n\
         L_HWAIT_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    out
}

/// Emit one stage of async loads for `sm120_mxf4_prefill_128x64_2s_f32` into stage `stg_reg` (0 or 1).
fn emit_mxf4_128x64_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 5; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 2; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd6, %rd25; add.u64 %rd29, %rd13, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 11; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd7, %rd25; add.u64 %rd29, %rd15, %rd28;\n\
         \x20   @%p_tx cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szx;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;  cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd9, %rd26; add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 4, %r_szws;\n\
         \x20   shl.b32 %r35, {stg_reg}, 8;  cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 4, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Emit one stage of async loads for `sm120_mxf4_swiglu_gu_64x64_2s_f32` into stage `stg_reg` (0 or 1).
fn emit_mxf4_sw64x64_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 5; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 2; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 11; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd7, %rd25; add.u64 %rd29, %rd15, %rd28;\n\
         \x20   @%p_tx cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szx;\n\
         \x20   add.u64 %rd27, %rd8, %rd25; add.u64 %rd29, %rd13, %rd28;\n\
         \x20   @%p_tx cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   add.u64 %rd27, %rd9, %rd25; add.u64 %rd29, %rd14, %rd28;\n\
         \x20   @%p_tx cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 8; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 4, %r_szxs;\n\
         \x20   add.u64 %rd27, %rd11, %rd26; add.u64 %rd29, %rd19, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 4, %r_szws;\n\
         \x20   add.u64 %rd27, %rd12, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 4, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Native Blackwell (`sm_120a`/`sm_121a`) 2-stage `cp.async.cg` `mxf4nvf4` prefill kernels.
fn build_sm120_mxf4_2s_prefill_ptx() -> String {
    let mut out = String::with_capacity(28_000);

    // ========================================================================
    // 7. sm120_mxf4_prefill_128x64_2s_f32
    //    Grid: (ceil(N/128), ceil(M/64), 1), Block: 256 (8 warps: 4N x 2M)
    //    SMEM: 2*(4096 + 2048 + 512 + 256) = 13,824 B (13.5 KiB)
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_mxf4_prefill_128x64_2s_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[8192];\n\
             .shared .align 16 .b8  s_x[4096];\n\
             .shared .align 16 .u32 s_ws[256];\n\
             .shared .align 16 .u32 s_xs[128];\n\
             .reg .pred %p<12>, %p_acc, %p_t0, %p_tx, %p_tws, %p_txs;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<40>, %r_szw, %r_szx, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %c<32>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             // Cooperative cp.async global pointers (clamped row + src_size zero-fill)\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd6, %r18, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %p_tx, %r0, 128;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 4, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd9, %r20, %r14; add.u64 %rd9, %rd3, %rd9;\n\
             setp.lt.u32 %p_txs, %r0, 64;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 4, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             mov.u64 %rd11, s_w;  shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd12, %r22; add.u64 %rd13, %rd11, %rd12;\n\
             mov.u64 %rd14, s_x;  add.u64 %rd15, %rd14, %rd12;\n\
             mov.u64 %rd16, s_ws; shl.b32 %r23, %r0, 2; cvt.u64.u32 %rd17, %r23; add.u64 %rd18, %rd16, %rd17;\n\
             mov.u64 %rd19, s_xs; add.u64 %rd20, %rd19, %rd17;\n\
             // SMEM read base offsets for this lane (stage 0)\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd14, %rd21;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd19, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd11, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0;\n\
             shl.b32 %r31, %r31, 2; cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd16, %rd24;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MP2_EPI;\n\
             mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_128x64_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MP2_LOOP;\n\
             mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_128x64_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MP2_LOOP:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MP2_EPI;\n\
             add.u32 %r_nx, %r32, 1;\n\
             setp.lt.u32 %p0, %r_nx, %r15;\n\
             @%p0 cp.async.wait_group 1;\n\
             @!%p0 cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             and.b32 %r_st, %r32, 1;\n\
             shl.b32 %r35, %r_st, 11; cvt.u64.u32 %rd28, %r35; add.u64 %rd30, %rd21, %rd28;\n\
             shl.b32 %r35, %r_st, 8;  cvt.u64.u32 %rd28, %r35; add.u64 %rd31, %rd22, %rd28;\n\
             shl.b32 %r35, %r_st, 12; cvt.u64.u32 %rd28, %r35; add.u64 %rd32, %rd23, %rd28;\n\
             shl.b32 %r35, %r_st, 9;  cvt.u64.u32 %rd28, %r35; add.u64 %rd33, %rd24, %rd28;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd30 + {}]; ld.shared.b32 %b{b1}, [%rd30 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd31 + {off_s}];",
            off_b,
            off_b + 16
        );
    }
    for an in 0..2usize {
        let off_a0 = an * 512;
        let off_a1 = off_a0 + 256;
        let off_sa = an * 64;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd32 + {}]; ld.shared.b32 %a2, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd32 + {}]; ld.shared.b32 %a3, [%rd32 + {}];\n\
             \x20   ld.shared.b32 %sfa, [%rd33 + {off_sa}];",
            off_a0,
            off_a0 + 16,
            off_a1,
            off_a1 + 16
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let b0 = bm * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r_nx, %r32, 2;\n\
             setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MP2_NEXT;\n\
             bar.sync 0;\n",
    );
    emit_mxf4_128x64_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MP2_NEXT:\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MP2_LOOP;\n\
         L_MP2_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8;\n\
             \x20   setp.lt.u32 %p4, %r28, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("MP2E_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10;\n\
                 \x20   @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10;\n\
                 \x20   @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rd25 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c,
                c1 = c + 1,
                c2 = c + 2,
                c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 8. sm120_mxf4_swiglu_gu_64x64_2s_f32
    //    Grid: (ceil(I/64), ceil(M/64), 1), Block: 256 (8 warps: 4N x 2M)
    //    SMEM: 2*(2048 + 2048 + 2048 + 256 + 256 + 256) = 13,824 B (13.5 KiB)
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_mxf4_swiglu_gu_64x64_2s_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_wgs,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_wus,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[4096];\n\
             .shared .align 16 .b8  s_wg[4096];\n\
             .shared .align 16 .b8  s_wu[4096];\n\
             .shared .align 16 .u32 s_xs[128];\n\
             .shared .align 16 .u32 s_wgs[128];\n\
             .shared .align 16 .u32 s_wus[128];\n\
             .reg .pred %p<12>, %p_t0, %p_tx, %p_txs;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<40>, %r_szw, %r_szx, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2;\n\
             .reg .u64  %rd<36>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %ft;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg];\n\
             ld.param.u64 %rd3, [p_wgs];\n\
             ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu];\n\
             ld.param.u64 %rd5, [p_wus];\n\
             ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd6, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             setp.lt.u32 %p_tx, %r0, 128;\n\
             setp.lt.u32 %p_txs, %r0, 64;\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             cvt.u64.u32 %rd34, %r17;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd34; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd35, %r18, %r13; add.u64 %rd35, %rd35, %rd34;\n\
             add.u64 %rd8, %rd2, %rd35; add.u64 %rd9, %rd4, %rd35;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 4, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 4, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd35, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd35; add.u64 %rd12, %rd5, %rd35;\n\
             shl.b32 %r22, %r0, 4; cvt.u64.u32 %rd34, %r22;\n\
             mov.u64 %rd13, s_wg; add.u64 %rd13, %rd13, %rd34;\n\
             mov.u64 %rd14, s_wu; add.u64 %rd14, %rd14, %rd34;\n\
             mov.u64 %rd15, s_x;  add.u64 %rd15, %rd15, %rd34;\n\
             shl.b32 %r23, %r0, 2; cvt.u64.u32 %rd34, %r23;\n\
             mov.u64 %rd18, s_xs;  add.u64 %rd18, %rd18, %rd34;\n\
             mov.u64 %rd19, s_wgs; add.u64 %rd19, %rd19, %rd34;\n\
             mov.u64 %rd20, s_wus; add.u64 %rd20, %rd20, %rd34;\n\
             // SMEM read base offsets for this lane (stage 0)\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             mov.u64 %rd21, s_x;  cvt.u64.u32 %rd34, %r25; add.u64 %rd21, %rd21, %rd34;\n\
             shl.b32 %r27, %r24, 2; mov.u64 %rd22, s_xs; cvt.u64.u32 %rd34, %r27; add.u64 %rd22, %rd22, %rd34;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd34, %r29;\n\
             mov.u64 %rd23, s_wg; add.u64 %rd23, %rd23, %rd34;\n\
             mov.u64 %rd24, s_wu; add.u64 %rd24, %rd24, %rd34;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2; cvt.u64.u32 %rd34, %r31;\n\
             mov.u64 %rd16, s_wgs; add.u64 %rd16, %rd16, %rd34;\n\
             mov.u64 %rd17, s_wus; add.u64 %rd17, %rd17, %rd34;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSW2_EPI;\n\
             mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_sw64x64_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSW2_LOOP;\n\
             mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_sw64x64_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MSW2_LOOP:\n\
             setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSW2_EPI;\n\
             add.u32 %r_nx, %r32, 1;\n\
             setp.lt.u32 %p0, %r_nx, %r15;\n\
             @%p0 cp.async.wait_group 1;\n\
             @!%p0 cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             and.b32 %r_st, %r32, 1;\n\
             shl.b32 %r35, %r_st, 11; cvt.u64.u32 %rd28, %r35;\n\
             shl.b32 %r35, %r_st, 8;  cvt.u64.u32 %rd29, %r35;\n\
             add.u64 %rd30, %rd21, %rd28; add.u64 %rd31, %rd22, %rd29;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd30 + {}]; ld.shared.b32 %b{b1}, [%rd30 + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd31 + {off_s}];",
            off_b,
            off_b + 16
        );
    }
    for (wbase, sbase, cpfx) in [("%rd23", "%rd16", "%cg"), ("%rd24", "%rd17", "%cu")] {
        let _ = writeln!(
            out,
            "    add.u64 %rd32, {wbase}, %rd28; add.u64 %rd33, {sbase}, %rd29;\n\
             \x20   ld.shared.b32 %a0, [%rd32 +   0]; ld.shared.b32 %a2, [%rd32 +  16];\n\
             \x20   ld.shared.b32 %a1, [%rd32 + 256]; ld.shared.b32 %a3, [%rd32 + 272];\n\
             \x20   ld.shared.b32 %sfa, [%rd33];"
        );
        for bm in 0..4usize {
            let c = bm * 4;
            let b0 = bm * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{{cpfx}{}, {cpfx}{}, {cpfx}{}, {cpfx}{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{{cpfx}{}, {cpfx}{}, {cpfx}{}, {cpfx}{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    add.u32 %r_nx, %r32, 2;\n\
             setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MSW2_NEXT;\n\
             bar.sync 0;\n",
    );
    emit_mxf4_sw64x64_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MSW2_NEXT:\n\
             add.u32 %r32, %r32, 1;\n\
             bra L_MSW2_LOOP;\n\
         L_MSW2_EPI:\n\
             add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;\n\
             \x20   @!%p6 bra L_MSW2_E{bm}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c2};\n\
             L_MSW2_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;\n\
             \x20   @!%p7 bra L_MSW2_E{bm}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd25 + 32], %cg{c3};\n\
             L_MSW2_E{bm}_DN:",
            c0 = c,
            c1 = c + 1,
            c2 = c + 2,
            c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts + 2-stage `mxf4nvf4` prefill.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_decode_moe_ptx();
    let extra = build_sm120_mxf4_2s_prefill_ptx();
    let mut out = String::with_capacity(raw.len() + extra.len() + 4096);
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
    out.push_str(&extra);
    out
}

/// Build portable SM80/SM86/SM89 fallback PTX (decode + ptrtbl MoE kernels only; bit-exact PRMT decode).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_decode_moe_ptx();
    let mut pre = String::with_capacity(raw.len() + 4096);
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %r38 %r39 %r40",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
