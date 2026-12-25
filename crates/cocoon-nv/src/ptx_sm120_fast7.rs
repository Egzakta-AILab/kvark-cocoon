//! Arena B V7 Zero-Spill `BN=4` NVFP4 Decode (`M=1` 1-acc zero-sync + `M=2..64` 8-acc coop `s_x`)
//! and High-Throughput `128M x 64N x 64K` Portable (`sm_80`/`sm_86`/`sm_89`) FP16-TC Prefill
//! (`ptx_sm120_fast7.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched):
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`):
//!  1. `sm120_nvfp4_w1_m1_bn4_f32`                      - M=1 zero-SMEM zero-sync 1-acc BN=4 decode (0-ULP == #2 == fast6)
//!  2. `sm120_nvfp4_coop_bn4_bm8_f32`                   - M=2..64 coop 8KiB s_x 8-acc BN=4 decode (0-ULP == #1 == fast6)
//!  3. `sm120_nvfp4_w1_m1_swiglu_gu_bn4_f32`            - M=1 zero-SMEM zero-sync 2-acc BN=4 fused SwiGLU (0-ULP == #4 == fast6)
//!  4. `sm120_nvfp4_coop_swiglu_gu_bn4_bm8_f32`         - M=2..64 coop 8KiB s_x 16-acc BN=4 fused SwiGLU (0-ULP == #3 == fast6)
//!  5. `sm120_nvfp4_w1_m1_multi3_bn4_f32`               - M=1 zero-SMEM zero-sync 1-acc BN=4 fused 2/3-mat decode (0-ULP == #1)
//!  6. `sm120_nvfp4_coop_multi3_bn4_bm8_f32`            - M=2..64 coop 8KiB s_x 8-acc BN=4 fused 2/3-mat decode (0-ULP == #1)
//!  7. `sm120_nvfp4_tc_prefill_128m64n_k64_f32`         - BM=128 x BN=64 x BK=64 m16n8k16 prefill (8 MMA/unpack, 0-ULP == ptx_qwen4)
//!  8. `sm120_nvfp4_swiglu_gu_tc_prefill_128m64i_k64_f32` - BM=128 x BI=64 x BK=64 fused SwiGLU prefill (16 MMA/s_x, 0-ULP == ptx_qwen4)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast7.rs")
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

/// Load 16 F32 activations from `[ptr + 0..64]` into 8 `f16x2` (`%xh0..%xh7`).
fn emit_load_x16_to_xh(out: &mut String, ptr: &str) {
    let _ = writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  0];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 16];\n\
         \x20   cvt.rn.f16x2.f32 %xh2, %fx1, %fx0; cvt.rn.f16x2.f32 %xh3, %fx3, %fx2;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 32];\n\
         \x20   cvt.rn.f16x2.f32 %xh4, %fx1, %fx0; cvt.rn.f16x2.f32 %xh5, %fx3, %fx2;\n\
         \x20   ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 48];\n\
         \x20   cvt.rn.f16x2.f32 %xh6, %fx1, %fx0; cvt.rn.f16x2.f32 %xh7, %fx3, %fx2;"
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

/// Bank-conflict-free precomputation of `s_x` store pointer (`%rd_sx_st`) and 4 load pointers
/// (`%rd_sx0..%rd_sx3`) for `s_x[8 rows][8 w_idx][32 lanes]` (`8,192 B`).
fn emit_sx_ptr_setup(out: &mut String) {
    out.push_str(
        "    mov.u64 %rd_sxb, s_x;\n\
         \x20   shr.u32 %r20, %r0, 2; and.b32 %r21, %r0, 3; shl.b32 %r22, %r21, 3;\n\
         \x20   add.u32 %r22, %r20, %r22; and.b32 %r22, %r22, 31;\n\
         \x20   shl.b32 %r21, %r21, 6; add.u32 %r22, %r21, %r22; shl.b32 %r22, %r22, 2;\n\
         \x20   cvt.u64.u32 %rd_sx_st, %r22; add.u64 %rd_sx_st, %rd_sxb, %rd_sx_st;\n\
         \x20   and.b32 %r23, %r2, 31; shl.b32 %r23, %r23, 2;\n\
         \x20   cvt.u64.u32 %rd_sx0, %r23; add.u64 %rd_sx0, %rd_sxb, %rd_sx0;\n\
         \x20   add.u32 %r23, %r2,  8; and.b32 %r23, %r23, 31; shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 256;\n\
         \x20   cvt.u64.u32 %rd_sx1, %r23; add.u64 %rd_sx1, %rd_sxb, %rd_sx1;\n\
         \x20   add.u32 %r23, %r2, 16; and.b32 %r23, %r23, 31; shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 512;\n\
         \x20   cvt.u64.u32 %rd_sx2, %r23; add.u64 %rd_sx2, %rd_sxb, %rd_sx2;\n\
         \x20   add.u32 %r23, %r2, 24; and.b32 %r23, %r23, 31; shl.b32 %r23, %r23, 2; add.u32 %r23, %r23, 768;\n\
         \x20   cvt.u64.u32 %rd_sx3, %r23; add.u64 %rd_sx3, %rd_sxb, %rd_sx3;\n",
    );
}

fn emit_load_xh_from_sx(out: &mut String, r: usize) {
    let ro = r * 1024;
    let _ = writeln!(
        out,
        "    ld.shared.b32 %xh0, [%rd_sx0 + {}]; ld.shared.b32 %xh1, [%rd_sx0 + {}];\n\
         \x20   ld.shared.b32 %xh2, [%rd_sx1 + {}]; ld.shared.b32 %xh3, [%rd_sx1 + {}];\n\
         \x20   ld.shared.b32 %xh4, [%rd_sx2 + {}]; ld.shared.b32 %xh5, [%rd_sx2 + {}];\n\
         \x20   ld.shared.b32 %xh6, [%rd_sx3 + {}]; ld.shared.b32 %xh7, [%rd_sx3 + {}];",
        ro,
        ro + 128,
        ro,
        ro + 128,
        ro,
        ro + 128,
        ro,
        ro + 128
    );
}

fn emit_coop_load_x_row_to_sx(out: &mut String, r: usize) {
    let ro = r * 1024;
    let _ = writeln!(
        out,
        "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_xcur];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
         \x20   st.shared.b32 [%rd_sx_st + {}], %xh0; st.shared.b32 [%rd_sx_st + {}], %xh1;",
        ro,
        ro + 128
    );
}

/// Raw PTX containing all 8 portable/Blackwell V7 kernels.
fn build_raw_ptx() -> String {
    let mut out = String::with_capacity(96_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm120_nvfp4_w1_m1_bn4_f32
    //    M == 1 zero-SMEM, zero-bar.sync, 1-acc BN=4 (1 row per warp).
    //    Grid: (ceil(N/4), 1, 1), Block: 128, K % 512 == 0.
    //    0-ULP identical to coop_bn4 (#2) and fast6 coop_bn16/bn8!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w1_m1_bn4_f32(\n\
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
             .reg .pred %p<4>, %p_acc;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<26>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_w, %rd_s, %rd_x;\n\
             .reg .f32  %fa0, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r1;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_W1M1_EXIT;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x, %rd0, %rd11;\n\
             mov.f32 %fa0, 0.0;\n\
             mov.u32 %r20, 0;\n\
         L_W1M1_KB:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_W1M1_EPI;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w];\n\
             ld.global.nc.u8 %rs, [%rd_s];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_load_x16_to_xh(&mut out, "%rd_x");
    emit_f16x2_dot16_accum(&mut out, "%fa0");
    out.push_str(
        "    add.u64 %rd_w, %rd_w, 256;\n\
             add.u64 %rd_s, %rd_s, 32;\n\
             add.u64 %rd_x, %rd_x, 2048;\n\
             add.u32 %r20, %r20, 1; bra L_W1M1_KB;\n\
         L_W1M1_EPI:\n",
    );
    emit_warp_reduce_f32(&mut out, "%fa0");
    out.push_str(
        "    setp.ne.u32 %p1, %r2, 0; @%p1 bra L_W1M1_EXIT;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
             @!%p_acc bra L_W1M1_ST;\n\
             ld.global.nc.f32 %fa_sc, [%rd4];\n\
             ld.global.f32 %f_old, [%rd12];\n\
             fma.rn.f32 %fa0, %fa0, %fa_sc, %f_old;\n\
         L_W1M1_ST:\n\
             st.global.f32 [%rd12], %fa0;\n\
         L_W1M1_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_coop_bn4_bm8_f32
    //    M = 2..64 zero-spill coop 8 KiB s_x, 8 accs (BN=4, 1 row/warp).
    //    Grid: (ceil(N/4), ceil(M/8), 1), Block: 128, K % 512 == 0.
    //    0-ULP identical to w1_m1_bn4 (#1) and fast6 coop_bn16/bn8!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_coop_bn4_bm8_f32(\n\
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
             .shared .align 16 .u32 s_x[2048];\n\
             .reg .pred %p<8>, %p_acc, %p_v0;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<36>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<20>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_w0, %rd_s0, %rd_x0, %rd_xstep, %rd_xcur;\n\
             .reg .f32  %fa<8>, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_C4_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.ne.u64 %p_acc, %rd4, 0;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r1;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    emit_sx_ptr_setup(&mut out);
    out.push_str(
        "    setp.lt.u32 %p_v0, %r5, %r11;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r5, %r25;\n\
             mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w0, %rd1, %rd10; add.u64 %rd_w0, %rd_w0, %rd11;\n\
             mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s0, %rd2, %rd10; add.u64 %rd_s0, %rd_s0, %rd11;\n",
    );
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r26, 0;\n\
         L_C4_GEN:\n\
             setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_C4_EPI;\n\
             shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_C4_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_C4_XLD_DN:\n\
             bar.sync 0;\n\
             @!%p_v0 bra L_C4_SKIP;\n\
             shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
             shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n\
             add.u64 %rd15, %rd_w0, %rd13; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             add.u64 %rd16, %rd_s0, %rd14; ld.global.nc.u8 %rs, [%rd16];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_C4_SKIP;");
        }
        emit_load_xh_from_sx(&mut out, r);
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{r}"));
    }
    out.push_str(
        "L_C4_SKIP:\n\
             bar.sync 0;\n\
             add.u32 %r26, %r26, 1; bra L_C4_GEN;\n\
         L_C4_EPI:\n\
             @!%p_v0 bra L_C4_EXIT;\n\
             setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_C4_EXIT;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let _ = writeln!(
            out,
            "    @!%p2 bra L_C4_EP_{r}_DN;\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fsc2;\n\
             \x20   add.u32 %r31, %r6, {r};\n\
             \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r5; add.u64 %rd17, %rd17, %rd18;\n\
             \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd3, %rd17;\n\
             \x20   @!%p_acc bra L_C4_EP_{r}_ST;\n\
             \x20   cvt.u64.u32 %rd19, %r31; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
             \x20   ld.global.nc.f32 %fa_sc, [%rd19];\n\
             \x20   ld.global.f32 %f_old, [%rd17];\n\
             \x20   fma.rn.f32 %fa{r}, %fa{r}, %fa_sc, %f_old;\n\
             L_C4_EP_{r}_ST:\n\
             \x20   st.global.f32 [%rd17], %fa{r};\n\
             L_C4_EP_{r}_DN:"
        );
    }
    out.push_str("L_C4_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 3. sm120_nvfp4_w1_m1_swiglu_gu_bn4_f32
    //    M == 1 zero-SMEM, zero-bar.sync, 2-acc BN=4 fused Gate+Up+SwiGLU.
    //    Grid: (ceil(I/4), 1, 1), Block: 128, K % 512 == 0.
    //    0-ULP identical to coop_swiglu_gu_bn4 (#4) and fast6 coop_swiglu_gu_bn8!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w1_m1_swiglu_gu_bn4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<26>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_wg, %rd_sg, %rd_wu, %rd_su, %rd_x;\n\
             .reg .f32  %fg0, %fu0, %fx<4>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r1;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_SWM1_EXIT;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_wg, %rd1, %rd10; add.u64 %rd_wu, %rd3, %rd10;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_sg, %rd2, %rd10; add.u64 %rd_su, %rd4, %rd10;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x, %rd0, %rd11;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0;\n\
             mov.u32 %r20, 0;\n\
         L_SWM1_KB:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_SWM1_EPI;\n",
    );
    emit_load_x16_to_xh(&mut out, "%rd_x");
    out.push_str(
        "    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_wg];\n\
             ld.global.nc.u8 %rs, [%rd_sg];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_f16x2_dot16_accum(&mut out, "%fg0");
    out.push_str(
        "    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_wu];\n\
             ld.global.nc.u8 %rs, [%rd_su];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_f16x2_dot16_accum(&mut out, "%fu0");
    out.push_str(
        "    add.u64 %rd_wg, %rd_wg, 256; add.u64 %rd_wu, %rd_wu, 256;\n\
             add.u64 %rd_sg, %rd_sg, 32;  add.u64 %rd_su, %rd_su, 32;\n\
             add.u64 %rd_x, %rd_x, 2048;\n\
             add.u32 %r20, %r20, 1; bra L_SWM1_KB;\n\
         L_SWM1_EPI:\n",
    );
    emit_warp_reduce_f32(&mut out, "%fg0");
    emit_warp_reduce_f32(&mut out, "%fu0");
    out.push_str(
        "    setp.ne.u32 %p1, %r2, 0; @%p1 bra L_SWM1_EXIT;\n\
             mul.rn.f32 %fg0, %fg0, %fs2g;\n\
             mul.rn.f32 %fu0, %fu0, %fs2u;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd5, %rd12;\n\
             st.global.f32 [%rd12], %fg0;\n\
         L_SWM1_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_coop_swiglu_gu_bn4_bm8_f32
    //    M = 2..64 coop 8 KiB s_x, 16 accs (BN=4, 1 i-row/warp = 4G+4U/s_x).
    //    Grid: (ceil(I/4), ceil(M/8), 1), Block: 128, K % 512 == 0.
    //    0-ULP identical to w1_m1_swiglu_gu_bn4 (#3) and fast6 coop_swiglu_gu_bn8!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_coop_swiglu_gu_bn4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_x[2048];\n\
             .reg .pred %p<8>, %p_v0;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<36>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<20>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_wg0, %rd_sg0, %rd_wu0, %rd_su0, %rd_x0, %rd_xstep, %rd_xcur;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<4>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CSW4_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r1;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    emit_sx_ptr_setup(&mut out);
    out.push_str(
        "    setp.lt.u32 %p_v0, %r5, %r11;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r5, %r25;\n\
             mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_wg0, %rd1, %rd10; add.u64 %rd_wu0, %rd3, %rd10;\n\
             mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd10, %rd10, %rd11;\n\
             add.u64 %rd_sg0, %rd2, %rd10; add.u64 %rd_su0, %rd4, %rd10;\n",
    );
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r26, 0;\n\
         L_CSW4_GEN:\n\
             setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_CSW4_EPI;\n\
             shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW4_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_CSW4_XLD_DN:\n\
             bar.sync 0;\n\
             @!%p_v0 bra L_CSW4_SKIP;\n\
             shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
             shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n\
             add.u64 %rd15, %rd_wg0, %rd13; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             add.u64 %rd16, %rd_sg0, %rd14; ld.global.nc.u8 %rs, [%rd16];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW4_UP;");
        }
        emit_load_xh_from_sx(&mut out, r);
        emit_f16x2_dot16_accum(&mut out, &format!("%fg{r}"));
    }
    out.push_str(
        "L_CSW4_UP:\n\
             add.u64 %rd15, %rd_wu0, %rd13; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             add.u64 %rd16, %rd_su0, %rd14; ld.global.nc.u8 %rs, [%rd16];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW4_SKIP;");
        }
        emit_load_xh_from_sx(&mut out, r);
        emit_f16x2_dot16_accum(&mut out, &format!("%fu{r}"));
    }
    out.push_str(
        "L_CSW4_SKIP:\n\
             bar.sync 0;\n\
             add.u32 %r26, %r26, 1; bra L_CSW4_GEN;\n\
         L_CSW4_EPI:\n\
             @!%p_v0 bra L_CSW4_EXIT;\n\
             setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW4_EXIT;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fg{r}"));
        emit_warp_reduce_f32(&mut out, &format!("%fu{r}"));
        let _ = writeln!(
            out,
            "    @!%p2 bra L_CSW4_EP_{r}_DN;\n\
             \x20   mul.rn.f32 %fg{r}, %fg{r}, %fs2g;\n\
             \x20   mul.rn.f32 %fu{r}, %fu{r}, %fs2u;\n\
             \x20   mul.rn.f32 %ft0, %fg{r}, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             \x20   mul.rn.f32 %fg{r}, %fg{r}, %ft0; mul.rn.f32 %fg{r}, %fg{r}, %fu{r};\n\
             \x20   add.u32 %r31, %r6, {r};\n\
             \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r5; add.u64 %rd17, %rd17, %rd18;\n\
             \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17;\n\
             \x20   st.global.f32 [%rd17], %fg{r};\n\
             L_CSW4_EP_{r}_DN:"
        );
    }
    out.push_str("L_CSW4_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 5. sm120_nvfp4_w1_m1_multi3_bn4_f32
    //    M == 1 zero-SMEM, zero-bar.sync, 1-acc BN=4 fused 2/3-matrix decode.
    //    Grid: ((n0+n1+n2)/4, 1, 1), Block: 128, n0,n1,n2 % 4 == 0, K % 512 == 0.
    //    0-ULP identical to w1_m1_bn4 (#1) and fast6 coop_multi3_bn16!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_w1_m1_multi3_bn4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<36>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<16>, %rd_w, %rd_s, %rd_x;\n\
             .reg .f32  %fa0, %fx<4>, %ft0, %ft1, %fws, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r32, %ctaid.x; shl.b32 %r32, %r32, 2;\n\
             ld.param.u32 %r33, [p_n0];\n\
             ld.param.u32 %r34, [p_n1];\n\
             ld.param.u32 %r35, [p_n2];\n\
             setp.lt.u32 %p0, %r32, %r33; @%p0 bra L_M3M1_S0;\n\
             sub.u32 %r32, %r32, %r33;\n\
             setp.lt.u32 %p0, %r32, %r34; @%p0 bra L_M3M1_S1;\n\
             sub.u32 %r32, %r32, %r34;\n\
             setp.ge.u32 %p0, %r32, %r35; @%p0 bra L_M3M1_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; mov.u32 %r11, %r35;\n\
             bra L_M3M1_GO;\n\
         L_M3M1_S1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %r34;\n\
             bra L_M3M1_GO;\n\
         L_M3M1_S0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %r33;\n\
         L_M3M1_GO:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             add.u32 %r5, %r32, %r1;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_M3M1_EXIT;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r2, 6;\n\
             mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
             mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x, %rd0, %rd11;\n\
             mov.f32 %fa0, 0.0;\n\
             mov.u32 %r20, 0;\n\
         L_M3M1_KB:\n\
             setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_M3M1_EPI;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w];\n\
             ld.global.nc.u8 %rs, [%rd_s];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    emit_load_x16_to_xh(&mut out, "%rd_x");
    emit_f16x2_dot16_accum(&mut out, "%fa0");
    out.push_str(
        "    add.u64 %rd_w, %rd_w, 256;\n\
             add.u64 %rd_s, %rd_s, 32;\n\
             add.u64 %rd_x, %rd_x, 2048;\n\
             add.u32 %r20, %r20, 1; bra L_M3M1_KB;\n\
         L_M3M1_EPI:\n",
    );
    emit_warp_reduce_f32(&mut out, "%fa0");
    out.push_str(
        "    setp.ne.u32 %p1, %r2, 0; @%p1 bra L_M3M1_EXIT;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
             st.global.f32 [%rd12], %fa0;\n\
         L_M3M1_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 6. sm120_nvfp4_coop_multi3_bn4_bm8_f32
    //    M = 2..64 coop 8 KiB s_x, 8-acc BN=4 fused 2/3-matrix decode.
    //    Grid: ((n0+n1+n2)/4, ceil(M/8), 1), Block: 128, n0,n1,n2 % 4 == 0, K % 512 == 0.
    //    0-ULP identical to w1_m1_multi3_bn4 (#5) and fast6 coop_multi3_bn16!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_coop_multi3_bn4_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_x[2048];\n\
             .reg .pred %p<8>, %p_v0;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<38>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<20>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_w0, %rd_s0, %rd_x0, %rd_xstep, %rd_xcur;\n\
             .reg .f32  %fa<8>, %fx<4>, %ft0, %ft1, %fws, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CM3_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r32, %ctaid.x; shl.b32 %r32, %r32, 2;\n\
             ld.param.u32 %r33, [p_n0];\n\
             ld.param.u32 %r34, [p_n1];\n\
             ld.param.u32 %r35, [p_n2];\n\
             setp.lt.u32 %p0, %r32, %r33; @%p0 bra L_CM3_S0;\n\
             sub.u32 %r32, %r32, %r33;\n\
             setp.lt.u32 %p0, %r32, %r34; @%p0 bra L_CM3_S1;\n\
             sub.u32 %r32, %r32, %r34;\n\
             setp.ge.u32 %p0, %r32, %r35; @%p0 bra L_CM3_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; mov.u32 %r11, %r35;\n\
             bra L_CM3_GO;\n\
         L_CM3_S1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %r34;\n\
             bra L_CM3_GO;\n\
         L_CM3_S0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %r33;\n\
         L_CM3_GO:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             add.u32 %r5, %r32, %r1;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    emit_sx_ptr_setup(&mut out);
    out.push_str(
        "    setp.lt.u32 %p_v0, %r5, %r11;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r5, %r25;\n\
             mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w0, %rd1, %rd10; add.u64 %rd_w0, %rd_w0, %rd11;\n\
             mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s0, %rd2, %rd10; add.u64 %rd_s0, %rd_s0, %rd11;\n",
    );
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r26, 0;\n\
         L_CM3_GEN:\n\
             setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_CM3_EPI;\n\
             shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CM3_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_CM3_XLD_DN:\n\
             bar.sync 0;\n\
             @!%p_v0 bra L_CM3_SKIP;\n\
             shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
             shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n\
             add.u64 %rd15, %rd_w0, %rd13; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             add.u64 %rd16, %rd_s0, %rd14; ld.global.nc.u8 %rs, [%rd16];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CM3_SKIP;");
        }
        emit_load_xh_from_sx(&mut out, r);
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{r}"));
    }
    out.push_str(
        "L_CM3_SKIP:\n\
             bar.sync 0;\n\
             add.u32 %r26, %r26, 1; bra L_CM3_GEN;\n\
         L_CM3_EPI:\n\
             @!%p_v0 bra L_CM3_EXIT;\n\
             setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CM3_EXIT;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fa{r}"));
        let _ = writeln!(
            out,
            "    @!%p2 bra L_CM3_EP_{r}_DN;\n\
             \x20   mul.rn.f32 %fa{r}, %fa{r}, %fsc2;\n\
             \x20   add.u32 %r31, %r6, {r};\n\
             \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r5; add.u64 %rd17, %rd17, %rd18;\n\
             \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd3, %rd17;\n\
             \x20   st.global.f32 [%rd17], %fa{r};\n\
             L_CM3_EP_{r}_DN:"
        );
    }
    out.push_str("L_CM3_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 7. sm120_nvfp4_tc_prefill_128m64n_k64_f32
    //    High-throughput portable SM80+ m16n8k16 FP16-TC prefill:
    //    BM=128, BN=64, BK=64, 256 threads (4 N-warps x 2 M-warps), 21.25 KiB SMEM.
    //    8 MMA ops per weight unpack + 1x u32 scale load/BK + unrolled 4x k_sub.
    //    Grid: (ceil(N/64), ceil(M/128), 1), Block: 256, K % 64 == 0.
    //    0-ULP bit-identical to q4_nvfp4_g16_gemm_tc_prefill_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_tc_prefill_128m64n_k64_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[18432];\n\
             .shared .align 16 .b8 s_w[2560];\n\
             .shared .align 16 .b8 s_s[256];\n\
             .reg .pred %p<13>;\n\
             .reg .u32 %r<44>, %rt<3>;\n\
             .reg .u64 %rd<30>;\n\
             .reg .f32 %fa<32>, %fx<8>;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fx7, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;           // warp 0..7\n\
             and.b32 %r2, %r0, 31;          // lane 0..31\n\
             shr.u32 %r3, %r2, 2;           // gid 0..7\n\
             and.b32 %r4, %r2, 3;           // tig 0..3\n\
             shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6\n\
             and.b32 %r34, %r1, 3;          // wn 0..3\n\
             shr.u32 %r35, %r1, 2;          // wm 0..1\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;     // cta_n = ctaid.x * 64\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;     // cta_m = ctaid.y * 128\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36; // warp_m = cta_m + wm*64\n\
             shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;    // warp_n = cta_n + wn*16\n\
             add.u32 %r8, %r7, %r3;                          // n0\n\
             add.u32 %r9, %r8, 8;                            // n1\n\
             setp.lt.u32 %p0, %r8, %r11;\n\
             setp.lt.u32 %p1, %r9, %r11;\n\
             shr.u32 %r13, %r12, 1;         // K/2\n\
             shr.u32 %r15, %r12, 4;         // K/16\n\
             shr.u32 %r27, %r12, 6;         // kb_cnt = K/64\n\
             // Coalesced W load: 256 th x 8B (v2.u32) = 64 rows x 32B\n\
             and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 3;    // w_col = (tid & 3) * 8\n\
             shr.u32 %r38, %r0, 2;                           // w_row = tid >> 2 (0..63)\n\
             add.u32 %r39, %r5, %r38;\n\
             setp.lt.u32 %p8, %r39, %r11;\n\
             cvt.u64.u32 %rd14, %r37;\n\
             mul.wide.u32 %rd5, %r39, %r13; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;\n\
             // Coalesced S load: tid < 64 each load 4B (u32) = 4 E4M3 group scales\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r40, %r5, %r0;\n\
             setp.lt.u32 %p9, %r40, %r11; and.pred %p9, %p9, %p11;\n\
             mul.wide.u32 %rd7, %r40, %r15; add.u64 %rd7, %rd2, %rd7;\n\
             // Shared bases (s_x stride 144B, s_w stride 40B, s_s stride 4B)\n\
             mov.u64 %rd9, s_x;\n\
             shl.b32 %r16, %r35, 6; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd9, %rd10;    // s_x read base\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;            // x_row0 (0..15), x_c4 (0..15)\n\
             mul.lo.u32 %r18, %r41, 144; shl.b32 %r19, %r42, 3; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd9, %rd11;    // s_x store base\n\
             mov.u64 %rd24, s_w;\n\
             shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r17, %r16, 40; add.u32 %r17, %r17, %r4;\n\
             cvt.u64.u32 %rd6, %r17; add.u64 %rd6, %rd24, %rd6;      // s_w read base\n\
             mul.lo.u32 %r18, %r38, 40; add.u32 %r18, %r18, %r37;\n\
             cvt.u64.u32 %rd25, %r18; add.u64 %rd25, %rd24, %rd25;   // s_w store base\n\
             mov.u64 %rd26, s_s;\n\
             shl.b32 %r17, %r16, 2; cvt.u64.u32 %rd8, %r17; add.u64 %rd8, %rd26, %rd8;\n\
             shl.b32 %r18, %r0, 2;  cvt.u64.u32 %rd27, %r18; add.u64 %rd27, %rd26, %rd27;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
         L_P7_KB:\n\
             setp.ge.u32 %p2, %r20, %r27; @%p2 bra L_P7_STORE;\n\
             // 1. Cooperative load X[cta_m..+128, kb*64..+64] -> s_x (F16, 8x v4.f32/th)\n\
             shl.b32 %r21, %r20, 6; shl.b32 %r22, %r42, 2; add.u32 %r22, %r21, %r22;\n\
             mov.u64 %rd12, %rd11;\n\
             mov.u32 %r23, %r41;\n\
         L_P7_LDX:\n\
             setp.ge.u32 %p3, %r23, 128; @%p3 bra L_P7_LDW;\n\
             add.u32 %r24, %r6, %r23;\n\
             setp.lt.u32 %p4, %r24, %r10;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             @!%p4 bra L_P7_LDX_ST;\n\
             mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;\n\
             shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];\n\
         L_P7_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %fx1, %fx0; cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%rd12], {%hx0, %hx1};\n\
             add.u64 %rd12, %rd12, 2304;\n\
             add.u32 %r23, %r23, 16;\n\
             bra L_P7_LDX;\n\
         L_P7_LDW:\n\
             shl.b32 %r25, %r20, 5; cvt.u64.u32 %rd14, %r25; add.u64 %rd15, %rd5, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd25], {%r30, %r31};\n\
             @!%p11 bra L_P7_SYNC;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd14, %r25; add.u64 %rd16, %rd7, %rd14;\n\
             mov.u32 %r32, 0;\n\
             @%p9 ld.global.nc.u32 %r32, [%rd16];\n\
             st.shared.u32 [%rd27], %r32;\n\
         L_P7_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r32, [%rd8 +  0];\n\
             ld.shared.u32 %r33, [%rd8 + 32];\n",
    );
    let prmt_sels = ["0x0040", "0x0051", "0x0062", "0x0073"];
    for ks in 0..4usize {
        let wo = ks * 8;
        let xo = ks * 32;
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r32, %r33, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010;\n\
             \x20   prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.u8 %r28, [%rd6 + {}]; ld.shared.u8 %r29, [%rd6 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.u8 %r28, [%rd6 + {}]; ld.shared.u8 %r29, [%rd6 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 4,
            wo + 320,
            wo + 324
        );
        for mt in 0..8usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa{}, %fa{}, %fa{}, %fa{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa{}, %fa{}, %fa{}, %fa{}}};",
                xoff,
                xoff + 16,
                a, a + 1, a + 2, a + 3,
                a, a + 1, a + 2, a + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1; bra L_P7_KB;\n\
         L_P7_STORE:\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mul.f32 %fa{i}, %fa{i}, %fx7;");
    }
    out.push_str(
        "    setp.ne.u64 %p10, %rd4, 0;\n\
             cvt.u64.u32 %rd20, %r11; shl.b64 %rd20, %rd20, 2;\n\
             cvt.u64.u32 %rd21, %r8;\n",
    );
    for mt in 0..8usize {
        let a = mt * 4;
        if mt == 0 {
            out.push_str("    add.u32 %r21, %r36, %r14;\n");
        } else {
            out.push_str("    add.u32 %r21, %r21, 8;\n");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r21, 1;\n\
             \x20   setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;\n\
             \x20   and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;\n\
             \x20   and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;\n\
             \x20   mul.wide.u32 %rd22, %r21, %r11; add.u64 %rd22, %rd22, %rd21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd3, %rd22;\n\
             \x20   @!%p10 bra L_P7_ST{mt};\n\
             \x20   cvt.u64.u32 %rd23, %r21; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd4, %rd23;\n\
             \x20   @%p2 ld.global.nc.f32 %fx0, [%rd23]; @%p3 ld.global.nc.f32 %fx1, [%rd23 + 4];\n\
             \x20   @%p4 ld.global.f32 %fx2, [%rd22 +  0]; @%p4 fma.rn.f32 %fa{a0}, %fa{a0}, %fx0, %fx2;\n\
             \x20   @%p5 ld.global.f32 %fx3, [%rd22 + 32]; @%p5 fma.rn.f32 %fa{a2}, %fa{a2}, %fx0, %fx3;\n\
             \x20   add.u64 %rd23, %rd22, %rd20;\n\
             \x20   @%p6 ld.global.f32 %fx2, [%rd23 +  0]; @%p6 fma.rn.f32 %fa{a1}, %fa{a1}, %fx1, %fx2;\n\
             \x20   @%p7 ld.global.f32 %fx3, [%rd23 + 32]; @%p7 fma.rn.f32 %fa{a3}, %fa{a3}, %fx1, %fx3;\n\
             L_P7_ST{mt}:\n\
             \x20   @%p4 st.global.f32 [%rd22 +  0], %fa{a0}; @%p5 st.global.f32 [%rd22 + 32], %fa{a2};\n\
             \x20   add.u64 %rd22, %rd22, %rd20;\n\
             \x20   @%p6 st.global.f32 [%rd22 +  0], %fa{a1}; @%p7 st.global.f32 [%rd22 + 32], %fa{a3};",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3
        );
    }
    out.push_str("    ret;\n}\n\n");

    // ========================================================================
    // 8. sm120_nvfp4_swiglu_gu_tc_prefill_128m64i_k64_f32
    //    High-throughput portable SM80+ m16n8k16 fused Gate+Up+SwiGLU prefill:
    //    BM=128, BI=64, BK=64, 256 threads (4 I-warps x 2 M-warps), 23.5 KiB SMEM.
    //    16 MMA ops per s_x load, 8 MMA ops per weight unpack!
    //    Grid: (ceil(I/64), ceil(M/128), 1), Block: 256, K % 64 == 0.
    //    0-ULP bit-identical to q38_dense_gu_swiglu_nvfp4_tc_prefill!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_swiglu_gu_tc_prefill_128m64i_k64_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_gw_u8, .param .u64 p_gs_e4m3, .param .f32 p_g_scale2,\n\
             .param .u64 p_uw_u8, .param .u64 p_us_e4m3, .param .f32 p_u_scale2,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[18432];\n\
             .shared .align 16 .b8 s_wg[2560];\n\
             .shared .align 16 .b8 s_wu[2560];\n\
             .shared .align 16 .b8 s_sg[256];\n\
             .shared .align 16 .b8 s_su[256];\n\
             .reg .pred %p<13>;\n\
             .reg .u32 %r<46>, %rt<3>;\n\
             .reg .u64 %rd<36>;\n\
             .reg .f32 %fg<32>, %fu<32>, %fx<8>;\n\
             .reg .b16 %he0;\n\
             .reg .b32 %ma<4>, %mb<2>, %hx<2>, %sc<3>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_gw_u8]; ld.param.u64 %rd2, [p_gs_e4m3]; ld.param.f32 %fx6, [p_g_scale2];\n\
             ld.param.u64 %rd3, [p_uw_u8]; ld.param.u64 %rd4, [p_us_e4m3]; ld.param.f32 %fx7, [p_u_scale2];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shl.b32 %r36, %r35, 6; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r7, %r34, 4; add.u32 %r7, %r5, %r7;\n\
             add.u32 %r8, %r7, %r3; add.u32 %r9, %r8, 8;\n\
             setp.lt.u32 %p0, %r8, %r11; setp.lt.u32 %p1, %r9, %r11;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r15, %r12, 4; shr.u32 %r27, %r12, 6;\n\
             and.b32 %r37, %r0, 3; shl.b32 %r37, %r37, 3;\n\
             shr.u32 %r38, %r0, 2; add.u32 %r39, %r5, %r38;\n\
             setp.lt.u32 %p8, %r39, %r11;\n\
             cvt.u64.u32 %rd14, %r37; mul.wide.u32 %rd15, %r39, %r13; add.u64 %rd15, %rd15, %rd14;\n\
             add.u64 %rd6, %rd1, %rd15; add.u64 %rd7, %rd3, %rd15;   // global gw, uw load ptrs\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             add.u32 %r40, %r5, %r0;\n\
             setp.lt.u32 %p9, %r40, %r11; and.pred %p9, %p9, %p11;\n\
             mul.wide.u32 %rd15, %r40, %r15;\n\
             add.u64 %rd8, %rd2, %rd15; add.u64 %rd9, %rd4, %rd15;   // global gs, us load ptrs\n\
             // Shared bases\n\
             mov.u64 %rd16, s_x;\n\
             shl.b32 %r16, %r35, 6; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd16, %rd10;   // s_x read base\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             mul.lo.u32 %r18, %r41, 144; shl.b32 %r19, %r42, 3; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd16, %rd11;   // s_x store base\n\
             shl.b32 %r16, %r34, 4; add.u32 %r16, %r16, %r3;\n\
             mul.lo.u32 %r17, %r16, 40; add.u32 %r17, %r17, %r4; cvt.u64.u32 %rd17, %r17;\n\
             mov.u64 %rd24, s_wg; add.u64 %rd20, %rd24, %rd17;       // s_wg read base\n\
             mov.u64 %rd25, s_wu; add.u64 %rd21, %rd25, %rd17;       // s_wu read base\n\
             mul.lo.u32 %r18, %r38, 40; add.u32 %r18, %r18, %r37; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd24, %rd24, %rd17; add.u64 %rd25, %rd25, %rd17; // s_wg, s_wu store bases\n\
             shl.b32 %r17, %r16, 2; cvt.u64.u32 %rd17, %r17;\n\
             mov.u64 %rd26, s_sg; add.u64 %rd22, %rd26, %rd17;       // s_sg read base\n\
             mov.u64 %rd27, s_su; add.u64 %rd23, %rd27, %rd17;       // s_su read base\n\
             shl.b32 %r18, %r0, 2; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd26, %rd26, %rd17; add.u64 %rd27, %rd27, %rd17; // s_sg, s_su store bases\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r20, 0;\n\
         L_SWP7_KB:\n\
             setp.ge.u32 %p2, %r20, %r27; @%p2 bra L_SWP7_STORE;\n\
             shl.b32 %r21, %r20, 6; shl.b32 %r22, %r42, 2; add.u32 %r22, %r21, %r22;\n\
             mov.u64 %rd12, %rd11;\n\
             mov.u32 %r23, %r41;\n\
         L_SWP7_LDX:\n\
             setp.ge.u32 %p3, %r23, 128; @%p3 bra L_SWP7_LDW;\n\
             add.u32 %r24, %r6, %r23;\n\
             setp.lt.u32 %p4, %r24, %r10;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             @!%p4 bra L_SWP7_LDX_ST;\n\
             mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;\n\
             shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];\n\
         L_SWP7_LDX_ST:\n\
             cvt.rn.f16x2.f32 %hx0, %fx1, %fx0; cvt.rn.f16x2.f32 %hx1, %fx3, %fx2;\n\
             st.shared.v2.b32 [%rd12], {%hx0, %hx1};\n\
             add.u64 %rd12, %rd12, 2304;\n\
             add.u32 %r23, %r23, 16;\n\
             bra L_SWP7_LDX;\n\
         L_SWP7_LDW:\n\
             shl.b32 %r25, %r20, 5; cvt.u64.u32 %rd14, %r25;\n\
             add.u64 %rd15, %rd6, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd24], {%r30, %r31};\n\
             add.u64 %rd15, %rd7, %rd14;\n\
             mov.u32 %r30, 0; mov.u32 %r31, 0;\n\
             @%p8 ld.global.nc.v2.u32 {%r30, %r31}, [%rd15];\n\
             st.shared.v2.u32 [%rd25], {%r30, %r31};\n\
             @!%p11 bra L_SWP7_SYNC;\n\
             shl.b32 %r25, %r20, 2; cvt.u64.u32 %rd14, %r25;\n\
             add.u64 %rd16, %rd8, %rd14; mov.u32 %r32, 0; @%p9 ld.global.nc.u32 %r32, [%rd16]; st.shared.u32 [%rd26], %r32;\n\
             add.u64 %rd16, %rd9, %rd14; mov.u32 %r32, 0; @%p9 ld.global.nc.u32 %r32, [%rd16]; st.shared.u32 [%rd27], %r32;\n\
         L_SWP7_SYNC:\n\
             bar.sync 0;\n\
             // Gate scales in %r32/%r33, Up scales in %r43/%r44\n\
             ld.shared.u32 %r32, [%rd22 +  0]; ld.shared.u32 %r33, [%rd22 + 32];\n\
             ld.shared.u32 %r43, [%rd23 +  0]; ld.shared.u32 %r44, [%rd23 + 32];\n",
    );
    for ks in 0..4usize {
        let wo = ks * 8;
        let xo = ks * 32;
        // Gate
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r32, %r33, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.u8 %r28, [%rd20 + {}]; ld.shared.u8 %r29, [%rd20 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.u8 %r28, [%rd20 + {}]; ld.shared.u8 %r29, [%rd20 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 4,
            wo + 320,
            wo + 324
        );
        for mt in 0..8usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fg{}, %fg{}, %fg{}, %fg{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg{}, %fg{}, %fg{}, %fg{}}};",
                xoff,
                xoff + 16,
                a, a + 1, a + 2, a + 3,
                a, a + 1, a + 2, a + 3
            );
        }
        // Up
        let _ = writeln!(
            out,
            "    prmt.b32 %r28, %r43, %r44, {};\n\
             \x20   cvt.u16.u32 %he0, %r28;\n\
             \x20   // @E4M3X2_F16X2 %he0 %sc0\n\
             \x20   prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;\n\
             \x20   ld.shared.u8 %r28, [%rd21 + {}]; ld.shared.u8 %r29, [%rd21 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma0 %ma2\n\
             \x20   mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;\n\
             \x20   ld.shared.u8 %r28, [%rd21 + {}]; ld.shared.u8 %r29, [%rd21 + {}];\n\
             \x20   shl.b32 %r29, %r29, 8; or.b32 %r28, %r28, %r29;\n\
             \x20   // @SM120_E2M1X4_F16X2 %r28 %ma1 %ma3\n\
             \x20   mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;",
            prmt_sels[ks],
            wo,
            wo + 4,
            wo + 320,
            wo + 324
        );
        for mt in 0..8usize {
            let xoff = mt * 1152 + xo;
            let a = mt * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd10 + {}]; ld.shared.b32 %mb1, [%rd10 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fu{}, %fu{}, %fu{}, %fu{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fu{}, %fu{}, %fu{}, %fu{}}};",
                xoff,
                xoff + 16,
                a, a + 1, a + 2, a + 3,
                a, a + 1, a + 2, a + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1; bra L_SWP7_KB;\n\
         L_SWP7_STORE:\n",
    );
    for i in 0..32 {
        let _ = writeln!(
            out,
            "    mul.f32 %fg{i}, %fg{i}, %fx6; mul.f32 %fu{i}, %fu{i}, %fx7;\n\
             \x20   mul.f32 %fx0, %fg{i}, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx0; add.f32 %fx1, %fx1, 1.0; rcp.approx.f32 %fx1, %fx1; mul.f32 %fg{i}, %fg{i}, %fx1; mul.f32 %fg{i}, %fg{i}, %fu{i};"
        );
    }
    out.push_str(
        "    cvt.u64.u32 %rd19, %r11; shl.b64 %rd19, %rd19, 2;\n\
             cvt.u64.u32 %rd20, %r8;\n",
    );
    for mt in 0..8usize {
        let a = mt * 4;
        if mt == 0 {
            out.push_str("    add.u32 %r21, %r36, %r14;\n");
        } else {
            out.push_str("    add.u32 %r21, %r21, 8;\n");
        }
        let _ = writeln!(
            out,
            "    add.u32 %r22, %r21, 1;\n\
             \x20   setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;\n\
             \x20   and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;\n\
             \x20   and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;\n\
             \x20   mul.wide.u32 %rd21, %r21, %r11; add.u64 %rd21, %rd21, %rd20; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd5, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd21 +  0], %fg{a0}; @%p5 st.global.f32 [%rd21 + 32], %fg{a2};\n\
             \x20   add.u64 %rd21, %rd21, %rd19;\n\
             \x20   @%p6 st.global.f32 [%rd21 +  0], %fg{a1}; @%p7 st.global.f32 [%rd21 + 32], %fg{a3};",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3
        );
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_ptx();
    let mut out = String::with_capacity(raw.len() + 4096);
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
    let mut pre = String::with_capacity(raw.len() + 4096);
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
