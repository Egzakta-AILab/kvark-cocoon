//! Arena B V6 Coalesced Cooperative NVFP4 Decode, Dual-Mode MoE, Vectorized HC,
//! Canonical M<=64 Router+Bucket, Fused BF16 Small-N Pair Prefill, and Bank-Conflict-Free
//! Swizzled Blackwell MXF4 Prefill (`ptx_sm120_fast6.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched):
//!
//! Portable (`sm_80`/`sm_86`/`sm_89`) + Native Blackwell (`sm_120a`/`sm_121a`):
//!  1. `sm120_nvfp4_coop_bn16_bm8_f32`           - 4-warp coop 8KiB s_x, BN=16 coalesced 256B decode (0-ULP M=1..64)
//!  2. `sm120_nvfp4_coop_bn8_bm8_f32`            - 4-warp coop 8KiB s_x, BN=8 coalesced 256B decode (0-ULP identical to #1)
//!  3. `sm120_nvfp4_coop_multi3_bn16_bm8_f32`    - 1-launch fused 2/3-matrix NVFP4 decode sharing d_x (0-ULP identical to #1)
//!  4. `sm120_nvfp4_coop_swiglu_gu_bn8_bm8_f32`  - 4-warp coop 8KiB s_x fused Gate+Up+SwiGLU (8G+8U=16 rows/s_x, 0-ULP M=1..64)
//!  5. `sm120_nvfp4_moe_ptrtbl_coop_gu_f32`      - Dual-mode (slab OR ptrtbl) coop s_x MoE GU+SwiGLU (0-ULP placement & M=1..64)
//!  6. `sm120_nvfp4_moe_ptrtbl_coop_down_f32`    - Dual-mode (slab OR ptrtbl) coop s_x MoE Down+Weight+Scatter (0-ULP placement & M=1..64)
//!  7. `sm120_nvfp4_hc_down_inj_post_bm8_f32`    - 1-launch M=1..64 coalesced v2.u32 SK=4 hc.down (NVFP4+SiLU) + hc.inject (BF16+2*sig)
//!  8. `sm120_nvfp4_hc_up_gate_mix_bm8_f32`      - 1-launch M=1..64 zero-K-loop half-warp coalesced hc.up (NVFP4, lr=256) + sig + mean
//!  9. `sm120_q4_router_topk_bucket_m64_f32`     - Canonical M=1..64 1-launch fused router_topk + moe_bucket (0-ULP identical)
//! 10. `sm120_bf16_ab_pair_prefill_bm16_bn64_f32`- 1-launch BF16 small-N pair prefill (in_proj_a + in_proj_b, 1 load of d_x, m16n8k16)
//!
//! Native Blackwell (`sm_120a`/`sm_121a`) ONLY (PTX 8.7 `mxf4nvf4`):
//! 11. `sm120_mxf4_prefill_128x128_k128_2s_swz_f32`  - 0-bank-conflict XOR-swizzled 128x128x128 2-stage mxf4nvf4 prefill
//! 12. `sm120_mxf4_swiglu_gu_64x128_k128_2s_swz_f32` - 0-bank-conflict XOR-swizzled 64x128x128 2-stage mxf4nvf4 fused SwiGLU

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast6.rs")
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

/// Emit bank-conflict-free precomputation of `s_x` store pointer (`%rd_sx_st`) and 4 load pointers
/// (`%rd_sx0..%rd_sx3`) for `s_x[8 rows][8 w_idx][32 lanes]` (`8,192 B` total).
/// Expects `%r0 = tid (0..127)`, `%r2 = lane (0..31)`, and shared array `s_x`.
fn emit_sx_ptr_setup(out: &mut String) {
    out.push_str(
        "    // 0-conflict s_x[r][w_idx][((lane + (w_idx>>1)*8) & 31)] (8,192 B)\n\
         \x20   mov.u64 %rd_sxb, s_x;\n\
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

/// Emit 0-conflict load of 8 `f16x2` (`%xh0..%xh7`) for row `r` (`0..7`) from `s_x`.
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

/// Emit cooperative load of `1` row `r` from `d_x` at `%rd_xcur` into `s_x[r]`.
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

/// Emit a complete cooperative NVFP4 dense decode kernel with `rows_per_warp` in `{2, 4}` (`BN = 4 * rows_per_warp`).
fn emit_coop_nvfp4_gemm_kernel(out: &mut String, name: &str, rows_per_warp: usize, lbl: &str) {
    let bn = rows_per_warp * 4;
    let bn_shift = if bn == 16 { 4 } else { 3 };
    let rpw_shift = if rows_per_warp == 4 { 2 } else { 1 };
    let n_acc = rows_per_warp * 8;
    let _ = writeln!(
        out,
        "// ============================================================================\n\
         // {name}\n\
         //   Grid: (ceil(N/{bn}), ceil(M/8), 1), Block: 128 (4 warps x {rows_per_warp} rows/warp)\n\
         //   Coop 8 KiB s_x (0 bank conflicts) + 100% coalesced 256B weight / 32B scale loads.\n\
         //   Requires K % 512 == 0. 0-ULP bit-identical across M=1..64 and BN=8/16/multi3.\n\
         // ============================================================================\n\
         .visible .entry {name}(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w,\n\
         \x20   .param .u64 p_s,\n\
         \x20   .param .f32 p_scale2,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_accum_scale,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_N,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .u32 s_x[2048];\n\
         \x20   .reg .pred %p<12>, %p_m1, %p_acc, %p_v<{rows_per_warp}>;\n\
         \x20   .reg .b16  %he0, %hs<2>;\n\
         \x20   .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
         \x20   .reg .u32  %r<36>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
         \x20   .reg .u64  %rd<20>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_w<{rows_per_warp}>, %rd_s<{rows_per_warp}>, %rd_x0, %rd_xstep, %rd_xcur;\n\
         \x20   .reg .f32  %fa<{n_acc}>, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fa_sc, %f_old;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.f32 %fsc2, [p_scale2];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_N];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
         \x20   setp.ne.u64 %p_acc, %rd4, 0;\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {bn_shift};\n\
         \x20   shl.b32 %r7, %r1, {rpw_shift}; add.u32 %r5, %r5, %r7;\n\
         \x20   shr.u32 %r14, %r12, 9;\n\
         \x20   shr.u32 %r15, %r12, 1;\n\
         \x20   shr.u32 %r16, %r12, 4;\n\
         \x20   shl.b32 %r17, %r2, 3;\n\
         \x20   shl.b32 %r18, %r0, 4;\n\
         \x20   mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
         \x20   cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
         \x20   cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;"
    );
    emit_sx_ptr_setup(out);
    for j in 0..rows_per_warp {
        let _ = writeln!(
            out,
            "    add.u32 %r24, %r5, {j}; setp.lt.u32 %p_v{j}, %r24, %r11;\n\
             \x20   sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w{j}, %rd1, %rd10; add.u64 %rd_w{j}, %rd_w{j}, %rd11;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s{j}, %rd2, %rd10; add.u64 %rd_s{j}, %rd_s{j}, %rd11;"
        );
    }
    for i in 0..n_acc {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r26, 0;\n\
         \x20   @!%p_m1 bra L_{lbl}_GEN;\n\
         L_{lbl}_M1:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_{lbl}_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;"
    );
    emit_coop_load_x_row_to_sx(out, 0);
    out.push_str("    bar.sync 0;\n");
    emit_load_xh_from_sx(out, 0);
    out.push_str(
        "    shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..rows_per_warp {
        let acc = j * 8;
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_{lbl}_M1_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(out);
        emit_f16x2_dot16_accum(out, &format!("%fa{acc}"));
        let _ = writeln!(out, "L_{lbl}_M1_J{j}_SK:");
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_{lbl}_M1;\n\
         L_{lbl}_GEN:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_{lbl}_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{lbl}_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(out, r);
    }
    let _ = writeln!(
        out,
        "L_{lbl}_XLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;"
    );
    for j in 0..rows_per_warp {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_{lbl}_GN_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{lbl}_GN_J{j}_SK;");
            }
            emit_load_xh_from_sx(out, r);
            emit_f16x2_dot16_accum(out, &format!("%fa{}", j * 8 + r));
        }
        let _ = writeln!(out, "L_{lbl}_GN_J{j}_SK:");
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_{lbl}_GEN;\n\
         L_{lbl}_EPI:\n\
         \x20   setp.eq.u32 %p2, %r2, 0;"
    );
    for j in 0..rows_per_warp {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_{lbl}_EP_J{j}_SK;\n\
             \x20   add.u32 %r30, %r5, {j};"
        );
        for r in 0..8 {
            let acc = j * 8 + r;
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_{lbl}_EP_J{j}_SK;");
            }
            emit_warp_reduce_f32(out, &format!("%fa{acc}"));
            let _ = writeln!(
                out,
                "    @!%p2 bra L_{lbl}_EP_{j}_{r}_DN;\n\
                 \x20   mul.rn.f32 %fa{acc}, %fa{acc}, %fsc2;\n\
                 \x20   add.u32 %r31, %r6, {r};\n\
                 \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r30; add.u64 %rd17, %rd17, %rd18;\n\
                 \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd3, %rd17;\n\
                 \x20   @!%p_acc bra L_{lbl}_EP_{j}_{r}_ST;\n\
                 \x20   cvt.u64.u32 %rd19, %r31; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
                 \x20   ld.global.nc.f32 %fa_sc, [%rd19];\n\
                 \x20   ld.global.f32 %f_old, [%rd17];\n\
                 \x20   fma.rn.f32 %fa{acc}, %fa{acc}, %fa_sc, %f_old;\n\
                 L_{lbl}_EP_{j}_{r}_ST:\n\
                 \x20   st.global.f32 [%rd17], %fa{acc};\n\
                 L_{lbl}_EP_{j}_{r}_DN:"
            );
        }
        let _ = writeln!(out, "L_{lbl}_EP_J{j}_SK:");
    }
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// Raw PTX containing kernels 1..10 (portable sm_80+ AND native Blackwell hw FP4/FP8 converts).
fn build_raw_portable_ptx() -> String {
    let mut out = String::with_capacity(96_000);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // 1. sm120_nvfp4_coop_bn16_bm8_f32
    emit_coop_nvfp4_gemm_kernel(&mut out, "sm120_nvfp4_coop_bn16_bm8_f32", 4, "C16");

    // 2. sm120_nvfp4_coop_bn8_bm8_f32
    emit_coop_nvfp4_gemm_kernel(&mut out, "sm120_nvfp4_coop_bn8_bm8_f32", 2, "C8");

    // 3. sm120_nvfp4_coop_multi3_bn16_bm8_f32 (0-ULP identical to #1, fuses 2 or 3 NVFP4 matrices!)
    out.push_str(
        "// ============================================================================\n\
         // 3. sm120_nvfp4_coop_multi3_bn16_bm8_f32\n\
         //    Grid: (n0/16 + n1/16 + n2/16, ceil(M/8), 1), Block: 128, K % 512 == 0.\n\
         //    n0, n1, n2 must be multiples of 16 (n2 may be 0). 0-ULP identical to #1!\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_coop_multi3_bn16_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_x[2048];\n\
             .reg .pred %p<12>, %p_m1, %p_v<4>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<38>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<20>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_w<4>, %rd_s<4>, %rd_x0, %rd_xstep, %rd_xcur;\n\
             .reg .f32  %fa<32>, %fx<4>, %ft0, %ft1, %fws, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r32, %ctaid.x; shl.b32 %r32, %r32, 4;\n\
             ld.param.u32 %r33, [p_n0];\n\
             ld.param.u32 %r34, [p_n1];\n\
             ld.param.u32 %r35, [p_n2];\n\
             setp.lt.u32 %p0, %r32, %r33; @%p0 bra L_M3_SEL0;\n\
             sub.u32 %r32, %r32, %r33;\n\
             setp.lt.u32 %p0, %r32, %r34; @%p0 bra L_M3_SEL1;\n\
             sub.u32 %r32, %r32, %r34;\n\
             setp.ge.u32 %p0, %r32, %r35; @%p0 bra L_M3_EXIT;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; mov.u32 %r11, %r35;\n\
             bra L_M3_GO;\n\
         L_M3_SEL1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; mov.u32 %r11, %r34;\n\
             bra L_M3_GO;\n\
         L_M3_SEL0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; mov.u32 %r11, %r33;\n\
         L_M3_GO:\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shl.b32 %r7, %r1, 2; add.u32 %r5, %r32, %r7;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    emit_sx_ptr_setup(&mut out);
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r24, %r5, {j}; setp.lt.u32 %p_v{j}, %r24, %r11;\n\
             \x20   sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w{j}, %rd1, %rd10; add.u64 %rd_w{j}, %rd_w{j}, %rd11;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s{j}, %rd2, %rd10; add.u64 %rd_s{j}, %rd_s{j}, %rd11;"
        );
    }
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r26, 0;\n\
         \x20   @!%p_m1 bra L_M3_GEN;\n\
         L_M3_M1:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_M3_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    emit_coop_load_x_row_to_sx(&mut out, 0);
    out.push_str("    bar.sync 0;\n");
    emit_load_xh_from_sx(&mut out, 0);
    out.push_str(
        "    shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..4usize {
        let acc = j * 8;
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_M3_M1_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{acc}"));
        let _ = writeln!(out, "L_M3_M1_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_M3_M1;\n\
         L_M3_GEN:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_M3_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_M3_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_M3_XLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_M3_GN_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_M3_GN_J{j}_SK;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fa{}", j * 8 + r));
        }
        let _ = writeln!(out, "L_M3_GN_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_M3_GEN;\n\
         L_M3_EPI:\n\
         \x20   setp.eq.u32 %p2, %r2, 0;\n",
    );
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_M3_EP_J{j}_SK;\n\
             \x20   add.u32 %r30, %r5, {j};"
        );
        for r in 0..8 {
            let acc = j * 8 + r;
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_M3_EP_J{j}_SK;");
            }
            emit_warp_reduce_f32(&mut out, &format!("%fa{acc}"));
            let _ = writeln!(
                out,
                "    @!%p2 bra L_M3_EP_{j}_{r}_DN;\n\
                 \x20   mul.rn.f32 %fa{acc}, %fa{acc}, %fsc2;\n\
                 \x20   add.u32 %r31, %r6, {r};\n\
                 \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r30; add.u64 %rd17, %rd17, %rd18;\n\
                 \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd3, %rd17;\n\
                 \x20   st.global.f32 [%rd17], %fa{acc};\n\
                 L_M3_EP_{j}_{r}_DN:"
            );
        }
        let _ = writeln!(out, "L_M3_EP_J{j}_SK:");
    }
    out.push_str("L_M3_EXIT:\n    ret;\n}\n\n");

    // 4. sm120_nvfp4_coop_swiglu_gu_bn8_bm8_f32
    //    Grid: (ceil(I/8), ceil(M/8), 1), Block: 128 (4 warps x (2 Gate + 2 Up) = 16 rows/s_x)
    out.push_str(
        "// ============================================================================\n\
         // 4. sm120_nvfp4_coop_swiglu_gu_bn8_bm8_f32\n\
         //    Grid: (ceil(I/8), ceil(M/8), 1), Block: 128, K % 512 == 0.\n\
         //    16 weight rows (8 Gate + 8 Up) share ONE 8 KiB coop s_x load! 0-ULP M=1..64.\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_coop_swiglu_gu_bn8_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_x[2048];\n\
             .reg .pred %p<12>, %p_m1, %p_v<2>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<36>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<22>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>, %rd_x0, %rd_xstep, %rd_xcur;\n\
             .reg .f32  %fg<16>, %fu<16>, %fx<4>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd3, [p_wu]; ld.param.u64 %rd4, [p_su]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd5, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_CSW_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             shl.b32 %r7, %r1, 1; add.u32 %r5, %r5, %r7;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n\
             mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2;\n\
             cvt.u64.u32 %rd11, %r18; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    emit_sx_ptr_setup(&mut out);
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    add.u32 %r24, %r5, {j}; setp.lt.u32 %p_v{j}, %r24, %r11;\n\
             \x20   sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             \x20   add.u64 %rd_wg{j}, %rd1, %rd10; add.u64 %rd_wu{j}, %rd3, %rd10;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2; add.u64 %rd10, %rd10, %rd11;\n\
             \x20   add.u64 %rd_sg{j}, %rd2, %rd10; add.u64 %rd_su{j}, %rd4, %rd10;"
        );
    }
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r26, 0;\n\
         \x20   @!%p_m1 bra L_CSW_GEN;\n\
         L_CSW_M1:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_CSW_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    emit_coop_load_x_row_to_sx(&mut out, 0);
    out.push_str("    bar.sync 0;\n");
    emit_load_xh_from_sx(&mut out, 0);
    out.push_str(
        "    shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..2usize {
        let acc = j * 8;
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_CSW_M1_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_wg{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_sg{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fg{acc}"));
        let _ = writeln!(
            out,
            "    add.u64 %rd15, %rd_wu{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_su{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fu{acc}"));
        let _ = writeln!(out, "L_CSW_M1_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_CSW_M1;\n\
         L_CSW_GEN:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_CSW_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd_x0, %rd12;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW_XLD_DN;");
            out.push_str("    add.u64 %rd_xcur, %rd_xcur, %rd_xstep;\n");
        }
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_CSW_XLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_CSW_GN_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_wg{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_sg{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW_GN_J{j}_UP;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fg{}", j * 8 + r));
        }
        let _ = writeln!(
            out,
            "L_CSW_GN_J{j}_UP:\n\
             \x20   add.u64 %rd15, %rd_wu{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_su{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW_GN_J{j}_SK;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fu{}", j * 8 + r));
        }
        let _ = writeln!(out, "L_CSW_GN_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_CSW_GEN;\n\
         L_CSW_EPI:\n\
         \x20   setp.eq.u32 %p2, %r2, 0;\n",
    );
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_CSW_EP_J{j}_SK;\n\
             \x20   add.u32 %r30, %r5, {j};"
        );
        for r in 0..8 {
            let acc = j * 8 + r;
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_CSW_EP_J{j}_SK;");
            }
            emit_warp_reduce_f32(&mut out, &format!("%fg{acc}"));
            emit_warp_reduce_f32(&mut out, &format!("%fu{acc}"));
            let _ = writeln!(
                out,
                "    @!%p2 bra L_CSW_EP_{j}_{r}_DN;\n\
                 \x20   mul.rn.f32 %fg{acc}, %fg{acc}, %fs2g;\n\
                 \x20   mul.rn.f32 %fu{acc}, %fu{acc}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft0, %fg{acc}, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
                 \x20   mul.rn.f32 %fg{acc}, %fg{acc}, %ft0; mul.rn.f32 %fg{acc}, %fg{acc}, %fu{acc};\n\
                 \x20   add.u32 %r31, %r6, {r};\n\
                 \x20   mul.wide.u32 %rd17, %r31, %r11; cvt.u64.u32 %rd18, %r30; add.u64 %rd17, %rd17, %rd18;\n\
                 \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17;\n\
                 \x20   st.global.f32 [%rd17], %fg{acc};\n\
                 L_CSW_EP_{j}_{r}_DN:"
            );
        }
        let _ = writeln!(out, "L_CSW_EP_J{j}_SK:");
    }
    out.push_str("L_CSW_EXIT:\n    ret;\n}\n\n");

    // 5. sm120_nvfp4_moe_ptrtbl_coop_gu_f32
    //    Dual-mode (slab when p_ptrs == 0, else p_ptrs[eid]) coop 8KiB s_x MoE GU+SwiGLU!
    //    Grid: (ceil(I/8), min(m*8, 256), 1), Block: 128, H % 512 == 0. 0-ULP placement & M=1..64!
    out.push_str(
        "// ============================================================================\n\
         // 5. sm120_nvfp4_moe_ptrtbl_coop_gu_f32\n\
         //    Grid: (ceil(I/8), min(m*8, 256), 1), Block: 128, H % 512 == 0.\n\
         //    Dual-mode (p_slab / p_ptrs), 0-ULP placement & M=1..64 batch-invariant.\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_coop_gu_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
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
             .shared .align 16 .u32 s_x[2048];\n\
             .shared .align 4  .u32 s_pair[8];\n\
             .reg .pred %p<12>, %p_m1, %p_v<2>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<40>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_wg<2>, %rd_sg<2>, %rd_wu<2>, %rd_su<2>, %rd_xcur, %rd_bp;\n\
             .reg .f32  %fg<16>, %fu<16>, %fx<4>, %ft0, %ft1, %fws, %fs2g, %fs2u;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_act_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r30, [p_off_gw]; ld.param.u32 %r31, [p_off_gs];\n\
             ld.param.u32 %r32, [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MCGU_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MCGU_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MCGU_PTR;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MCGU_BOK;\n\
         L_MCGU_PTR:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MCGU_EXIT;\n\
         L_MCGU_BOK:\n\
             mul.lo.u32 %r36, %r35, 3; cvt.u64.u32 %rd9, %r36; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fs2g, [%rd9 + 0]; ld.global.nc.f32 %fs2u, [%rd9 + 4];\n\
             mul.wide.u32 %rd_bp, %r35, %r34; shl.b64 %rd_bp, %rd_bp, 2; add.u64 %rd_bp, %rd3, %rd_bp;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; shl.b32 %r7, %r1, 1; add.u32 %r5, %r5, %r7;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n",
    );
    emit_sx_ptr_setup(&mut out);
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    add.u32 %r24, %r5, {j}; setp.lt.u32 %p_v{j}, %r24, %r11;\n\
             \x20   sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             \x20   cvt.u64.u32 %rd12, %r30; add.u64 %rd_wg{j}, %rd8, %rd12; add.u64 %rd_wg{j}, %rd_wg{j}, %rd10;\n\
             \x20   cvt.u64.u32 %rd12, %r32; add.u64 %rd_wu{j}, %rd8, %rd12; add.u64 %rd_wu{j}, %rd_wu{j}, %rd10;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd10, %rd10, %rd11;\n\
             \x20   cvt.u64.u32 %rd12, %r31; add.u64 %rd_sg{j}, %rd8, %rd12; add.u64 %rd_sg{j}, %rd_sg{j}, %rd10;\n\
             \x20   cvt.u64.u32 %rd12, %r33; add.u64 %rd_su{j}, %rd8, %rd12; add.u64 %rd_su{j}, %rd_su{j}, %rd10;"
        );
    }
    out.push_str(
        "    mov.u32 %r6, 0;\n\
         L_MCGU_TILE:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MCGU_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_MCGU_P_DN;\n\
             add.u32 %r24, %r6, %r0; cvt.u64.u32 %rd10, %r24; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_bp, %rd10;\n\
             ld.global.nc.u32 %r25, [%rd10];\n\
             mov.u64 %rd11, s_pair; cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             st.shared.u32 [%rd11], %r25;\n\
         L_MCGU_P_DN:\n\
             bar.sync 0;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r26, 0;\n\
         \x20   @!%p_m1 bra L_MCGU_GEN;\n\
         \x20   ld.shared.u32 %r37, [s_pair + 0]; shr.u32 %r37, %r37, 3;\n\
         \x20   mul.wide.u32 %rd22, %r37, %r12; shl.b64 %rd22, %rd22, 2;\n\
         \x20   cvt.u64.u32 %rd11, %r18; add.u64 %rd22, %rd0, %rd22; add.u64 %rd22, %rd22, %rd11;\n\
         L_MCGU_M1:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_MCGU_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd22, %rd12;\n",
    );
    emit_coop_load_x_row_to_sx(&mut out, 0);
    out.push_str("    bar.sync 0;\n");
    emit_load_xh_from_sx(&mut out, 0);
    out.push_str(
        "    shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..2usize {
        let acc = j * 8;
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCGU_M1_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_wg{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_sg{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fg{acc}"));
        let _ = writeln!(
            out,
            "    add.u64 %rd15, %rd_wu{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_su{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fu{acc}"));
        let _ = writeln!(out, "L_MCGU_M1_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_MCGU_M1;\n\
         L_MCGU_GEN:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_MCGU_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; add.u32 %r27, %r27, %r18; cvt.u64.u32 %rd22, %r27;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCGU_XLD_DN;");
        }
        let po = r * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r37, [s_pair + {po}]; shr.u32 %r37, %r37, 3;\n\
             \x20   mul.wide.u32 %rd_xcur, %r37, %r12; shl.b64 %rd_xcur, %rd_xcur, 2;\n\
             \x20   add.u64 %rd_xcur, %rd0, %rd_xcur; add.u64 %rd_xcur, %rd_xcur, %rd22;"
        );
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_MCGU_XLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCGU_GN_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_wg{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_sg{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCGU_GN_J{j}_UP;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fg{}", j * 8 + r));
        }
        let _ = writeln!(
            out,
            "L_MCGU_GN_J{j}_UP:\n\
             \x20   add.u64 %rd15, %rd_wu{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_su{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCGU_GN_J{j}_SK;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fu{}", j * 8 + r));
        }
        let _ = writeln!(out, "L_MCGU_GN_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_MCGU_GEN;\n\
         L_MCGU_EPI:\n\
         \x20   setp.eq.u32 %p2, %r2, 0;\n",
    );
    for j in 0..2usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCGU_EP_J{j}_SK;\n\
             \x20   add.u32 %r38, %r5, {j};"
        );
        for r in 0..8 {
            let acc = j * 8 + r;
            let po = r * 4;
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCGU_EP_J{j}_SK;");
            }
            emit_warp_reduce_f32(&mut out, &format!("%fg{acc}"));
            emit_warp_reduce_f32(&mut out, &format!("%fu{acc}"));
            let _ = writeln!(
                out,
                "    @!%p2 bra L_MCGU_EP_{j}_{r}_DN;\n\
                 \x20   mul.rn.f32 %fg{acc}, %fg{acc}, %fs2g;\n\
                 \x20   mul.rn.f32 %fu{acc}, %fu{acc}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft0, %fg{acc}, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
                 \x20   mul.rn.f32 %fg{acc}, %fg{acc}, %ft0; mul.rn.f32 %fg{acc}, %fg{acc}, %fu{acc};\n\
                 \x20   ld.shared.u32 %r39, [s_pair + {po}];\n\
                 \x20   mul.wide.u32 %rd17, %r39, %r11; cvt.u64.u32 %rd18, %r38; add.u64 %rd17, %rd17, %rd18;\n\
                 \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17;\n\
                 \x20   st.global.f32 [%rd17], %fg{acc};\n\
                 L_MCGU_EP_{j}_{r}_DN:"
            );
        }
        let _ = writeln!(out, "L_MCGU_EP_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r6, %r6, 8; bra L_MCGU_TILE;\n\
         L_MCGU_EXIT:\n\
         \x20   ret;\n\
         }\n\n",
    );

    // 6. sm120_nvfp4_moe_ptrtbl_coop_down_f32
    //    Dual-mode (slab OR ptrtbl) coop 8KiB s_x MoE Down+Weight+Scatter!
    //    Grid: (ceil(H/16), min(m*8, 256), 1), Block: 128, I % 512 == 0.
    //    For Qwen4 (I=512), literally 1 K-step! 0-ULP placement & M=1..64!
    out.push_str(
        "// ============================================================================\n\
         // 6. sm120_nvfp4_moe_ptrtbl_coop_down_f32\n\
         //    Grid: (ceil(H/16), min(m*8, 256), 1), Block: 128, I % 512 == 0.\n\
         //    Dual-mode (p_slab / p_ptrs), 0-ULP placement & M=1..64 batch-invariant.\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_coop_down_f32(\n\
             .param .u64 p_act,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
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
             .shared .align 16 .u32 s_x[2048];\n\
             .shared .align 4  .u32 s_pair[8];\n\
             .shared .align 4  .f32 s_wt[8];\n\
             .reg .pred %p<12>, %p_m1, %p_v<4>;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<40>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sxb, %rd_sx_st, %rd_sx<4>, %rd_w<4>, %rd_s<4>, %rd_xcur, %rd_bp, %rd_bw;\n\
             .reg .f32  %fa<32>, %fx<4>, %ft0, %ft1, %fws, %fsc2, %fwt;\n\
             ld.param.u64 %rd0, [p_act];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd21, [p_bucket_wts];\n\
             ld.param.u64 %rd4, [p_bucket_cnt];\n\
             ld.param.u64 %rd5, [p_tmp_out];\n\
             ld.param.u64 %rd6, [p_stride];\n\
             ld.param.u32 %r30, [p_off_dw]; ld.param.u32 %r31, [p_off_ds];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MCDN_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MCDN_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MCDN_PTR;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd6; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MCDN_BOK;\n\
         L_MCDN_PTR:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MCDN_EXIT;\n\
         L_MCDN_BOK:\n\
             mul.lo.u32 %r36, %r35, 3; cvt.u64.u32 %rd9, %r36; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mul.wide.u32 %rd10, %r35, %r34; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd_bp, %rd3, %rd10; add.u64 %rd_bw, %rd21, %rd10;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; shl.b32 %r7, %r1, 2; add.u32 %r5, %r5, %r7;\n\
             shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
             shl.b32 %r17, %r2, 3; shl.b32 %r18, %r0, 4;\n",
    );
    emit_sx_ptr_setup(&mut out);
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    add.u32 %r24, %r5, {j}; setp.lt.u32 %p_v{j}, %r24, %r11;\n\
             \x20   sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd10, %rd10, %rd11;\n\
             \x20   cvt.u64.u32 %rd12, %r30; add.u64 %rd_w{j}, %rd8, %rd12; add.u64 %rd_w{j}, %rd_w{j}, %rd10;\n\
             \x20   mul.wide.u32 %rd10, %r24, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd10, %rd10, %rd11;\n\
             \x20   cvt.u64.u32 %rd12, %r31; add.u64 %rd_s{j}, %rd8, %rd12; add.u64 %rd_s{j}, %rd_s{j}, %rd10;"
        );
    }
    out.push_str(
        "    mov.u32 %r6, 0;\n\
         L_MCDN_TILE:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MCDN_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             setp.lt.u32 %p0, %r0, %r13;\n\
             @!%p0 bra L_MCDN_P_DN;\n\
             add.u32 %r24, %r6, %r0; cvt.u64.u32 %rd10, %r24; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd_bp, %rd10; ld.global.nc.u32 %r25, [%rd11];\n\
             add.u64 %rd11, %rd_bw, %rd10; ld.global.nc.f32 %fwt, [%rd11];\n\
             cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2;\n\
             mov.u64 %rd11, s_pair; add.u64 %rd11, %rd11, %rd12; st.shared.u32 [%rd11], %r25;\n\
             mov.u64 %rd11, s_wt;   add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %fwt;\n\
         L_MCDN_P_DN:\n\
             bar.sync 0;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   mov.u32 %r26, 0;\n\
         \x20   @!%p_m1 bra L_MCDN_GEN;\n\
         \x20   ld.shared.u32 %r37, [s_pair + 0];\n\
         \x20   mul.wide.u32 %rd22, %r37, %r12; shl.b64 %rd22, %rd22, 2;\n\
         \x20   cvt.u64.u32 %rd11, %r18; add.u64 %rd22, %rd0, %rd22; add.u64 %rd22, %rd22, %rd11;\n\
         L_MCDN_M1:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_MCDN_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; cvt.u64.u32 %rd12, %r27; add.u64 %rd_xcur, %rd22, %rd12;\n",
    );
    emit_coop_load_x_row_to_sx(&mut out, 0);
    out.push_str("    bar.sync 0;\n");
    emit_load_xh_from_sx(&mut out, 0);
    out.push_str(
        "    shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..4usize {
        let acc = j * 8;
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCDN_M1_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{acc}"));
        let _ = writeln!(out, "L_MCDN_M1_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_MCDN_M1;\n\
         L_MCDN_GEN:\n\
         \x20   setp.ge.u32 %p0, %r26, %r14; @%p0 bra L_MCDN_EPI;\n\
         \x20   shl.b32 %r27, %r26, 11; add.u32 %r27, %r27, %r18; cvt.u64.u32 %rd22, %r27;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCDN_XLD_DN;");
        }
        let po = r * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r37, [s_pair + {po}];\n\
             \x20   mul.wide.u32 %rd_xcur, %r37, %r12; shl.b64 %rd_xcur, %rd_xcur, 2;\n\
             \x20   add.u64 %rd_xcur, %rd0, %rd_xcur; add.u64 %rd_xcur, %rd_xcur, %rd22;"
        );
        emit_coop_load_x_row_to_sx(&mut out, r);
    }
    out.push_str(
        "L_MCDN_XLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r26, 8; cvt.u64.u32 %rd13, %r28;\n\
         \x20   shl.b32 %r29, %r26, 5; cvt.u64.u32 %rd14, %r29;\n",
    );
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCDN_GN_J{j}_SK;\n\
             \x20   add.u64 %rd15, %rd_w{j}, %rd13; ld.global.nc.v2.u32 {{%rw0, %rw1}}, [%rd15];\n\
             \x20   add.u64 %rd16, %rd_s{j}, %rd14; ld.global.nc.u8 %rs, [%rd16];"
        );
        emit_unpack_nvfp4x16(&mut out);
        for r in 0..8 {
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCDN_GN_J{j}_SK;");
            }
            emit_load_xh_from_sx(&mut out, r);
            emit_f16x2_dot16_accum(&mut out, &format!("%fa{}", j * 8 + r));
        }
        let _ = writeln!(out, "L_MCDN_GN_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r26, %r26, 1; bra L_MCDN_GEN;\n\
         L_MCDN_EPI:\n\
         \x20   setp.eq.u32 %p2, %r2, 0;\n",
    );
    for j in 0..4usize {
        let _ = writeln!(
            out,
            "    @!%p_v{j} bra L_MCDN_EP_J{j}_SK;\n\
             \x20   add.u32 %r38, %r5, {j};"
        );
        for r in 0..8 {
            let acc = j * 8 + r;
            let po = r * 4;
            if r > 0 {
                let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_MCDN_EP_J{j}_SK;");
            }
            emit_warp_reduce_f32(&mut out, &format!("%fa{acc}"));
            let _ = writeln!(
                out,
                "    @!%p2 bra L_MCDN_EP_{j}_{r}_DN;\n\
                 \x20   ld.shared.f32 %fwt, [s_wt + {po}];\n\
                 \x20   mul.rn.f32 %fa{acc}, %fa{acc}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{acc}, %fa{acc}, %fwt;\n\
                 \x20   ld.shared.u32 %r39, [s_pair + {po}];\n\
                 \x20   mul.wide.u32 %rd17, %r39, %r11; cvt.u64.u32 %rd18, %r38; add.u64 %rd17, %rd17, %rd18;\n\
                 \x20   shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17;\n\
                 \x20   st.global.f32 [%rd17], %fa{acc};\n\
                 L_MCDN_EP_{j}_{r}_DN:"
            );
        }
        let _ = writeln!(out, "L_MCDN_EP_J{j}_SK:");
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r6, %r6, 8; bra L_MCDN_TILE;\n\
         L_MCDN_EXIT:\n\
         \x20   ret;\n\
         }\n\n",
    );

    // 7. sm120_nvfp4_hc_down_inj_post_bm8_f32
    //    Replaces slow scalar q4_nvfp4_g16_smalln_m8_f32!
    //    Grid: (N + N_inj, ceil(M/8), 1), Block: 128 (4 warps = SK=4), K % 512 == 0.
    //    0-ULP M=1..64 in 1 single launch!
    out.push_str(
        "// ============================================================================\n\
         // 7. sm120_nvfp4_hc_down_inj_post_bm8_f32\n\
         //    Grid: (N + N_inj, ceil(M/8), 1), Block: 128 (SK=4), K % 512 == 0.\n\
         //    Coalesced v2.u32 NVFP4 hc.down (+SiLU) & coalesced v4.u32 BF16 hc.inject (+2*sig).\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_hc_down_inj_post_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .f32 p_inv_hc\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_red[32];\n\
             .reg .pred %p<12>, %p_inj, %p_m1;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<36>, %rw<4>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_w, %rd_s, %rd_x0, %rd_xstep;\n\
             .reg .f32  %fa<8>, %fx<8>, %fw<8>, %ft0, %ft1, %fws, %fsc2, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd5, [p_out_inj];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             cvt.u64.u32 %rd_xstep, %r12; shl.b64 %rd_xstep, %rd_xstep, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fa{r}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p_m1, %r13, 1;\n\
         \x20   @%p_inj bra L_HCD_INJ;\n\
         \x20   // Branch A: NVFP4 hc.down (K % 512 == 0, 4 warps = SK=4, 16 elems/lane)\n\
         \x20   shr.u32 %r14, %r12, 9; shr.u32 %r15, %r12, 1; shr.u32 %r16, %r12, 4;\n\
         \x20   shl.b32 %r17, %r2, 3; shl.b32 %r19, %r2, 6;\n\
         \x20   mul.wide.u32 %rd10, %r5, %r15; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
         \x20   mul.wide.u32 %rd10, %r5, %r16; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
         \x20   mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
         \x20   mov.u32 %r20, %r1;\n\
         \x20   @!%p_m1 bra L_HCD_NV_GEN;\n\
         L_HCD_NV_M1:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD_RED;\n\
         \x20   shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
         \x20   add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
         \x20   add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n\
         \x20   add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    out.push_str(
        "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 +  0];\n\
         \x20   ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 16];\n\
         \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
         \x20   cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n\
         \x20   ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 + 32];\n\
         \x20   ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 48];\n\
         \x20   cvt.rn.f16x2.f32 %xh4, %fx1, %fx0; cvt.rn.f16x2.f32 %xh5, %fx3, %fx2;\n\
         \x20   cvt.rn.f16x2.f32 %xh6, %fx5, %fx4; cvt.rn.f16x2.f32 %xh7, %fx7, %fx6;\n",
    );
    emit_f16x2_dot16_accum(&mut out, "%fa0");
    out.push_str(
        "    add.u32 %r20, %r20, 4; bra L_HCD_NV_M1;\n\
         L_HCD_NV_GEN:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD_RED;\n\
         \x20   shl.b32 %r21, %r20, 8;  cvt.u64.u32 %rd15, %r21;\n\
         \x20   shl.b32 %r22, %r20, 5;  cvt.u64.u32 %rd16, %r22;\n\
         \x20   shl.b32 %r23, %r20, 11; cvt.u64.u32 %rd17, %r23;\n\
         \x20   add.u64 %rd18, %rd_w, %rd15; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18];\n\
         \x20   add.u64 %rd19, %rd_s, %rd16; ld.global.nc.u8 %rs, [%rd19];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    out.push_str("    add.u64 %rd20, %rd_x0, %rd17;\n");
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD_NV_NEXT;");
            out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
        }
        out.push_str(
            "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 +  0];\n\
             \x20   ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 16];\n\
             \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0; cvt.rn.f16x2.f32 %xh1, %fx3, %fx2;\n\
             \x20   cvt.rn.f16x2.f32 %xh2, %fx5, %fx4; cvt.rn.f16x2.f32 %xh3, %fx7, %fx6;\n\
             \x20   ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd20 + 32];\n\
             \x20   ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd20 + 48];\n\
             \x20   cvt.rn.f16x2.f32 %xh4, %fx1, %fx0; cvt.rn.f16x2.f32 %xh5, %fx3, %fx2;\n\
             \x20   cvt.rn.f16x2.f32 %xh6, %fx5, %fx4; cvt.rn.f16x2.f32 %xh7, %fx7, %fx6;\n",
        );
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{r}"));
    }
    out.push_str(
        "L_HCD_NV_NEXT:\n\
         \x20   add.u32 %r20, %r20, 4; bra L_HCD_NV_GEN;\n\
         L_HCD_INJ:\n\
         \x20   // Branch B: BF16 hc.inject (K % 512 == 0, 4 warps = SK=4, 8 bf16/lane per iter)\n\
         \x20   sub.u32 %r24, %r5, %r11;\n\
         \x20   mul.wide.u32 %rd10, %r24, %r12; shl.b64 %rd10, %rd10, 1; add.u64 %rd_w, %rd4, %rd10;\n\
         \x20   shl.b32 %r17, %r2, 4; cvt.u64.u32 %rd11, %r17; add.u64 %rd_w, %rd_w, %rd11;\n\
         \x20   shl.b32 %r19, %r2, 5;\n\
         \x20   mul.wide.u32 %rd10, %r6, %r12; shl.b64 %rd10, %rd10, 2; cvt.u64.u32 %rd11, %r19; add.u64 %rd_x0, %rd0, %rd10; add.u64 %rd_x0, %rd_x0, %rd11;\n\
         \x20   shr.u32 %r14, %r12, 8;\n\
         \x20   mov.u32 %r20, %r1;\n\
         L_HCD_BF_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r20, %r14; @%p0 bra L_HCD_RED;\n\
         \x20   shl.b32 %r21, %r20, 9;  cvt.u64.u32 %rd15, %r21; add.u64 %rd18, %rd_w, %rd15;\n\
         \x20   ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd18];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xffff0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xffff0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xffff0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xffff0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b32 %r23, %r20, 10; cvt.u64.u32 %rd17, %r23; add.u64 %rd20, %rd_x0, %rd17;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD_BF_NEXT;");
            out.push_str("    add.u64 %rd20, %rd20, %rd_xstep;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 16];\n\
             \x20   fma.rn.f32 %fa{r}, %fw0, %fx0, %fa{r}; fma.rn.f32 %fa{r}, %fw1, %fx1, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw2, %fx2, %fa{r}; fma.rn.f32 %fa{r}, %fw3, %fx3, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw4, %fx4, %fa{r}; fma.rn.f32 %fa{r}, %fw5, %fx5, %fa{r};\n\
             \x20   fma.rn.f32 %fa{r}, %fw6, %fx6, %fa{r}; fma.rn.f32 %fa{r}, %fw7, %fx7, %fa{r};"
        );
    }
    out.push_str(
        "L_HCD_BF_NEXT:\n\
         \x20   add.u32 %r20, %r20, 4; bra L_HCD_BF_LOOP;\n\
         L_HCD_RED:\n\
         \x20   mov.u64 %rd20, s_red; setp.eq.u32 %p2, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCD_RSYNC;");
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
        "L_HCD_RSYNC:\n\
         \x20   bar.sync 0;\n\
         \x20   setp.ge.u32 %p3, %r0, %r13; @%p3 bra L_HCD_EXIT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd22, %r26; add.u64 %rd22, %rd20, %rd22;\n\
         \x20   ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   add.u32 %r24, %r6, %r0;\n\
         \x20   @%p_inj bra L_HCD_WR_INJ;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %fsc2;\n\
         \x20   setp.gt.f32 %p4, %finv, 0.0; @!%p4 bra L_HCD_ST_D;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %finv;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
         \x20   mul.rn.f32 %fx0, %fx0, %ft0;\n\
         L_HCD_ST_D:\n\
         \x20   mul.wide.u32 %rd23, %r24, %r11; cvt.u64.u32 %rd24, %r5; add.u64 %rd23, %rd23, %rd24;\n\
         \x20   shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd3, %rd23;\n\
         \x20   st.global.f32 [%rd23], %fx0; ret;\n\
         L_HCD_WR_INJ:\n\
         \x20   mul.rn.f32 %fx0, %fx0, %finv;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
         \x20   add.rn.f32 %fx0, %ft0, %ft0;\n\
         \x20   sub.u32 %r25, %r5, %r11; shl.b32 %r26, %r24, 2; add.u32 %r26, %r26, %r25;\n\
         \x20   cvt.u64.u32 %rd23, %r26; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;\n\
         \x20   st.global.f32 [%rd23], %fx0;\n\
         L_HCD_EXIT:\n\
         \x20   ret;\n\
         }\n\n",
    );

    // 8. sm120_nvfp4_hc_up_gate_mix_bm8_f32
    //    Zero-K-loop half-warp coalesced v2.u32 NVFP4 hc.up (lr=256) + sigmoid + mean_c(g * xn)!
    //    Grid: (ceil(H/8), ceil(M/8), 1), Block: 128 (8 half-warps x 16 threads = 1 scale-group/thread!).
    out.push_str(
        "// ============================================================================\n\
         // 8. sm120_nvfp4_hc_up_gate_mix_bm8_f32\n\
         //    Grid: (ceil(H/8), ceil(M/8), 1), Block: 128 (8 half-warps -> 8 H-cols/CTA).\n\
         //    lr == 256 -> 16 threads/col x 16 elems/thread = 0 K-loop, 128B coalesced/hw!\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_hc_up_gate_mix_bm8_f32(\n\
             .param .u64 p_d,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_dh[1024];\n\
             .reg .pred %p<12>, %p_hl0, %p_v;\n\
             .reg .b16  %he0, %hs<2>;\n\
             .reg .b32  %wf<8>, %xh<8>, %hp<2>;\n\
             .reg .u32  %r<32>, %rw<2>, %rw_hi, %rs, %rt<3>;\n\
             .reg .u64  %rd<24>, %rd_d0, %rd_sd, %rd_w, %rd_s, %rd_xn, %rd_xn_m;\n\
             .reg .f32  %fa<8>, %fm<8>, %fx<8>, %ft0, %ft1, %fws, %fsc2, %fg, %fxv, %finv;\n\
             ld.param.u64 %rd0, [p_d];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU_EXIT;\n\
             sub.u32 %r13, %r10, %r6; min.u32 %r13, %r13, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             // Cooperative load d[0..take, 0..256] (f32 -> f16x2) into s_dh[8 rows x 128 u32] (4 KiB!)\n\
             // 128 threads x 2 f32s = 256 elems/row (8 bytes/thread -> ld.global.nc.v2.f32)\n\
             shl.b32 %r14, %r6, 8; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd_d0, %r14; shl.b64 %rd_d0, %rd_d0, 2; add.u64 %rd_d0, %rd0, %rd_d0;\n\
             mov.u64 %rd_sd, s_dh; cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd_sd, %rd_sd, %rd10;\n",
    );
    for r in 0..8 {
        let so = r * 512;
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU_DLD_DN;");
            out.push_str("    add.u64 %rd_d0, %rd_d0, 1024;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd_d0];\n\
             \x20   cvt.rn.f16x2.f32 %xh0, %fx1, %fx0;\n\
             \x20   st.shared.b32 [%rd_sd + {so}], %xh0;"
        );
    }
    out.push_str(
        "L_HCU_DLD_DN:\n\
         \x20   bar.sync 0;\n\
         \x20   // Half-warp mapping: hw = tid >> 4 (0..7), hl = tid & 15 (0..15 -> 16 elems = 8 u32 in s_dh!)\n\
         \x20   shr.u32 %r1, %r0, 4; and.b32 %r2, %r0, 15;\n\
         \x20   setp.eq.u32 %p_hl0, %r2, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r5, %r5, %r1;\n\
         \x20   setp.lt.u32 %p_v, %r5, %r11;\n\
         \x20   @!%p_v bra L_HCU_EXIT;\n\
         \x20   // s_dh read base for hl: hl * 8 * 4 = hl * 32 bytes\n\
         \x20   shl.b32 %r15, %r2, 5; mov.u64 %rd_sd, s_dh; cvt.u64.u32 %rd10, %r15; add.u64 %rd_sd, %rd_sd, %rd10;\n\
         \x20   mul.lo.u32 %r16, %r11, %r12; cvt.u64.u32 %rd_xn_m, %r16; shl.b64 %rd_xn_m, %rd_xn_m, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fm{r}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r9, 0;\n\
         L_HCU_C:\n\
         \x20   setp.ge.u32 %p0, %r9, %r12; @%p0 bra L_HCU_FIN;\n\
         \x20   // row = c * H + h_col; w_stride = 128 B, s_stride = 16 B\n\
         \x20   mul.lo.u32 %r17, %r9, %r11; add.u32 %r17, %r17, %r5;\n\
         \x20   shl.b32 %r18, %r2, 3;\n\
         \x20   cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 7; cvt.u64.u32 %rd11, %r18; add.u64 %rd_w, %rd1, %rd10; add.u64 %rd_w, %rd_w, %rd11;\n\
         \x20   cvt.u64.u32 %rd10, %r17; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd11, %r2;  add.u64 %rd_s, %rd2, %rd10; add.u64 %rd_s, %rd_s, %rd11;\n\
         \x20   ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd_w];\n\
         \x20   ld.global.nc.u8 %rs, [%rd_s];\n",
    );
    emit_unpack_nvfp4x16(&mut out);
    // Base pointer for xn[(m_base)*hc_c*H + c*H + h_col]
    out.push_str(
        "    mul.wide.u32 %rd_xn, %r6, %r16; cvt.u64.u32 %rd10, %r17; add.u64 %rd_xn, %rd_xn, %rd10;\n\
         \x20   shl.b64 %rd_xn, %rd_xn, 2; add.u64 %rd_xn, %rd3, %rd_xn;\n",
    );
    for r in 0..8 {
        let so = r * 512;
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU_CN;");
            out.push_str("    add.u64 %rd_xn, %rd_xn, %rd_xn_m;\n");
        }
        let _ = writeln!(
            out,
            "    ld.shared.v4.u32 {{%xh0, %xh1, %xh2, %xh3}}, [%rd_sd + {}];\n\
             \x20   ld.shared.v4.u32 {{%xh4, %xh5, %xh6, %xh7}}, [%rd_sd + {}];\n\
             \x20   mov.f32 %fa{r}, 0.0;",
            so,
            so + 16
        );
        emit_f16x2_dot16_accum(&mut out, &format!("%fa{r}"));
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{r}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 2, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{r}, 1, 0x1f, 0xffffffff; add.rn.f32 %fa{r}, %fa{r}, %ft0;\n\
             \x20   @%p_hl0 mul.rn.f32 %fg, %fa{r}, %fsc2;\n\
             \x20   @%p_hl0 mul.rn.f32 %fg, %fg, 0fBFB8AA3B; @%p_hl0 ex2.approx.f32 %fg, %fg; @%p_hl0 add.rn.f32 %fg, %fg, 1.0; @%p_hl0 rcp.rn.f32 %fg, %fg;\n\
             \x20   @%p_hl0 ld.global.nc.f32 %fxv, [%rd_xn]; @%p_hl0 fma.rn.f32 %fm{r}, %fg, %fxv, %fm{r};"
        );
    }
    out.push_str(
        "L_HCU_CN:\n\
         \x20   add.u32 %r9, %r9, 1; bra L_HCU_C;\n\
         L_HCU_FIN:\n\
         \x20   @!%p_hl0 bra L_HCU_EXIT;\n\
         \x20   cvt.rn.f32.u32 %finv, %r12; rcp.rn.f32 %finv, %finv;\n\
         \x20   cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;\n\
         \x20   mul.wide.u32 %rd13, %r6, %r11; cvt.u64.u32 %rd14, %r5; add.u64 %rd13, %rd13, %rd14;\n\
         \x20   shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p1, {r}, %r13; @!%p1 bra L_HCU_EXIT;");
            out.push_str("    add.u64 %rd13, %rd13, %rd12;\n");
        }
        let _ = writeln!(out, "    mul.rn.f32 %fm{r}, %fm{r}, %finv; st.global.f32 [%rd13], %fm{r};");
    }
    out.push_str("L_HCU_EXIT:\n    ret;\n}\n\n");

    // 9. sm120_q4_router_topk_bucket_m64_f32
    //    Canonical M=1..64 1-launch fused router_topk + moe_bucket!
    //    0-ULP identical to q4_router_topk_f32 + q4_moe_bucket_f32!
    //    Grid: (1, 1, 1), Block: (256, 1, 1).
    out.push_str(
        "// ============================================================================\n\
         // 9. sm120_q4_router_topk_bucket_m64_f32\n\
         //    Canonical M=1..64 1-launch fused softmax + top-8 + bucket + active list.\n\
         //    0-ULP bit-identical to q4_router_topk_f32 + q4_moe_bucket_f32!\n\
         //    Grid: (1, 1, 1), Block: (256, 1, 1). Also writes optional p_eids/p_weights if non-null.\n\
         // ============================================================================\n\
         .visible .entry sm120_q4_router_topk_bucket_m64_f32(\n\
             .param .u64 p_logits,\n\
             .param .u64 p_eids,\n\
             .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u32 p_M,\n\
             .param .u32 p_max_m,\n\
             .param .u32 p_norm_topk\n\
         )\n\
         {\n\
             .shared .align 4 .f32 s_val[256];\n\
             .shared .align 4 .f32 s_wmax[8];\n\
             .shared .align 4 .u32 s_widx[8];\n\
             .shared .align 4 .f32 s_topw[8];\n\
             .shared .align 4 .u32 s_tope[8];\n\
             .shared .align 4 .u32 s_act[264];\n\
             .reg .pred %p<8>;\n\
             .reg .u32 %r<24>;\n\
             .reg .u64 %rd<18>;\n\
             .reg .f32 %f<12>;\n\
             ld.param.u64 %rd0, [p_logits];\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u64 %rd1, [p_bucket_pairs];\n\
             ld.param.u64 %rd2, [p_bucket_wts];\n\
             ld.param.u64 %rd3, [p_bucket_cnt];\n\
             ld.param.u32 %r14, [p_M];\n\
             ld.param.u32 %r15, [p_max_m];\n\
             ld.param.u32 %r0, [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             mov.u64 %rd4, s_wmax; cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd4, %rd4, %rd5;\n\
             mov.u64 %rd6, s_val;  cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;\n\
             mul.wide.u32 %rd10, %r2, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10;\n\
             add.u64 %rd12, %rd2, %rd10;\n\
             mov.u32 %r16, 0;\n\
             mov.u32 %r1, 0;\n\
         L_RTB_TOK:\n\
             setp.ge.u32 %p1, %r1, %r14; @%p1 bra L_RTB_FIN;\n\
             shl.b32 %r5, %r1, 8; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n\
             ld.global.nc.f32 %f0, [%rd8];\n\
             mov.f32 %f1, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;\n\
             @%p0 st.shared.f32 [%rd4], %f1;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f1, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+8];  max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+12]; max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+16]; max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+20]; max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+24]; max.f32 %f1, %f1, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+28]; max.f32 %f1, %f1, %f2;\n\
             sub.f32 %f0, %f0, %f1; mul.f32 %f0, %f0, 0f3FB8AA3B; ex2.approx.f32 %f0, %f0;\n\
             mov.f32 %f3, %f0;\n\
             shfl.sync.bfly.b32 %f2, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;\n\
             bar.sync 0;\n\
             @%p0 st.shared.f32 [%rd4], %f3;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f3, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+8];  add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+12]; add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+16]; add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+20]; add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+24]; add.f32 %f3, %f3, %f2;\n\
             ld.shared.f32 %f2, [s_wmax+28]; add.f32 %f3, %f3, %f2;\n\
             div.rn.f32 %f0, %f0, %f3;\n\
             st.shared.f32 [%rd6], %f0;\n\
             bar.sync 0;\n\
             mov.u32 %r6, 0;\n\
         L_RTB_K:\n\
             setp.ge.u32 %p1, %r6, 8; @%p1 bra L_RTB_NORM;\n\
             ld.shared.f32 %f4, [%rd6]; mov.u32 %r7, %r2;\n\
             shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, 16, 0x1f, 0xffffffff;\n\
             setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;\n\
             shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  8, 0x1f, 0xffffffff;\n\
             setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;\n\
             shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  4, 0x1f, 0xffffffff;\n\
             setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;\n\
             shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  2, 0x1f, 0xffffffff;\n\
             setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;\n\
             shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  1, 0x1f, 0xffffffff;\n\
             setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;\n\
             mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd5;\n\
             @%p0 st.shared.f32 [%rd4], %f4;\n\
             @%p0 st.shared.u32 [%rd8], %r7;\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r2, 0; @%p5 bra L_RTB_KN;\n\
             ld.shared.f32 %f6, [s_wmax]; ld.shared.u32 %r9, [s_widx];\n\
             mov.u32 %r10, 1;\n\
         L_RTB_W8:\n\
             setp.ge.u32 %p2, %r10, 8; @%p2 bra L_RTB_PK;\n\
             cvt.u64.u32 %rd9, %r10; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_wmax; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f7, [%rd8];\n\
             mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r11, [%rd8];\n\
             setp.gt.f32 %p2, %f7, %f6; setp.eq.f32 %p3, %f7, %f6; setp.lt.u32 %p4, %r11, %r9; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
             selp.f32 %f6, %f7, %f6, %p2; selp.u32 %r9, %r11, %r9, %p2;\n\
             add.u32 %r10, %r10, 1; bra L_RTB_W8;\n\
         L_RTB_PK:\n\
             cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; st.shared.f32 [%rd8], %f6;\n\
             mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; st.shared.u32 [%rd8], %r9;\n\
             cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_val; add.u64 %rd8, %rd8, %rd9; mov.f32 %f8, -1.0; st.shared.f32 [%rd8], %f8;\n\
         L_RTB_KN:\n\
             bar.sync 0; add.u32 %r6, %r6, 1; bra L_RTB_K;\n\
         L_RTB_NORM:\n\
             setp.ge.u32 %p1, %r2, 8; @%p1 bra L_RTB_NS;\n\
             cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f6, [%rd8];\n\
             setp.eq.u32 %p2, %r0, 0; @%p2 bra L_RTB_WRT;\n\
             ld.shared.f32 %f7, [s_topw];    ld.shared.f32 %f8, [s_topw+4];  add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+8];  add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+12]; add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+16]; add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+20]; add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+24]; add.f32 %f7, %f7, %f8;\n\
             ld.shared.f32 %f8, [s_topw+28]; add.f32 %f7, %f7, %f8;\n\
             div.rn.f32 %f6, %f6, %f7;\n\
             st.shared.f32 [%rd8], %f6;\n\
         L_RTB_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_RTB_NS;\n\
             mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r12, [%rd8];\n\
             shl.b32 %r13, %r1, 3; add.u32 %r13, %r13, %r2;\n\
             cvt.u64.u32 %rd8, %r13; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd14, %rd8; st.global.u32 [%rd9], %r12;\n\
             add.u64 %rd9, %rd15, %rd8; st.global.f32 [%rd9], %f6;\n\
         L_RTB_NS:\n\
             bar.sync 0;\n\
             // Thread e (r2 in 0..255) checks if e appears in s_tope[0..7] (strict ascending slot order!)\n\
             mov.u32 %r17, 0;\n\
         L_RTB_SC:\n\
             setp.ge.u32 %p1, %r17, 8; @%p1 bra L_RTB_TN;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r18, [%rd8];\n\
             setp.ne.u32 %p2, %r18, %r2; @%p2 bra L_RTB_SCN;\n\
             mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f9, [%rd8];\n\
             shl.b32 %r19, %r1, 3; add.u32 %r19, %r19, %r17;\n\
             st.global.u32 [%rd11], %r19; st.global.f32 [%rd12], %f9;\n\
             add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4;\n\
             add.u32 %r16, %r16, 1;\n\
         L_RTB_SCN:\n\
             add.u32 %r17, %r17, 1; bra L_RTB_SC;\n\
         L_RTB_TN:\n\
             bar.sync 0; add.u32 %r1, %r1, 1; bra L_RTB_TOK;\n\
         L_RTB_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;\n\
             st.global.u32 [%rd13], %r16;\n\
             mov.u64 %rd8, s_act; cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             mov.u32 %r20, 0xffffffff; st.shared.u32 [%rd9], %r20;\n\
             setp.gt.u32 %p1, %r16, 0;\n\
             vote.sync.ballot.b32 %r20, %p1, 0xffffffff;\n\
             popc.b32 %r21, %r20;\n\
             mov.u32 %r22, 1; shl.b32 %r22, %r22, %r4; sub.u32 %r22, %r22, 1;\n\
             and.b32 %r22, %r20, %r22; popc.b32 %r22, %r22;\n\
             add.u64 %rd16, %rd8, 1024; add.u64 %rd16, %rd16, %rd5;\n\
             @%p0 st.shared.u32 [%rd16], %r21;\n\
             bar.sync 0;\n\
             mov.u32 %r23, 0; mov.u32 %r17, 0;\n\
         L_RTB_WS:\n\
             setp.ge.u32 %p2, %r17, %r3; @%p2 bra L_RTB_SCAT;\n\
             add.u64 %rd16, %rd8, 1024; cvt.u64.u32 %rd17, %r17; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             ld.shared.u32 %r18, [%rd16]; add.u32 %r23, %r23, %r18;\n\
             add.u32 %r17, %r17, 1; bra L_RTB_WS;\n\
         L_RTB_SCAT:\n\
             add.u32 %r23, %r23, %r22;\n\
             @!%p1 bra L_RTB_WRA;\n\
             cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd8, %rd17;\n\
             st.shared.u32 [%rd17], %r2;\n\
         L_RTB_WRA:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%rd9];\n\
             st.global.u32 [%rd13 + 1024], %r18;\n\
             ret;\n\
         }\n\n",
    );

    // 10. sm120_bf16_ab_pair_prefill_bm16_bn64_f32
    //     1-launch fused BF16 small-N pair prefill (`in_proj_a [N, K]` + `in_proj_b [N, K]`,
    //     N <= 64, K % 64 == 0). Reads d_x ONCE for both matrices!
    //     Grid: (1, ceil(M/16), 1), Block: 128 (4 warps x 16N = 64N).
    //     Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (sm_80+ portable!).
    out.push_str(
        "// ============================================================================\n\
         // 10. sm120_bf16_ab_pair_prefill_bm16_bn64_f32\n\
         //     Grid: (1, ceil(M/16), 1), Block: 128 (4 warps x 16N = 64N).\n\
         //     Reads d_x ONCE for both W_a and W_b (N <= 64, K % 64 == 0).\n\
         //     Padded SMEM stride = 136B (68 bf16/row) for low bank conflict!\n\
         // ============================================================================\n\
         .visible .entry sm120_bf16_ab_pair_prefill_bm16_bn64_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa,\n\
             .param .u64 p_wb, .param .u64 p_ob,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[2304];\n\
             .shared .align 16 .b8 s_wa[9216];\n\
             .shared .align 16 .b8 s_wb[9216];\n\
             .reg .pred %p<12>, %p_hasb;\n\
             .reg .b32  %a<4>, %b<2>, %xb<4>;\n\
             .reg .u32  %r<40>, %rw<4>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %ca<8>, %cb<8>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa];\n\
             ld.param.u64 %rd3, [p_wb]; ld.param.u64 %rd4, [p_ob];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_ABP_EXIT;\n\
             setp.ne.u64 %p_hasb, %rd3, 0;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r13, %r12, 6;\n\
             sub.u32 %r36, %r10, 1; sub.u32 %r37, %r11, 1;\n\
             // Cooperative X load: 16 rows x 64 f32 -> 128 threads x 8 f32 = 1024 f32!\n\
             // row_x = tid >> 3 (0..15), col_x = (tid & 7) * 8 (0..56)\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7; shl.b32 %r15, %r15, 3;\n\
             add.u32 %r16, %r6, %r14; setp.lt.u32 %p6, %r16, %r10; min.u32 %r16, %r16, %r36;\n\
             mul.wide.u32 %rd6, %r16, %r12; cvt.u64.u32 %rd7, %r15; add.u64 %rd6, %rd6, %rd7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;\n\
             mul.lo.u32 %r17, %r14, 144; shl.b32 %r18, %r15, 1; add.u32 %r17, %r17, %r18;\n\
             mov.u64 %rd8, s_x; cvt.u64.u32 %rd9, %r17; add.u64 %rd8, %rd8, %rd9;\n\
             // Cooperative W load: 64 rows x 64 bf16 -> 128 threads x 32 bf16 (4 rows of 16B)\n\
             // Row stride in global W (bf16) = K * 2 bytes; in s_w = 144 bytes (16B-aligned)!\n\
             mov.u64 %rd10, s_wa; add.u64 %rd10, %rd10, %rd9;\n\
             mov.u64 %rd11, s_wb; add.u64 %rd11, %rd11, %rd9;\n\
             // Warp MMA read bases: warp w handles N rows w*16 .. w*16+15; lane (r3=0..7, r4=0..3)\n\
             shl.b32 %r19, %r1, 4; add.u32 %r19, %r19, %r3;\n\
             mul.lo.u32 %r20, %r19, 144; shl.b32 %r21, %r4, 2; add.u32 %r20, %r20, %r21;\n\
             mov.u64 %rd12, s_wa; cvt.u64.u32 %rd14, %r20; add.u64 %rd12, %rd12, %rd14;\n\
             mov.u64 %rd13, s_wb; add.u64 %rd13, %rd13, %rd14;\n\
             mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r22, %r21;\n\
             mov.u64 %rd15, s_x;  cvt.u64.u32 %rd14, %r22; add.u64 %rd15, %rd15, %rd14;\n",
    );
    for i in 0..8 {
        let _ = writeln!(out, "    mov.f32 %ca{i}, 0.0; mov.f32 %cb{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r25, 0;\n\
         L_ABP_K:\n\
             setp.ge.u32 %p0, %r25, %r13; @%p0 bra L_ABP_EPI;\n\
             // Load X tile (16x64 f32 -> bf16)\n\
             shl.b32 %r26, %r25, 8; cvt.u64.u32 %rd16, %r26; add.u64 %rd17, %rd6, %rd16;\n\
             mov.u32 %xb0, 0; mov.u32 %xb1, 0; mov.u32 %xb2, 0; mov.u32 %xb3, 0;\n\
             @!%p6 bra L_ABP_STX;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 + 16];\n\
             cvt.rn.bf16x2.f32 %xb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %xb1, %fx3, %fx2;\n\
             cvt.rn.bf16x2.f32 %xb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %xb3, %fx7, %fx6;\n\
         L_ABP_STX:\n\
             st.shared.v4.u32 [%rd8], {%xb0, %xb1, %xb2, %xb3};\n\
             // Load Wa and Wb tiles (4 passes of 16 rows, 16B/thread)\n\
             shl.b32 %r27, %r25, 7; add.u32 %r27, %r27, %r18; cvt.u64.u32 %rd18, %r27;\n",
    );
    for p in 0..4usize {
        let r_add = p * 16;
        let sm_off = p * 16 * 144;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r14, {r_add}; setp.lt.u32 %p1, %r28, %r11; min.u32 %r29, %r28, %r37;\n\
             \x20   mul.wide.u32 %rd19, %r29, %r12; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd19, %rd18;\n\
             \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   add.u64 %rd20, %rd1, %rd19;\n\
             \x20   @%p1 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             \x20   st.shared.v4.u32 [%rd10 + {sm_off}], {{%rw0, %rw1, %rw2, %rw3}};\n\
             \x20   @!%p_hasb bra L_ABP_SKB_{p};\n\
             \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   add.u64 %rd20, %rd3, %rd19;\n\
             \x20   @%p1 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20];\n\
             \x20   st.shared.v4.u32 [%rd11 + {sm_off}], {{%rw0, %rw1, %rw2, %rw3}};\n\
             L_ABP_SKB_{p}:"
        );
    }
    out.push_str("    bar.sync 0;\n");
    for ks in 0..4usize {
        let ko = ks * 32; // 16 bf16 = 32 bytes
        let _ = writeln!(
            out,
            "    // ksub {ks}: load B for bm=0 (rows 0..7) and bm=1 (rows 8..15), then MMA Wa & Wb!\n\
             \x20   ld.shared.b32 %a0, [%rd12 + {}]; ld.shared.b32 %a2, [%rd12 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd12 + {}]; ld.shared.b32 %a3, [%rd12 + {}];\n\
             \x20   ld.shared.b32 %b0, [%rd15 + {}]; ld.shared.b32 %b1, [%rd15 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%ca0, %ca1, %ca2, %ca3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%ca0, %ca1, %ca2, %ca3}};\n\
             \x20   ld.shared.b32 %b0, [%rd15 + {}]; ld.shared.b32 %b1, [%rd15 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%ca4, %ca5, %ca6, %ca7}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%ca4, %ca5, %ca6, %ca7}};\n\
             \x20   @!%p_hasb bra L_ABP_KB_{ks};\n\
             \x20   ld.shared.b32 %a0, [%rd13 + {}]; ld.shared.b32 %a2, [%rd13 + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd13 + {}]; ld.shared.b32 %a3, [%rd13 + {}];\n\
             \x20   ld.shared.b32 %b0, [%rd15 + {}]; ld.shared.b32 %b1, [%rd15 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%cb0, %cb1, %cb2, %cb3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cb0, %cb1, %cb2, %cb3}};\n\
             \x20   ld.shared.b32 %b0, [%rd15 + {}]; ld.shared.b32 %b1, [%rd15 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%cb4, %cb5, %cb6, %cb7}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cb4, %cb5, %cb6, %cb7}};\n\
             L_ABP_KB_{ks}:",
            ko, ko + 16, 8 * 144 + ko, 8 * 144 + ko + 16,
            ko, ko + 16,
            8 * 144 + ko, 8 * 144 + ko + 16,
            ko, ko + 16, 8 * 144 + ko, 8 * 144 + ko + 16,
            ko, ko + 16,
            8 * 144 + ko, 8 * 144 + ko + 16
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r25, %r25, 1; bra L_ABP_K;\n\
         L_ABP_EPI:\n\
         \x20   shl.b32 %r28, %r1, 4; add.u32 %r28, %r28, %r3; add.u32 %r29, %r28, 8;\n\
         \x20   setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..2usize {
        let m_off = bm * 8;
        let c = bm * 4;
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_ABP_E{bm}_R1;\n\
             \x20   mul.wide.u32 %rd21, %r30, %r11; cvt.u64.u32 %rd22, %r28; add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, 2;\n\
             \x20   add.u64 %rd23, %rd2, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd23 +  0], %ca{c0}; @%p5 st.global.f32 [%rd23 + 32], %ca{c2};\n\
             \x20   @!%p_hasb bra L_ABP_E{bm}_R1;\n\
             \x20   add.u64 %rd23, %rd4, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd23 +  0], %cb{c0}; @%p5 st.global.f32 [%rd23 + 32], %cb{c2};\n\
             L_ABP_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p8, %r30, %r10; @!%p8 bra L_ABP_E{bm}_DN;\n\
             \x20   mul.wide.u32 %rd21, %r30, %r11; cvt.u64.u32 %rd22, %r28; add.u64 %rd21, %rd21, %rd22; shl.b64 %rd21, %rd21, 2;\n\
             \x20   add.u64 %rd23, %rd2, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd23 +  0], %ca{c1}; @%p5 st.global.f32 [%rd23 + 32], %ca{c3};\n\
             \x20   @!%p_hasb bra L_ABP_E{bm}_DN;\n\
             \x20   add.u64 %rd23, %rd4, %rd21;\n\
             \x20   @%p4 st.global.f32 [%rd23 +  0], %cb{c1}; @%p5 st.global.f32 [%rd23 + 32], %cb{c3};\n\
             L_ABP_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_ABP_EXIT:\n    ret;\n}\n");
    out
}

/// Emit one stage of swizzled async loads for `sm120_mxf4_prefill_128x128_k128_2s_swz_f32`.
/// SMEM `s_w` and `s_x` use 0-bank-conflict XOR swizzle `c16_swz = c16 ^ ((row >> 1) & 3)`.
fn emit_mxf4_128x128_k128_swz_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd6, %rd25;  add.u64 %rd29, %rd13, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szw0;\n\
         \x20   add.u64 %rd27, %rd34, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szw1;\n\
         \x20   add.u64 %rd27, %rd7, %rd25;  add.u64 %rd29, %rd15, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szx0;\n\
         \x20   add.u64 %rd27, %rd35, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd9, %rd26;  add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Emit one stage of swizzled async loads for `sm120_mxf4_swiglu_gu_64x128_k128_2s_swz_f32`.
fn emit_mxf4_sw64x128_k128_swz_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd25, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd26, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd7, %rd25;  add.u64 %rd29, %rd15, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29 +    0], [%rd27], 16, %r_szx0;\n\
         \x20   add.u64 %rd27, %rd36, %rd25;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 4096], [%rd27], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd8, %rd25;  add.u64 %rd29, %rd13, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   add.u64 %rd27, %rd9, %rd25;  add.u64 %rd29, %rd14, %rd28;\n\
         \x20   cp.async.cg.shared.global [%rd29], [%rd27], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10; cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd10, %rd26; add.u64 %rd29, %rd18, %rd28;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szxs;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;  cvt.u64.u32 %rd28, %r35;\n\
         \x20   add.u64 %rd27, %rd11, %rd26; add.u64 %rd29, %rd19, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   add.u64 %rd27, %rd12, %rd26; add.u64 %rd29, %rd20, %rd28;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%rd29], [%rd27], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Native Blackwell (`sm_120a`/`sm_121a`) ONLY PTX 8.7 bank-conflict-free swizzled `mxf4nvf4` kernels (11..12).
fn build_sm120_mxf4_swz_ptx() -> String {
    let mut out = String::with_capacity(48_000);

    // 11. sm120_mxf4_prefill_128x128_k128_2s_swz_f32
    //     0-way bank-conflict XOR swizzle `c16_swz = c16 ^ ((row >> 1) & 3)`!
    out.push_str(
        "\n// ============================================================================\n\
         // 11. sm120_mxf4_prefill_128x128_k128_2s_swz_f32\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_prefill_128x128_k128_2s_swz_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .reg .pred %p<12>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2, %r_sw<4>;\n\
             .reg .u64  %rd<38>, %rd_sw<4>, %rd_a<4>, %rd_b<4>;\n\
             .reg .f32  %c<64>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             // Cooperative cp.async pointers: row = tid >> 2 (0..63), c16 = tid & 3 (0..3)\n\
             // Swizzled SMEM col: c16_swz = c16 ^ ((row >> 1) & 3)\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r38, %r17, 4;\n\
             cvt.u64.u32 %rd8, %r38;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd34, %r18, %r13; add.u64 %rd34, %rd34, %rd8; add.u64 %rd34, %rd2, %rd34;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd35, %r19, %r13; add.u64 %rd35, %rd35, %rd8; add.u64 %rd35, %rd0, %rd35;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd9, %r20, %r14; add.u64 %rd9, %rd3, %rd9;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u64 %rd11, s_w;  cvt.u64.u32 %rd12, %r22; add.u64 %rd13, %rd11, %rd12;\n\
             mov.u64 %rd14, s_x;  add.u64 %rd15, %rd14, %rd12;\n\
             mov.u64 %rd16, s_ws; shl.b32 %r23, %r0, 3; cvt.u64.u32 %rd17, %r23; add.u64 %rd18, %rd16, %rd17;\n\
             mov.u64 %rd19, s_xs; add.u64 %rd20, %rd19, %rd17;\n\
             // 4 precomputed swizzled byte offsets for c16 = 0..3 using (r3 >> 1) & 3!\n\
             shr.u32 %r26, %r3, 1; and.b32 %r26, %r26, 3; shl.b32 %r40, %r4, 2;\n\
             xor.b32 %r_sw0, %r26, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r40; cvt.u64.u32 %rd_sw0, %r_sw0;\n\
             xor.b32 %r_sw1, %r26, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r40; cvt.u64.u32 %rd_sw1, %r_sw1;\n\
             xor.b32 %r_sw2, %r26, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r40; cvt.u64.u32 %rd_sw2, %r_sw2;\n\
             xor.b32 %r_sw3, %r26, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r40; cvt.u64.u32 %rd_sw3, %r_sw3;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 6; cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd14, %rd21;\n\
             shl.b32 %r27, %r24, 3; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd19, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd11, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3; cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd16, %rd24;\n",
    );
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MPKS_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_128x128_k128_swz_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MPKS_LOOP;\n\
         \x20   mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_128x128_k128_swz_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MPKS_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MPKS_EPI;\n\
         \x20   add.u32 %r_nx, %r32, 1; setp.lt.u32 %p0, %r_nx, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r_st, %r32, 1;\n\
         \x20   shl.b32 %r35, %r_st, 13; cvt.u64.u32 %rd28, %r35; add.u64 %rd30, %rd21, %rd28; add.u64 %rd32, %rd23, %rd28;\n\
         \x20   shl.b32 %r35, %r_st, 10; cvt.u64.u32 %rd28, %r35; add.u64 %rd31, %rd22, %rd28; add.u64 %rd33, %rd24, %rd28;\n\
         \x20   add.u64 %rd_a0, %rd32, %rd_sw0; add.u64 %rd_a1, %rd32, %rd_sw1;\n\
         \x20   add.u64 %rd_a2, %rd32, %rd_sw2; add.u64 %rd_a3, %rd32, %rd_sw3;\n\
         \x20   add.u64 %rd_b0, %rd30, %rd_sw0; add.u64 %rd_b1, %rd30, %rd_sw1;\n\
         \x20   add.u64 %rd_b2, %rd30, %rd_sw2; add.u64 %rd_b3, %rd30, %rd_sw3;\n",
    );
    for ksub in 0..2usize {
        let (ai0, ai1) = if ksub == 0 { ("%rd_a0", "%rd_a1") } else { ("%rd_a2", "%rd_a3") };
        let (bi0, bi1) = if ksub == 0 { ("%rd_b0", "%rd_b1") } else { ("%rd_b2", "%rd_b3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [{ai0} +    0]; ld.shared.b32 %a2, [{ai1} +    0];\n\
             \x20   ld.shared.b32 %a1, [{ai0} +  512]; ld.shared.b32 %a3, [{ai1} +  512];\n\
             \x20   ld.shared.b32 %sfa0, [%rd33 + {kb_s}];\n\
             \x20   ld.shared.b32 %a4, [{ai0} + 1024]; ld.shared.b32 %a6, [{ai1} + 1024];\n\
             \x20   ld.shared.b32 %a5, [{ai0} + 1536]; ld.shared.b32 %a7, [{ai1} + 1536];\n\
             \x20   ld.shared.b32 %sfa1, [%rd33 + {}];",
            128 + kb_s
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let c1 = (8 + bm) * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [{bi0} + {off_b}]; ld.shared.b32 %b1, [{bi1} + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%rd31 + {off_s}];\n\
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
        "    add.u32 %r_nx, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MPKS_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mxf4_128x128_k128_swz_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MPKS_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MPKS_LOOP;\n\
         L_MPKS_EPI:\n",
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
            let lbl = format!("MPKSE_{an}_{bm}");
            let _ = writeln!(
                out,
                "    mul.rn.f32 %c{c0}, %c{c0}, %fsc2; mul.rn.f32 %c{c1}, %c{c1}, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c2}, %c{c2}, %fsc2; mul.rn.f32 %c{c3}, %c{c3}, %fsc2;\n\
                 \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S0;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c0}, %c{c0}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c2}, %c{c2}, %fa_sc, %f_old;\n\
                 L_{lbl}_S0:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c0}; @%p5 st.global.f32 [%rd25 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
                 \x20   @!%p_acc bra L_{lbl}_S1;\n\
                 \x20   cvt.u64.u32 %rd27, %r30; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27; ld.global.nc.f32 %fa_sc, [%rd27];\n\
                 \x20   @%p4 ld.global.f32 %f_old, [%rd25 +  0]; @%p4 fma.rn.f32 %c{c1}, %c{c1}, %fa_sc, %f_old;\n\
                 \x20   @%p5 ld.global.f32 %f_old, [%rd25 + 32]; @%p5 fma.rn.f32 %c{c3}, %c{c3}, %fa_sc, %f_old;\n\
                 L_{lbl}_S1:\n\
                 \x20   @%p4 st.global.f32 [%rd25 +  0], %c{c1}; @%p5 st.global.f32 [%rd25 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");

    // 12. sm120_mxf4_swiglu_gu_64x128_k128_2s_swz_f32
    out.push_str(
        "// ============================================================================\n\
         // 12. sm120_mxf4_swiglu_gu_64x128_k128_2s_swz_f32\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_swiglu_gu_64x128_k128_2s_swz_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_out, .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .reg .pred %p<12>, %p_t0, %p_txs, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_st, %r_nx, %r_st2, %r_sw<4>;\n\
             .reg .u64  %rd<38>, %rd_sw<4>, %rd_ag<4>, %rd_au<4>, %rd_b<4>;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %ft;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
             ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
             ld.param.u64 %rd6, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r36, %r11, 1; sub.u32 %r37, %r10, 1;\n\
             setp.lt.u32 %p_txs, %r0, 128; setp.lt.u32 %p_tws, %r0, 64;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r38, %r17, 4;\n\
             cvt.u64.u32 %rd34, %r38;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd34; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r37;\n\
             mul.wide.u32 %rd36, %r19, %r13; add.u64 %rd36, %rd36, %rd34; add.u64 %rd36, %rd0, %rd36;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r36;\n\
             mul.wide.u32 %rd35, %r18, %r13; add.u64 %rd35, %rd35, %rd34;\n\
             add.u64 %rd8, %rd2, %rd35; add.u64 %rd9, %rd4, %rd35;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r37;\n\
             mul.wide.u32 %rd10, %r21, %r14; add.u64 %rd10, %rd1, %rd10;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r36;\n\
             mul.wide.u32 %rd35, %r20, %r14;\n\
             add.u64 %rd11, %rd3, %rd35; add.u64 %rd12, %rd5, %rd35;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             cvt.u64.u32 %rd34, %r22;\n\
             mov.u64 %rd13, s_wg; add.u64 %rd13, %rd13, %rd34;\n\
             mov.u64 %rd14, s_wu; add.u64 %rd14, %rd14, %rd34;\n\
             mov.u64 %rd15, s_x;  add.u64 %rd15, %rd15, %rd34;\n\
             shl.b32 %r23, %r0, 3; cvt.u64.u32 %rd34, %r23;\n\
             mov.u64 %rd18, s_xs;  add.u64 %rd18, %rd18, %rd34;\n\
             mov.u64 %rd19, s_wgs; add.u64 %rd19, %rd19, %rd34;\n\
             mov.u64 %rd20, s_wus; add.u64 %rd20, %rd20, %rd34;\n\
             shr.u32 %r26, %r3, 1; and.b32 %r26, %r26, 3; shl.b32 %r40, %r4, 2;\n\
             xor.b32 %r_sw0, %r26, 0; shl.b32 %r_sw0, %r_sw0, 4; add.u32 %r_sw0, %r_sw0, %r40; cvt.u64.u32 %rd_sw0, %r_sw0;\n\
             xor.b32 %r_sw1, %r26, 1; shl.b32 %r_sw1, %r_sw1, 4; add.u32 %r_sw1, %r_sw1, %r40; cvt.u64.u32 %rd_sw1, %r_sw1;\n\
             xor.b32 %r_sw2, %r26, 2; shl.b32 %r_sw2, %r_sw2, 4; add.u32 %r_sw2, %r_sw2, %r40; cvt.u64.u32 %rd_sw2, %r_sw2;\n\
             xor.b32 %r_sw3, %r26, 3; shl.b32 %r_sw3, %r_sw3, 4; add.u32 %r_sw3, %r_sw3, %r40; cvt.u64.u32 %rd_sw3, %r_sw3;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 6; mov.u64 %rd21, s_x; cvt.u64.u32 %rd34, %r25; add.u64 %rd21, %rd21, %rd34;\n\
             shl.b32 %r27, %r24, 3; mov.u64 %rd22, s_xs; cvt.u64.u32 %rd34, %r27; add.u64 %rd22, %rd22, %rd34;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 6; cvt.u64.u32 %rd34, %r29;\n\
             mov.u64 %rd23, s_wg; add.u64 %rd23, %rd23, %rd34;\n\
             mov.u64 %rd24, s_wu; add.u64 %rd24, %rd24, %rd34;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3; cvt.u64.u32 %rd34, %r31;\n\
             mov.u64 %rd16, s_wgs; add.u64 %rd16, %rd16, %rd34;\n\
             mov.u64 %rd17, s_wus; add.u64 %rd17, %rd17, %rd34;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_MSWKS_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_st, 0;\n",
    );
    emit_mxf4_sw64x128_k128_swz_cp_async(&mut out, "%r32", "%r_st");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_MSWKS_LOOP;\n\
         \x20   mov.u32 %r_nx, 1; mov.u32 %r_st2, 1;\n",
    );
    emit_mxf4_sw64x128_k128_swz_cp_async(&mut out, "%r_nx", "%r_st2");
    out.push_str(
        "L_MSWKS_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_MSWKS_EPI;\n\
         \x20   add.u32 %r_nx, %r32, 1; setp.lt.u32 %p0, %r_nx, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   and.b32 %r_st, %r32, 1;\n\
         \x20   shl.b32 %r35, %r_st, 13; cvt.u64.u32 %rd28, %r35; add.u64 %rd30, %rd21, %rd28;\n\
         \x20   shl.b32 %r35, %r_st, 10; cvt.u64.u32 %rd29, %r35; add.u64 %rd31, %rd22, %rd29;\n\
         \x20   shl.b32 %r35, %r_st, 12; cvt.u64.u32 %rd28, %r35; add.u64 %rd32, %rd23, %rd28; add.u64 %rd33, %rd24, %rd28;\n\
         \x20   shl.b32 %r35, %r_st, 9;  cvt.u64.u32 %rd29, %r35; add.u64 %rd34, %rd16, %rd29; add.u64 %rd35, %rd17, %rd29;\n\
         \x20   add.u64 %rd_ag0, %rd32, %rd_sw0; add.u64 %rd_ag1, %rd32, %rd_sw1;\n\
         \x20   add.u64 %rd_ag2, %rd32, %rd_sw2; add.u64 %rd_ag3, %rd32, %rd_sw3;\n\
         \x20   add.u64 %rd_au0, %rd33, %rd_sw0; add.u64 %rd_au1, %rd33, %rd_sw1;\n\
         \x20   add.u64 %rd_au2, %rd33, %rd_sw2; add.u64 %rd_au3, %rd33, %rd_sw3;\n\
         \x20   add.u64 %rd_b0,  %rd30, %rd_sw0; add.u64 %rd_b1,  %rd30, %rd_sw1;\n\
         \x20   add.u64 %rd_b2,  %rd30, %rd_sw2; add.u64 %rd_b3,  %rd30, %rd_sw3;\n",
    );
    for ksub in 0..2usize {
        let (ag0, ag1) = if ksub == 0 { ("%rd_ag0", "%rd_ag1") } else { ("%rd_ag2", "%rd_ag3") };
        let (au0, au1) = if ksub == 0 { ("%rd_au0", "%rd_au1") } else { ("%rd_au2", "%rd_au3") };
        let (bi0, bi1) = if ksub == 0 { ("%rd_b0", "%rd_b1") } else { ("%rd_b2", "%rd_b3") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [{ag0} +   0]; ld.shared.b32 %a2, [{ag1} +   0];\n\
             \x20   ld.shared.b32 %a1, [{ag0} + 512]; ld.shared.b32 %a3, [{ag1} + 512];\n\
             \x20   ld.shared.b32 %sfa0, [%rd34 + {kb_s}];\n\
             \x20   ld.shared.b32 %a4, [{au0} +   0]; ld.shared.b32 %a6, [{au1} +   0];\n\
             \x20   ld.shared.b32 %a5, [{au0} + 512]; ld.shared.b32 %a7, [{au1} + 512];\n\
             \x20   ld.shared.b32 %sfa1, [%rd35 + {kb_s}];"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [{bi0} + {off_b}]; ld.shared.b32 %b1, [{bi1} + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%rd31 + {off_s}];\n\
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
        "    add.u32 %r_nx, %r32, 2;\n\
         \x20   setp.ge.u32 %p0, %r_nx, %r15; @%p0 bra L_MSWKS_NEXT;\n\
         \x20   bar.sync 0;\n",
    );
    emit_mxf4_sw64x128_k128_swz_cp_async(&mut out, "%r_nx", "%r_st");
    out.push_str(
        "L_MSWKS_NEXT:\n\
         \x20   add.u32 %r32, %r32, 1; bra L_MSWKS_LOOP;\n\
         L_MSWKS_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
         \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;\n",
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_MSWKS_E{bm}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c0}; @%p5 st.global.f32 [%rd25 + 32], %cg{c2};\n\
             L_MSWKS_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_MSWKS_E{bm}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r28; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;\n\
             \x20   @%p4 st.global.f32 [%rd25 +  0], %cg{c1}; @%p5 st.global.f32 [%rd25 + 32], %cg{c3};\n\
             L_MSWKS_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n");
    out
}

/// Build native Blackwell PTX 8.7 (`sm_120a` or `sm_121a`) with hardware FP4/FP8 converts + swizzled `mxf4nvf4`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_raw_portable_ptx();
    let extra = build_sm120_mxf4_swz_ptx();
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

/// Build portable SM80/SM86/SM89 fallback PTX (kernels 1..10; bit-exact PRMT decode on Ampere/Ada).
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_raw_portable_ptx();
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
