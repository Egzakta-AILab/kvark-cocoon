//! cycle3-r111 (profile #25): Ampere `sm_86` fast34 decode_b8 0-ULP PTX suite.
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! 1. `sm86_q38_res_rmsnorm_h2048_reg_f32`:
//!    Register-only `H==2048` RMSNorm + HC residual combine (eliminates `32 KiB` `s_h[8192]` SMEM
//!    and 32 shared-memory ops/thread -> 16 B SMEM only, max occupancy, 0-ULP == `fast11`).
//! 2. `sm86_q4_hc_combine_moe8_sh_norm_h2048_f32`:
//!    Fuses `sm120_moe_reduce8_fma_sh_v4_f32` directly into register-only `H==2048` HC combine +
//!    RMSNorm, eliminating 39 `moe_reduce8` launches and all `d_blk_out` DRAM round-trips per token
//!    (0-ULP == `moe_reduce8_fma_sh_v4` + `sm120_q38_res_rmsnorm_fast`).
//! 3. `sm86_fp8_reg_hmma_gemm_bm8_bn64_sk4_f32`:
//!    Upgrades FP8-b128 LM head decode (`M<=8, N%64==0, K%512==0`) from `BN=16` (`15,520` CTAs) to
//!    `BN=64` (`3,880` CTAs, 4 N-tiles sharing register-cached `%xb0..%xb15` and single `%fws`
//!    block-128 scale -> 4x less `X` L2 traffic & `f32->f16x2` conversions, 0-ULP == `bn16_sk4`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast34.rs")
        .replace("\r\n", "\n")
        .into_bytes()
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

fn emit_rmsnorm_h2048_epilogue(out: &mut String, pfx: &str) {
    let _ = writeln!(
        out,
        "{pfx}_RED:\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;\n\
             setp.ne.u32 %p3, %r8, 0; @%p3 bra {pfx}_SYNC;\n\
             mov.u64 %rd16, s_warp; cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             st.shared.f32 [%rd16], %f0;\n\
         {pfx}_SYNC:\n\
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
             shl.b64 %rd16, %rd11, 1; add.u64 %rd16, %rd9, %rd16;\n\
             add.u64 %rd17, %rd7, %rd12;"
    );
    for c in 0..4usize {
        let base_w = c * 1024;
        let base_x = c * 2048;
        let v0 = c * 4;
        let v1 = c * 4 + 1;
        let v2 = c * 4 + 2;
        let v3 = c * 4 + 3;
        let _ = writeln!(
            out,
            "    ld.global.nc.u16 %r11, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r12, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r13, [%rd16 + {}];\n\
             \x20   ld.global.nc.u16 %r14, [%rd16 + {}];\n\
             \x20   shl.b32 %r11, %r11, 16; mov.b32 %f14, %r11; add.f32 %f14, %f14, 1.0; mul.f32 %fv{v0}, %fv{v0}, %f7; mul.f32 %fv{v0}, %fv{v0}, %f14;\n\
             \x20   shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12; add.f32 %f15, %f15, 1.0; mul.f32 %fv{v1}, %fv{v1}, %f7; mul.f32 %fv{v1}, %fv{v1}, %f15;\n\
             \x20   shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13; add.f32 %f16, %f16, 1.0; mul.f32 %fv{v2}, %fv{v2}, %f7; mul.f32 %fv{v2}, %fv{v2}, %f16;\n\
             \x20   shl.b32 %r14, %r14, 16; mov.b32 %f17, %r14; add.f32 %f17, %f17, 1.0; mul.f32 %fv{v3}, %fv{v3}, %f7; mul.f32 %fv{v3}, %fv{v3}, %f17;\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v0};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v1};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v2};\n\
             \x20   st.global.f32 [%rd17 + {}], %fv{v3};",
            base_w, base_w + 256, base_w + 512, base_w + 768,
            base_x, base_x + 512, base_x + 1024, base_x + 1536
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn build_body() -> String {
    let mut out = String::with_capacity(64 * 1024);

    // ========================================================================
    // 1. sm86_q38_res_rmsnorm_h2048_reg_f32
    //    Register-only H==2048 RMSNorm + HC combine (16 B SMEM vs 32 KiB!).
    //    Grid: (hc_count, M, 1), Block: (128, 1, 1). 0-ULP == sm120_q38_res_rmsnorm_fast_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_q38_res_rmsnorm_h2048_reg_f32(\n\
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
             .shared .align 4 .f32 s_warp[4];\n\
             .reg .pred %p<6>;\n\
             .reg .u32 %r<16>;\n\
             .reg .u64 %rd<20>;\n\
             .reg .f32 %f<18>, %fv<16>;\n\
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
             mul.wide.u32 %rd5, %r9, %r0; shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd6, %rd0, %rd5;\n\
             add.u64 %rd7, %rd4, %rd5;\n\
             mul.wide.u32 %rd8, %r5, %r0; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd1, %rd8;\n\
             mul.wide.u32 %rd9, %r4, %r0; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd3, %rd9;\n\
             mov.f32 %f8, 1.0;\n\
             setp.ne.u32 %p0, %r2, 0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             @!%p0 bra L_RN34_NOINJ;\n\
             @!%p1 bra L_RN34_NOINJ;\n\
             cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
             ld.global.nc.f32 %f8, [%rd10];\n\
         L_RN34_NOINJ:\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 2;\n\
             add.u64 %rd13, %rd6, %rd12;\n\
             add.u64 %rd14, %rd8, %rd12;\n\
             mov.f32 %f0, 0.0;\n\
             @!%p0 bra L_RN34_NC;\n",
    );
    for c in 0..4usize {
        let base = c * 2048;
        let (v0, v1, v2, v3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
        let _ = writeln!(
            out,
            "    ld.global.f32 %fv{v0}, [%rd13 + {}]; ld.global.nc.f32 %f14, [%rd14 + {}];\n\
             \x20   ld.global.f32 %fv{v1}, [%rd13 + {}]; ld.global.nc.f32 %f15, [%rd14 + {}];\n\
             \x20   ld.global.f32 %fv{v2}, [%rd13 + {}]; ld.global.nc.f32 %f16, [%rd14 + {}];\n\
             \x20   ld.global.f32 %fv{v3}, [%rd13 + {}]; ld.global.nc.f32 %f17, [%rd14 + {}];\n\
             \x20   fma.rn.f32 %fv{v0}, %f8, %f14, %fv{v0}; st.global.f32 [%rd13 + {}], %fv{v0}; fma.rn.f32 %f0, %fv{v0}, %fv{v0}, %f0;\n\
             \x20   fma.rn.f32 %fv{v1}, %f8, %f15, %fv{v1}; st.global.f32 [%rd13 + {}], %fv{v1}; fma.rn.f32 %f0, %fv{v1}, %fv{v1}, %f0;\n\
             \x20   fma.rn.f32 %fv{v2}, %f8, %f16, %fv{v2}; st.global.f32 [%rd13 + {}], %fv{v2}; fma.rn.f32 %f0, %fv{v2}, %fv{v2}, %f0;\n\
             \x20   fma.rn.f32 %fv{v3}, %f8, %f17, %fv{v3}; st.global.f32 [%rd13 + {}], %fv{v3}; fma.rn.f32 %f0, %fv{v3}, %fv{v3}, %f0;",
            base, base, base + 512, base + 512, base + 1024, base + 1024, base + 1536, base + 1536,
            base, base + 512, base + 1024, base + 1536
        );
    }
    out.push_str("    bra L_RN34_RED;\nL_RN34_NC:\n");
    for c in 0..4usize {
        let base = c * 2048;
        let (v0, v1, v2, v3) = (c * 4, c * 4 + 1, c * 4 + 2, c * 4 + 3);
        let _ = writeln!(
            out,
            "    ld.global.nc.f32 %fv{v0}, [%rd13 + {}];\n\
             \x20   ld.global.nc.f32 %fv{v1}, [%rd13 + {}];\n\
             \x20   ld.global.nc.f32 %fv{v2}, [%rd13 + {}];\n\
             \x20   ld.global.nc.f32 %fv{v3}, [%rd13 + {}];\n\
             \x20   fma.rn.f32 %f0, %fv{v0}, %fv{v0}, %f0;\n\
             \x20   fma.rn.f32 %f0, %fv{v1}, %fv{v1}, %f0;\n\
             \x20   fma.rn.f32 %f0, %fv{v2}, %fv{v2}, %f0;\n\
             \x20   fma.rn.f32 %f0, %fv{v3}, %fv{v3}, %f0;",
            base, base + 512, base + 1024, base + 1536
        );
    }
    emit_rmsnorm_h2048_epilogue(&mut out, "L_RN34");

    // ========================================================================
    // 2. sm86_q4_hc_combine_moe8_sh_norm_h2048_f32
    //    Fuses `sm120_moe_reduce8_fma_sh_v4_f32` directly into register-only H==2048
    //    HC combine + RMSNorm (0 d_blk_out DRAM, 16 B SMEM, -39 launches/tok, strict 0-ULP!).
    //    Grid: (hc_count, M, 1), Block: (128, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_q4_hc_combine_moe8_sh_norm_h2048_f32(\n\
             .param .u64 p_h,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_sh_out,\n\
             .param .u64 p_sh_scalar,\n\
             .param .u64 p_inj,\n\
             .param .u64 p_w_bf16,\n\
             .param .u64 p_xn,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count,\n\
             .param .f32 p_eps,\n\
             .param .u32 p_has_inj\n\
         )\n\
         {\n\
             .shared .align 4 .f32 s_warp[4];\n\
             .reg .pred %p<6>, %p_sh;\n\
             .reg .u32 %r<16>;\n\
             .reg .u64 %rd<22>;\n\
             .reg .f32 %f<18>, %fv<16>, %fs, %fb0;\n\
             ld.param.u64 %rd0, [p_h];\n\
             ld.param.u64 %rd1, [p_tmp];\n\
             ld.param.u64 %rd19, [p_sh_out];\n\
             ld.param.u64 %rd20, [p_sh_scalar];\n\
             ld.param.u64 %rd2, [p_inj];\n\
             ld.param.u64 %rd3, [p_w_bf16];\n\
             ld.param.u64 %rd4, [p_xn];\n\
             ld.param.u32 %r0, [p_H];\n\
             ld.param.u32 %r1, [p_hc_count];\n\
             ld.param.f32 %f9, [p_eps];\n\
             ld.param.u32 %r3, [p_has_inj];\n\
             mov.u32 %r4, %ctaid.x;\n\
             mov.u32 %r5, %ctaid.y;\n\
             mov.u32 %r6, %tid.x;\n\
             shr.u32 %r7, %r6, 5;\n\
             and.b32 %r8, %r6, 31;\n\
             mad.lo.u32 %r9, %r5, %r1, %r4;\n\
             mul.wide.u32 %rd5, %r9, %r0; shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd6, %rd0, %rd5;\n\
             add.u64 %rd7, %rd4, %rd5;\n\
             mul.wide.u32 %rd9, %r4, %r0; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd3, %rd9;\n\
             mov.f32 %f8, 1.0;\n\
             setp.ne.u32 %p1, %r3, 0;\n\
             @!%p1 bra L_M8N34_NOINJ;\n\
             cvt.u64.u32 %rd10, %r9; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
             ld.global.nc.f32 %f8, [%rd10];\n\
         L_M8N34_NOINJ:\n\
             setp.ne.u64 %p_sh, %rd19, 0;\n\
             mov.f32 %fs, 0.0;\n\
             @!%p_sh bra L_M8N34_NOSH;\n\
             cvt.u64.u32 %rd21, %r5; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21;\n\
             ld.global.nc.f32 %fs, [%rd21];\n\
         L_M8N34_NOSH:\n\
             cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 2;\n\
             add.u64 %rd13, %rd6, %rd12;\n\
             shl.b32 %r10, %r5, 3;\n\
             mul.wide.u32 %rd14, %r10, %r0; add.u64 %rd14, %rd14, %rd11; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;\n\
             mul.wide.u32 %rd18, %r5, %r0; add.u64 %rd18, %rd18, %rd11; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd19, %rd18;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..16usize {
        let byte_off = (i / 4) * 2048 + (i % 4) * 512;
        let _ = writeln!(out, "    ld.global.nc.f32 %f14, [%rd14 + {}];", byte_off);
        for e in 1..8usize {
            let _ = writeln!(
                out,
                "    ld.global.nc.f32 %fb0, [%rd14 + {}]; add.rn.f32 %f14, %f14, %fb0;",
                byte_off + e * 8192
            );
        }
        let _ = writeln!(
            out,
            "    @%p_sh ld.global.nc.f32 %fb0, [%rd18 + {}];\n\
             \x20   @%p_sh fma.rn.f32 %f14, %fb0, %fs, %f14;\n\
             \x20   ld.global.f32 %fv{i}, [%rd13 + {}];\n\
             \x20   fma.rn.f32 %fv{i}, %f8, %f14, %fv{i};\n\
             \x20   st.global.f32 [%rd13 + {}], %fv{i};\n\
             \x20   fma.rn.f32 %f0, %fv{i}, %fv{i}, %f0;",
            byte_off, byte_off, byte_off
        );
    }
    emit_rmsnorm_h2048_epilogue(&mut out, "L_M8N34");

    // ========================================================================
    // 3. sm86_fp8_reg_hmma_gemm_bm8_bn64_sk4_f32
    //    BN=64 (4 N-tiles of 16) FP8-b128 HMMA decode (`M<=8, N%64==0, K%512==0`).
    //    Caches X in `%xb0..%xb15` and `%fws` once per K-block across all 4 N-tiles ->
    //    4x less X L2 traffic, 4x fewer f32->f16x2 conversions, 4x fewer CTAs!
    //    Grid: (N/64, ceil(M/8), 1), Block: (128, 1, 1). 0-ULP == bn16_sk4.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_reg_hmma_gemm_bm8_bn64_sk4_f32(\n\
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
             .shared .align 16 .b8 s_buf[9216];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %he<4>;\n\
             .reg .b32  %ma<4>, %xb<16>;\n\
             .reg .u32  %r<42>, %rw<8>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_tstr;\n\
             .reg .f32  %fa<16>, %ft<4>, %fx<8>, %fws;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_F64_EXIT;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 8;\n\
             setp.lt.u32 %pr0, %r3, %r34;\n\
             shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             cvt.u64.u32 %rd_tstr, %r12; shl.b64 %rd_tstr, %rd_tstr, 4;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 1;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r13, %r5, 7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r25, %r1;\n\
         L_F64_KB:\n\
             setp.ge.u32 %p1, %r25, %r15;\n\
             @%p1 bra L_F64_RED;\n\
             cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             ld.global.nc.f32 %fws, [%rd10];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    for s in 0..8usize {
        let (x0, x1) = (s * 2, s * 2 + 1);
        let goff = s * 64;
        let _ = writeln!(
            out,
            "    mov.b32 %xb{x0}, 0; mov.b32 %xb{x1}, 0;\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd24 + {}];\n\
             \x20   @%pr0 ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd24 + {}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %xb{x0}, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %xb{x1}, %fx3, %fx2;",
            goff, goff + 32
        );
    }
    out.push_str("    shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n");
    for t in 0..4usize {
        let (a0, a1, a2, a3) = (t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3);
        out.push_str(
            "    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             \x20   ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             \x20   st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};\n\
             \x20   st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};\n\
             \x20   ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             \x20   ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n\
             \x20   st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};\n\
             \x20   st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};\n\
             \x20   bar.warp.sync 0xffffffff;\n\
             \x20   mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;\n",
        );
        for s in 0..8usize {
            let so = s * 16;
            let (x0, x1) = (s * 2, s * 2 + 1);
            let _ = writeln!(
                out,
                "    ld.shared.u16 %he0, [%rd_swr + {}]; ld.shared.u16 %he1, [%rd_swr + {}];\n\
                 \x20   ld.shared.u16 %he2, [%rd_swr + {}]; ld.shared.u16 %he3, [%rd_swr + {}];\n\
                 \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
                 \x20   // @E4M3X2_F16X2 %he1 %ma1\n\
                 \x20   // @E4M3X2_F16X2 %he2 %ma2\n\
                 \x20   // @E4M3X2_F16X2 %he3 %ma3\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%ft0, %ft1, %ft2, %ft3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%ft0, %ft1, %ft2, %ft3}};",
                so, so + 1152, so + 8, so + 1160
            );
        }
        let _ = writeln!(
            out,
            "    fma.rn.f32 %fa{a0}, %ft0, %fws, %fa{a0};\n\
             \x20   fma.rn.f32 %fa{a1}, %ft1, %fws, %fa{a1};\n\
             \x20   fma.rn.f32 %fa{a2}, %ft2, %fws, %fa{a2};\n\
             \x20   fma.rn.f32 %fa{a3}, %ft3, %fws, %fa{a3};"
        );
        if t < 3 {
            out.push_str("    bar.warp.sync 0xffffffff;\n    add.u64 %rd20, %rd20, %rd_tstr;\n");
        }
    }
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_F64_KB;\n\
         L_F64_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_buf;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n",
    );
    for t in 0..4usize {
        let (a0, a1, a2, a3) = (t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3);
        let _ = writeln!(out, "    st.shared.v4.f32 [%rd9 + {}], {{%fa{a0}, %fa{a1}, %fa{a2}, %fa{a3}}};", t * 2048);
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_F64_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r34;\n\
             add.u32 %r32, %r28, 1;\n\
             setp.lt.u32 %p4, %r32, %r34;\n",
    );
    for t in 0..4usize {
        let (a0, a1, a2, a3) = (t * 4, t * 4 + 1, t * 4 + 2, t * 4 + 3);
        if t > 0 {
            out.push_str("    add.u64 %rd10, %rd10, 2048;\n");
        }
        emit_sk4_tree_reduce_v4(&mut out, "%rd10", &format!("%fa{a0}"), &format!("%fa{a1}"), &format!("%fa{a2}"), &format!("%fa{a3}"));
        let col_off = t * 16;
        let _ = writeln!(
            out,
            "    @!%p3 bra L_F64_T{t}_DONE;\n\
             \x20   add.u32 %r30, %r5, %r3; add.u32 %r30, %r30, {col_off};\n\
             \x20   add.u32 %r29, %r6, %r28;\n\
             \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             \x20   @!%p5 bra L_F64_T{t}_S0;\n\
             \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             \x20   ld.global.f32 %fx1, [%rd11 +  0]; fma.rn.f32 %fa{a0}, %fa{a0}, %fx0, %fx1;\n\
             \x20   ld.global.f32 %fx2, [%rd11 + 32]; fma.rn.f32 %fa{a2}, %fa{a2}, %fx0, %fx2;\n\
             L_F64_T{t}_S0:\n\
             \x20   st.global.f32 [%rd11 +  0], %fa{a0};\n\
             \x20   st.global.f32 [%rd11 + 32], %fa{a2};\n\
             \x20   @!%p4 bra L_F64_T{t}_DONE;\n\
             \x20   add.u32 %r29, %r6, %r32;\n\
             \x20   cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             \x20   @!%p5 bra L_F64_T{t}_S1;\n\
             \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             \x20   ld.global.f32 %fx1, [%rd11 +  0]; fma.rn.f32 %fa{a1}, %fa{a1}, %fx0, %fx1;\n\
             \x20   ld.global.f32 %fx2, [%rd11 + 32]; fma.rn.f32 %fa{a3}, %fa{a3}, %fx0, %fx2;\n\
             L_F64_T{t}_S1:\n\
             \x20   st.global.f32 [%rd11 +  0], %fa{a1};\n\
             \x20   st.global.f32 [%rd11 + 32], %fa{a3};\n\
             L_F64_T{t}_DONE:"
        );
    }
    out.push_str("L_F64_EXIT:\n    ret;\n}\n\n");

    out
}

/// Build Ampere `sm_86` fast34 PTX with software FP8/E4M3 macros expanded.
pub fn build_sm86_fast34_ptx(cc_major: u32, cc_minor: u32) -> String {
    let body = build_body();
    let mut expanded = String::with_capacity(body.len() + 16384);
    let _ = writeln!(expanded, ".version 8.0\n.target sm_80\n.address_size 64\n");
    expanded.push_str(&body);
    crate::build_sm80_safe_fp8_fp4_ptx(&expanded, cc_major, cc_minor)
}
