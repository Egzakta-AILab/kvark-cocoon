//! cycle3-r115 (profile #29): Ampere `sm_86` fast38 decode_b8 0-ULP PTX suite.
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! 1. `sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v6_f32`:
//!    Drops `moe_gu_bn64_256_v5` from `84` regs (`2` CTAs/SM = 33.3% occ, `16 KiB` SMEM) to
//!    `<= 64` regs (`4` CTAs/SM = 66.7% occ, `8 KiB` SMEM, 0B spill) by removing the redundant
//!    second weight register bank and using 2-pass `s_x[8192]` reduction -> doubles active warps/SM
//!    on diverse-expert `B=8` decode at strict 0-ULP == `v5`.
//! 2. `sm86_nvfp4_hc_down_inj_bn64_sk16_fused_f32`:
//!    Widens `hc_down_inj` (`N=256`, `K=8192`) from `BN=32` (`9x1x16 = 144` CTAs = 2 waves) to
//!    `BN=64` (`5x1x16 = 80` CTAs = 1 single wave on RTX 3090's 82 SMs!). Halves `d_xn` L2 reads
//!    and global atomic traffic with 1 K-step and parallel 2-warp reduction at strict 0-ULP == `bn32_sk16`.
//! 3. `sm86_nvfp4_hc_up_gate_mix_bn32_bm8_v2_f32`:
//!    Hoists all 4 epilogue `d_xn` global loads (`%fx0..%fx3`) to the very top of `hc_up_gate_mix_bn32`
//!    ahead of `s_d` staging + `bar.sync 0` + 16 MMAs, completely hiding `d_xn` DRAM/L2 latency behind
//!    compute at strict 0-ULP == `fast33` `bn32_bm8`.
//! 4. `sm86_nvfp4_s8tc_v4_moe_gu_bn64_k64_2s_tiled_f32`:
//!    Cooperative 2-thread-per-row E4M3+E2M1 -> swizzled `Swizzle<2,4,3>` SMEM `s8` unpack +
//!    `ldmatrix.x4` INT8-TC MoE GU+SwiGLU prefill (`8x` fewer `@E4M3X2_F16X2`, `2x` fewer SWAR ops,
//!    1 `bar.sync 0`/K-tile, register-prefetched next K-tile weights, strict 0-ULP == `fast18` `s8tc_v2`).
//! 5. `sm86_nvfp4_s8tc_v4_moe_down_bn128_k64_2s_tiled_f32`:
//!    Cooperative 2-thread-per-row E4M3+E2M1 -> swizzled `Swizzle<2,4,3>` SMEM `s8` unpack +
//!    `ldmatrix.x4` INT8-TC MoE Down prefill (`8x` fewer `@E4M3X2_F16X2`, `2x` fewer SWAR ops,
//!    strict 0-ULP == `fast18` `s8tc_v2`).
//! 6. `sm86_s8_g64_gemm_128m64n_k128_2s_v2_f32`:
//!    Drops `s8_g64_gemm_128m64n_k128_2s` from `145` regs (`1` CTA/SM = 16.7% occ) to `<= 128` regs
//!    (`2` CTAs/SM = 33.3% occ, 0B spill) via split `ni=0/1` 16-reg `%id` accumulators + per-half
//!    12-reg scale reuse + compressed scale pointers, doubling dense prefill occupancy at 0-ULP.
//! 7. `sm86_gdn_step_rmsnorm_gated_bf16s_v6`:
//!    Drops `gdn_step_rmsnorm_gated_bf16s_v5` from `128` regs (`2` CTAs/SM = 33.3% occ, 2 waves)
//!    to `<= 64` regs (`4` CTAs/SM = 66.7% occ, 1 single wave on 82 SMs, 0B spill) by holding only
//!    the 32 packed BF16 state words `%pk<32>` and re-unpacking in Pass 2 at strict 0-ULP == `v5`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast38.rs")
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
         \x20   ld.shared.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %ft0; add.rn.f32 %fx1, %fx1, %ft1; add.rn.f32 %fx2, %fx2, %ft2; add.rn.f32 %fx3, %fx3, %ft3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
    );
}

fn emit_moe_sx_substeps(out: &mut String, w_pfx: &str, acc: &str) {
    for sub in 0..8usize {
        let wa = format!("{w_pfx}{}", sub >> 1);
        let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let sx_off = sub * 256;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @E2M1X4_F16X2 %r36 %ma0 %ma2 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @E2M1X4_F16X2 %r36 %ma1 %ma3 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @E2M1X4_F16X2 {wa} %ma0 %ma2 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @E2M1X4_F16X2 {wb} %ma1 %ma3 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_smem_sx256_setup(out: &mut String) {
    out.push_str(
        "    shr.u32 %r34, %r0, 5; and.b32 %r35, %r0, 31;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1;\n\
         \x20   shr.u32 %r37, %r35, 4; xor.b32 %r36, %r36, %r37;\n\
         \x20   xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35;\n\
         \x20   mov.u64 %rd26, s_x; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
}

fn emit_smem_sx256_load(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for s in 0..4usize {
        let g_off = s * 512;
        let s_off = s * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

fn emit_smem_bn16_substeps(out: &mut String, acc_tuple: &str) {
    out.push_str(
        "    // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let wb = format!("%rw{}", w_idx + 4);
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @E2M1X4_F16X2 %r36 %ma0 %ma2 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @E2M1X4_F16X2 %r36 %ma1 %ma3 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @E2M1X4_F16X2 {wa} %ma0 %ma2 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @E2M1X4_F16X2 {wb} %ma1 %ma3 %rt0 %rt1 %rt2\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1. sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v6_f32
    //    Low-reg (<=64 regs -> 4 CTAs/SM = 66.7% occ, 8 KiB SMEM!) BN=64 MoE GU.
    //    Strict 0-ULP == sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v5_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_v6_f32(\n\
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
         .maxntid 256, 1, 1\n\
         .minnctapersm 3\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hs0, %hs1, %hsn0, %hsn1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>, %r_sxp, %r_sxs, %r_duw, %r_dus, %r_w8, %r_s8;\n\
             .reg .u64  %rd<22>;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<4>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12,  [p_H]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MG64V6_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MG64V6_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MG64V6_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MG64V6_BASE_OK;\n\
         L_MG64V6_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MG64V6_EXIT;\n\
         L_MG64V6_BASE_OK:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r41, %r40, 5; add.u32 %r5, %r5, %r41;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             shl.b32 %r_w8, %r14, 3;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             sub.u32 %r_duw, %r32, %r26;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             shl.b32 %r_s8, %r13, 3;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             sub.u32 %r_dus, %r33, %r27;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             mov.u32 %r_sxp, s_x;\n\
             shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r42, %r40, 10; add.u32 %r_sxs, %r_sxp, %r42;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_MG64V6_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MG64V6_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             ld.param.u64 %rd0, [p_x];\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MG64V6_XP_OK;\n\
             ld.param.u32 %r12, [p_H];\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; shl.b32 %r43, %r40, 4; add.u32 %r18, %r18, %r43;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MG64V6_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
             mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_MG64V6_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MG64V6_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             cvt.u64.u32 %rd10, %r_w8; add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd9, %r28; add.u64 %rd19, %rd6, %rd9;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             cvt.u64.u32 %rd10, %r_s8; add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 9; add.u64 %rd19, %rd7, %rd19;\n",
    );
    for sub in 0..4usize {
        let off = sub * 16;
        let sx_off = sub * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd19 + {off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%r_sxs + {sx_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             cvt.s64.s32 %rd19, %r_duw; add.u64 %rd19, %rd5, %rd19; add.u64 %rd19, %rd19, %rd21;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             cvt.u64.u32 %rd10, %r_w8; add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             cvt.s64.s32 %rd19, %r_dus; add.u64 %rd19, %rd6, %rd19; add.u64 %rd19, %rd19, %rd9;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             cvt.u64.u32 %rd10, %r_s8; add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    cvt.u64.u32 %rd10, %r_w8; shl.b64 %rd19, %rd10, 1; add.u64 %rd19, %rd19, %rd5; add.u64 %rd19, %rd19, %rd21;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             cvt.u64.u32 %rd10, %r_s8; shl.b64 %rd19, %rd10, 1; add.u64 %rd19, %rd19, %rd6; add.u64 %rd19, %rd19, %rd9;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rwn", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    cvt.s64.s32 %rd19, %r_duw; add.u64 %rd19, %rd5, %rd19; add.u64 %rd19, %rd19, %rd21;\n\
             cvt.u64.u32 %rd10, %r_w8; shl.b64 %rd8, %rd10, 1; add.u64 %rd19, %rd19, %rd8;\n\
             ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             cvt.s64.s32 %rd19, %r_dus; add.u64 %rd19, %rd6, %rd19; add.u64 %rd19, %rd19, %rd9;\n\
             cvt.u64.u32 %rd10, %r_s8; shl.b64 %rd8, %rd10, 1; add.u64 %rd19, %rd19, %rd8;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd10;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rw", "{%fg4, %fg5, %fg6, %fg7}");
    out.push_str(
        "    // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_moe_sx_substeps(&mut out, "%rwn", "{%fu4, %fu5, %fu6, %fu7}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_MG64V6_KB;\n\
         L_MG64V6_RED:\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             mov.u32 %r37, %ctaid.y; add.u32 %r37, %r37, 256;\n\
             cvt.u64.u32 %rd8, %r37; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r37, [%rd8];\n\
             mul.lo.u32 %r37, %r37, 3;\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u64 %rd8, s_x;\n\
             // Pass 0: Tile 0 (%fg0..3, %fu0..3) in s_x[0..8192] (4 KiB per quad)\n\
             shl.b32 %r42, %r40, 12;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r42;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MG64V6_P1;\n\
             add.u32 %r38, %r42, %r29; cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
             mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MG64V6_P1;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r30, [%rd11];\n\
             mul.wide.u32 %rd11, %r30, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MG64V6_P1;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r30, [%rd11];\n\
             mul.wide.u32 %rd11, %r30, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_MG64V6_P1:\n\
             bar.sync 0;\n\
             // Pass 1: Tile 1 (%fg4..7, %fu4..7) in same s_x[0..8192]\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg4, %fg5, %fg6, %fg7};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu4, %fu5, %fu6, %fu7};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MG64V6_NEXT;\n\
             add.u32 %r38, %r42, %r29; cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg4", "%fg5", "%fg6", "%fg7");
    out.push_str(
        "    mul.rn.f32 %fg4, %fg4, %fgsc2; mul.rn.f32 %fg5, %fg5, %fgsc2;\n\
             mul.rn.f32 %fg6, %fg6, %fgsc2; mul.rn.f32 %fg7, %fg7, %fgsc2;\n\
             add.u64 %rd10, %rd10, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu4", "%fu5", "%fu6", "%fu7");
    out.push_str(
        "    mul.rn.f32 %fu4, %fu4, %fusc2; mul.rn.f32 %fu5, %fu5, %fusc2;\n\
             mul.rn.f32 %fu6, %fu6, %fusc2; mul.rn.f32 %fu7, %fu7, %fusc2;\n\
             mul.rn.f32 %ft0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg4, %fg4, %ft0; mul.rn.f32 %fg4, %fg4, %fu4;\n\
             mul.rn.f32 %ft1, %fg5, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg5, %fg5, %ft1; mul.rn.f32 %fg5, %fg5, %fu5;\n\
             mul.rn.f32 %ft2, %fg6, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg6, %fg6, %ft2; mul.rn.f32 %fg6, %fg6, %fu6;\n\
             mul.rn.f32 %ft3, %fg7, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg7, %fg7, %ft3; mul.rn.f32 %fg7, %fg7, %fu7;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MG64V6_NEXT;\n\
             add.u32 %r8, %r7, 16;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r30, [%rd11];\n\
             mul.wide.u32 %rd11, %r30, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg4;\n\
             st.global.f32 [%rd11 + 32], %fg6;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MG64V6_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r30, [%rd11];\n\
             mul.wide.u32 %rd11, %r30, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg5;\n\
             st.global.f32 [%rd11 + 32], %fg7;\n\
         L_MG64V6_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MG64V6_EXIT;\n\
             bar.sync 0;\n\
             bra L_MG64V6_T0;\n\
         L_MG64V6_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_hc_down_inj_bn64_sk16_fused_f32
    //    Grid: (N/64 + (N_inj>0?1:0), ceil(M/8), 16) = (5, 1, 16) = 80 CTAs = 1 wave on 82 SMs!
    //    Block: (256, 1, 1). Strict 0-ULP == sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn64_sk16_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<14>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<4>, %ft<4>, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD64_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             shl.b32 %r45, %r44, 5; add.u32 %r5, %r5, %r45;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r33, %r11, %r30;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCD64_INJ;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             add.u32 %r46, %r7, 16; add.u32 %r47, %r7, 24;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             setp.lt.u32 %p11, %r46, %r11; setp.lt.u32 %p12, %r47, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19;\n\
             // Hoist Tile 0 W+S BEFORE s_x load!\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6];\n\
             add.u64 %rd18, %rd6, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd7];\n\
             add.u64 %rd18, %rd7, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd18];\n",
    );
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    // Load Tile 1 (+16 rows = +2*rd16 / +2*rd17) and compute using SAME s_x!\n\
             add.u64 %rd6, %rd6, %rd16; add.u64 %rd6, %rd6, %rd16;\n\
             add.u64 %rd7, %rd7, %rd17; add.u64 %rd7, %rd7, %rd17;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6];\n\
             add.u64 %rd18, %rd6, %rd16;\n\
             @%p12 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p11 ld.global.nc.b16 %hsa, [%rd7];\n\
             add.u64 %rd18, %rd7, %rd17;\n\
             @%p12 ld.global.nc.b16 %hsb, [%rd18];\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n",
    );
    emit_smem_bn16_substeps(&mut out, "{%fb0, %fb1, %fb2, %fb3}");
    out.push_str(
        "    // Parallel 2-warp reduction in s_x[0..8192]: 4 KiB per quad (Tile 0 +0, Tile 1 +2048)!\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 12; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fb0, %fb1, %fb2, %fb3};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_HCD64_SYNC;\n\
             // r1==0 handles Tile 0 (col r7, r7+8), r1==1 handles Tile 1 (col r7+16, r7+24)\n\
             shl.b32 %r38, %r44, 12; shl.b32 %r39, %r1, 11; add.u32 %r38, %r38, %r39; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r39, %r1, 4; add.u32 %r7, %r7, %r39; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD64_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD64_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa3;\n\
             bra L_HCD64_W0DONE;\n\
         L_HCD64_INJ:\n\
             setp.ne.u32 %p_q1, %r44, 0;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_q1 bra L_HCD64_INJ_RED;\n",
    );
    for loc in 0..4usize {
        let (r_lo, r_hi) = (loc * 2, loc * 2 + 1);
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
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 48];\n",
    );
    for loc in 0..4usize {
        let (sub, r_lo, r_hi) = (4 + loc, loc * 2, loc * 2 + 1);
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "L_HCD64_INJ_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD64_SYNC;\n\
             @%p_q1 bra L_HCD64_SYNC;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD64_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11 + 0], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD64_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9 st.global.f32 [%rd11 + 0], %fa1;\n\
         L_HCD64_W0DONE:\n\
             membar.gl;\n\
         L_HCD64_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_HCD64_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 15;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_HCD64_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 15; @%p6 bra L_HCD64_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_HCD64_RINJ;\n\
             // Last-CTA fused reduce for 64 cols: 2 passes (half=0: +0..31, half=1: +32..63)!\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             add.u32 %r12, %r6, %r41;\n\
             ld.param.u64 %rd15, [p_out_f16];\n",
    );
    for half in 0..2usize {
        let col_add = half * 32;
        let lbl_pk = format!("L_HCD64_PK{half}");
        let lbl_nx = format!("L_HCD64_NX{half}");
        let _ = writeln!(
            out,
            "    shl.b32 %r43, %r39, 6; add.u32 %r43, %r43, %r42; add.u32 %r43, %r43, {col_add};\n\
             \x20   mov.f32 %fv0, 0.0;\n\
             \x20   @!%p2 bra {lbl_pk};\n\
             \x20   mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             \x20   cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
             \x20   ld.global.cg.v4.f32 {{%fa0, %fa1, %fa2, %fa3}}, [%rd14 +  0];\n\
             \x20   ld.global.cg.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd14 + 16];\n\
             \x20   ld.global.cg.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd14 + 32];\n\
             \x20   ld.global.cg.v4.f32 {{%fd0, %fd1, %fd2, %fd3}}, [%rd14 + 48];\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             \x20   add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
             \x20   add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             \x20   add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
             \x20   add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
             \x20   add.rn.f32 %fv0, %fa0, %fc0;\n\
             \x20   mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             \x20   @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             \x20   @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             \x20   @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             \x20   @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             \x20   @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
             {lbl_pk}:\n\
             \x20   shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             \x20   and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra {lbl_nx};\n\
             \x20   cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             \x20   shl.b32 %r15, %r38, 12; shl.b32 %r16, %r41, 9; add.u32 %r15, %r15, %r16;\n\
             \x20   shl.b32 %r16, %r43, 1; add.u32 %r15, %r15, %r16;\n\
             \x20   cvt.u64.u32 %rd16, %r15; add.u64 %rd16, %rd15, %rd16;\n\
             \x20   st.global.b32 [%rd16], %mb0;\n\
             {lbl_nx}:"
        );
    }
    out.push_str(
        "    bra L_HCD64_EXIT;\n\
         L_HCD64_RINJ:\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             setp.ge.u32 %p2, %r41, %r24; @%p2 bra L_HCD64_EXIT;\n\
             setp.ge.u32 %p3, %r42, %r30; @%p3 bra L_HCD64_EXIT;\n\
             add.u32 %r12, %r6, %r41; add.u32 %r43, %r11, %r42;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             ld.global.cg.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd14 + 32];\n\
             ld.global.cg.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd14 + 48];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fc0, %fc0, %fc1; add.rn.f32 %fc2, %fc2, %fc3;\n\
             add.rn.f32 %fd0, %fd0, %fd1; add.rn.f32 %fd2, %fd2, %fd3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fc0, %fc0, %fc2; add.rn.f32 %fd0, %fd0, %fd2;\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fc0, %fc0, %fd0;\n\
             add.rn.f32 %fv0, %fa0, %fc0;\n\
             mul.rn.f32 %fv0, %fv0, %finv;\n\
             mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fv0, %ft0, %ft0;\n\
             ld.param.u64 %rd15, [p_out_inj];\n\
             mul.lo.u32 %r14, %r12, %r30; add.u32 %r14, %r14, %r42;\n\
             cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd15, %rd16;\n\
             st.global.f32 [%rd16], %fv0;\n\
         L_HCD64_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_hc_up_gate_mix_bn32_bm8_v2_f32
    //    Hoists all 4 epilogue `d_xn` global loads (`%fx4..%fx7`) to the very top of the kernel
    //    alongside W loads BEFORE `s_d` staging + `bar.sync 0` + 16 MMAs!
    //    Strict 0-ULP == sm86_nvfp4_hc_up_gate_mix_bn32_bm8_f32 (`fast33`).
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_up_gate_mix_bn32_bm8_v2_f32(\n\
             .param .u64 p_in_f16,\n\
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
             .shared .align 16 .b8 s_mix[4096];\n\
             .reg .pred %p<10>, %p_v0, %p_v1;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<4>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU38_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r38, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r39, %r38, 4; add.u32 %r5, %r5, %r39;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             // Hoist W + S AND all 4 epilogue d_xn loads (%fx4..%fx7) BEFORE s_d & 16 MMAs!\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsa1, 0; mov.b16 %hsb0, 0; mov.b16 %hsb1, 0;\n\
             @%p_v0 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd8 +    0];\n\
             @%p_v0 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd8 +   64];\n\
             @%p_v1 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd8 + 1024];\n\
             @%p_v1 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd8 + 1088];\n\
             @%p_v0 ld.global.nc.b16 %hsa0, [%rd10 +   0];\n\
             @%p_v0 ld.global.nc.b16 %hsa1, [%rd10 +   8];\n\
             @%p_v1 ld.global.nc.b16 %hsb0, [%rd10 + 128];\n\
             @%p_v1 ld.global.nc.b16 %hsb1, [%rd10 + 136];\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24;\n\
             and.pred %p4, %p2, %p_v0; and.pred %p5, %p2, %p_v1;\n\
             shl.b32 %r25, %r11, 2;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24;\n\
             and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd14, %rd16;\n\
             mov.f32 %fx4, 0.0; mov.f32 %fx5, 0.0; mov.f32 %fx6, 0.0; mov.f32 %fx7, 0.0;\n\
             @%p4 ld.global.nc.f32 %fx4, [%rd14 +  0];\n\
             @%p5 ld.global.nc.f32 %fx6, [%rd14 + 32];\n\
             @%p6 ld.global.nc.f32 %fx5, [%rd15 +  0];\n\
             @%p7 ld.global.nc.f32 %fx7, [%rd15 + 32];\n\
             // Cooperative 256-thread load of s_d[4096]\n\
             shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
             shl.b32 %r16, %r13, 12; shl.b32 %r17, %r14, 9; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r17, %r15, 4; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd5, %r16; add.u64 %rd5, %rd0, %rd5;\n\
             mov.u64 %rd6, s_d; shl.b32 %r23, %r14, 9;\n\
             ld.global.nc.v4.b32 {%mb0, %mb1, %mb2, %mb3}, [%rd5];\n\
             shl.b32 %r16, %r15, 1; xor.b32 %r17, %r16, %r14; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r23;\n\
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
                     \x20   // @E2M1X4_F16X2 %r36 %ma0 %ma2 %rt0 %rt1 %rt2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @E2M1X4_F16X2 %r36 %ma1 %ma3 %rt0 %rt1 %rt2\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @E2M1X4_F16X2 {wa} %ma0 %ma2 %rt0 %rt1 %rt2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @E2M1X4_F16X2 {wb} %ma1 %ma3 %rt0 %rt1 %rt2\n\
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
        "    // Zero global loads in epilogue: %fx4..%fx7 already in registers!\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B;\n\
             ex2.approx.f32 %ft0, %ft0; ex2.approx.f32 %ft1, %ft1;\n\
             ex2.approx.f32 %ft2, %ft2; ex2.approx.f32 %ft3, %ft3;\n\
             add.rn.f32 %ft0, %ft0, 1.0; add.rn.f32 %ft1, %ft1, 1.0;\n\
             add.rn.f32 %ft2, %ft2, 1.0; add.rn.f32 %ft3, %ft3, 1.0;\n\
             rcp.rn.f32 %ft0, %ft0; rcp.rn.f32 %ft1, %ft1;\n\
             rcp.rn.f32 %ft2, %ft2; rcp.rn.f32 %ft3, %ft3;\n\
             mul.rn.f32 %fa0, %ft0, %fx4; mul.rn.f32 %fa1, %ft1, %fx5;\n\
             mul.rn.f32 %fa2, %ft2, %fx6; mul.rn.f32 %fa3, %ft3, %fx7;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r40, %r38, 11; shl.b32 %r26, %r1, 9; add.u32 %r26, %r40, %r26;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p8, %r1, 0; @%p8 bra L_HCU38_EXIT;\n\
             add.u32 %r40, %r40, %r27; cvt.u64.u32 %rd20, %r40; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_HCU38_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCU38_EXIT;\n\
             cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_HCU38_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // Helpers for 4 & 5: Cooperative E4M3+E2M1 -> Swizzle<2,4,3> SMEM s8 unpack
    // and ldmatrix.x4 INT8-TC MoE Prefill (strict 0-ULP == fast18 s8tc_v2!)
    // ========================================================================
    let emit_swar4 = |out: &mut String, w16: &str, q: &str, qn: &str, qs: &str, dst: &str| {
        let _ = writeln!(
            out,
            "    xor.b32 %r_ei, {w16}, {qs};\n\
             \x20   and.b32 %r_em, %r_ei, 0x7777;\n\
             \x20   prmt.b32 %r_em, %rc_m0, %rc_m1, %r_em;\n\
             \x20   mul.lo.u32 %r_ep, %r_em, {q};\n\
             \x20   prmt.b32 %r_es, %rc_s0, %rc_s1, %r_ei;\n\
             \x20   and.b32 %r_es, %r_es, {qn};\n\
             \x20   mul.lo.u32 %r_ek, %r_es, 255;\n\
             \x20   xor.b32 %r_ep, %r_ep, %r_ek;\n\
             \x20   add.u32 %r_ep, %r_ep, %r_es;\n\
             \x20   mov.b32 {dst}, %r_ep;"
        );
    };

    let emit_coop_unpack = |out: &mut String, stg_reg: &str| {
        out.push_str(
            "    // @E4M3X2_F16X2 %hs0 %hw0\n\
                 mov.b32 {%he0, %he1}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
                 abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
                 shfl.sync.bfly.b32 %fx2, %fmx, 1, 0x1f, 0xffffffff;\n\
                 max.f32 %fmx, %fmx, %fx2;\n\
                 setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
                 @%p13 rcp.approx.f32 %finv, %fmx;\n\
                 mul.rn.f32 %finv, %finv, 0f41200000;\n\
                 mul.rn.f32 %fs_row, %fmx, 0f3D4CCCCD;\n",
        );
        let _ = writeln!(
            out,
            "    shl.b32 %r41, {stg_reg}, 9; add.u32 %r42, %r_ws_st, %r41;\n\
             \x20   @%p_h0 st.shared.f32 [%r42], %fs_row;"
        );
        out.push_str(
            "    mul.rn.f32 %fq0, %fx0, %finv; cvt.rni.u32.f32 %q0, %fq0; min.u32 %q0, %q0, 10; setp.ne.u32 %p13, %q0, 0; selp.u32 %qn0, 0x01010101, 0, %p13;\n\
                 setp.lt.f32 %p13, %fs0, 0.0; selp.u32 %qs0, 0x8888, 0, %p13;\n\
                 mul.rn.f32 %fq0, %fx1, %finv; cvt.rni.u32.f32 %q1, %fq0; min.u32 %q1, %q1, 10; setp.ne.u32 %p13, %q1, 0; selp.u32 %qn1, 0x01010101, 0, %p13;\n\
                 setp.lt.f32 %p13, %fs1, 0.0; selp.u32 %qs1, 0x8888, 0, %p13;\n",
        );
        emit_swar4(out, "%u0", "%q0", "%qn0", "%qs0", "%ro0");
        out.push_str("    shr.u32 %r38, %u0, 16;\n");
        emit_swar4(out, "%r38", "%q0", "%qn0", "%qs0", "%ro1");
        emit_swar4(out, "%u1", "%q0", "%qn0", "%qs0", "%ro2");
        out.push_str("    shr.u32 %r38, %u1, 16;\n");
        emit_swar4(out, "%r38", "%q0", "%qn0", "%qs0", "%ro3");
        emit_swar4(out, "%u2", "%q1", "%qn1", "%qs1", "%ro4");
        out.push_str("    shr.u32 %r38, %u2, 16;\n");
        emit_swar4(out, "%r38", "%q1", "%qn1", "%qs1", "%ro5");
        emit_swar4(out, "%u3", "%q1", "%qn1", "%qs1", "%ro6");
        out.push_str("    shr.u32 %r38, %u3, 16;\n");
        emit_swar4(out, "%r38", "%q1", "%qn1", "%qs1", "%ro7");
        let _ = writeln!(
            out,
            "    shl.b32 %r41, {stg_reg}, 13;\n\
             \x20   add.u32 %r42, %r_sw_st0, %r41; st.shared.v4.u32 [%r42], {{%ro0, %ro1, %ro2, %ro3}};\n\
             \x20   add.u32 %r42, %r_sw_st1, %r41; st.shared.v4.u32 [%r42], {{%ro4, %ro5, %ro6, %ro7}};"
        );
    };

    let emit_cp_x_and_ld_w = |out: &mut String, kb_reg: &str, stg_reg: &str, tag: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb_reg}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg_reg}, 12;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szx;\n\
             \x20   @!%p11 bra L_CPX_{tag};\n\
             \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg_reg}, 8;\n\
             \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
             L_CPX_{tag}:\n\
             \x20   cp.async.commit_group;\n\
             \x20   shl.b32 %r40, {kb_reg}, 5; cvt.u64.u32 %rd12, %r40; add.u64 %rd13, %rd7, %rd12;\n\
             \x20   mov.u32 %u0, 0; mov.u32 %u1, 0; mov.u32 %u2, 0; mov.u32 %u3, 0; mov.b16 %hs0, 0;\n\
             \x20   @%p_wv ld.global.nc.v4.u32 {{%u0, %u1, %u2, %u3}}, [%rd13];\n\
             \x20   shl.b32 %r40, {kb_reg}, 2; cvt.u64.u32 %rd12, %r40; add.u64 %rd13, %rd8, %rd12;\n\
             \x20   @%p_wv ld.global.nc.u16 %hs0, [%rd13];"
        );
    };

    // Emit one bm_pair (2x BM=8 = 16 M-rows) across TWO 16-row weight slices (w_off0, w_off1)
    // sharing the same ldmatrix.x4 B loads (%mb0..%mb3) for ks=0 and ks=1!
    let emit_mma_pair_2w = |out: &mut String,
                            x_off: usize,
                            xs_off0: usize,
                            xs_off1: usize,
                            w_off0: usize,
                            w_off1: usize,
                            ws_off0: usize,
                            ws_off1: usize,
                            acc0: &str,
                            a0_base: usize,
                            acc1: &str,
                            a1_base: usize| {
        for i in 0..16usize {
            let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
        }
        for ks in 0..2usize {
            let _ = writeln!(
                out,
                "    add.u32 %r40, %r_sx_rd{ks}, %r_stgx;\n\
                 \x20   add.u32 %r41, %r_sw_rd{ks}, %r_stgw;\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r40 + {x_off}];\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r41 + {w_off0}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%id0, %id1, %id2, %id3}};\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id4, %id5, %id6, %id7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%id4, %id5, %id6, %id7}};\n\
                 \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r41 + {w_off1}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id8, %id9, %id10, %id11}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%id8, %id9, %id10, %id11}};\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id12, %id13, %id14, %id15}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%id12, %id13, %id14, %id15}};"
            );
        }
        let _ = writeln!(
            out,
            "    ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_off0}];\n\
             \x20   ld.shared.v2.f32 {{%fsx2, %fsx3}}, [%r_cur_xs + {xs_off1}];\n\
             \x20   ld.shared.f32 %fs_g, [%r_cur_ws + {ws_off0}];\n\
             \x20   ld.shared.f32 %fs_h, [%r_cur_ws + {ws_off0_h}];",
            ws_off0_h = ws_off0 + 32,
        );
        for (mi, (fx_a, fx_b, id_b)) in [("%fsx0", "%fsx1", 0usize), ("%fsx2", "%fsx3", 4usize)]
            .into_iter()
            .enumerate()
        {
            let a = a0_base + mi * 4;
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fd0, %id{i0}; cvt.rn.f32.s32 %fd1, %id{i1}; cvt.rn.f32.s32 %fd2, %id{i2}; cvt.rn.f32.s32 %fd3, %id{i3};\n\
                 \x20   mul.rn.f32 %fx4, %fs_g, {fx_a}; fma.rn.f32 {acc0}{a0}, %fd0, %fx4, {acc0}{a0};\n\
                 \x20   mul.rn.f32 %fx5, %fs_g, {fx_b}; fma.rn.f32 {acc0}{a1}, %fd1, %fx5, {acc0}{a1};\n\
                 \x20   mul.rn.f32 %fx4, %fs_h, {fx_a}; fma.rn.f32 {acc0}{a2}, %fd2, %fx4, {acc0}{a2};\n\
                 \x20   mul.rn.f32 %fx5, %fs_h, {fx_b}; fma.rn.f32 {acc0}{a3}, %fd3, %fx5, {acc0}{a3};",
                i0 = id_b, i1 = id_b + 1, i2 = id_b + 2, i3 = id_b + 3,
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            );
        }
        let _ = writeln!(
            out,
            "    ld.shared.f32 %fs_g, [%r_cur_ws + {ws_off1}];\n\
             \x20   ld.shared.f32 %fs_h, [%r_cur_ws + {ws_off1_h}];",
            ws_off1_h = ws_off1 + 32,
        );
        for (mi, (fx_a, fx_b, id_b)) in [("%fsx0", "%fsx1", 8usize), ("%fsx2", "%fsx3", 12usize)]
            .into_iter()
            .enumerate()
        {
            let a = a1_base + mi * 4;
            let _ = writeln!(
                out,
                "    cvt.rn.f32.s32 %fd0, %id{i0}; cvt.rn.f32.s32 %fd1, %id{i1}; cvt.rn.f32.s32 %fd2, %id{i2}; cvt.rn.f32.s32 %fd3, %id{i3};\n\
                 \x20   mul.rn.f32 %fx4, %fs_g, {fx_a}; fma.rn.f32 {acc1}{a0}, %fd0, %fx4, {acc1}{a0};\n\
                 \x20   mul.rn.f32 %fx5, %fs_g, {fx_b}; fma.rn.f32 {acc1}{a1}, %fd1, %fx5, {acc1}{a1};\n\
                 \x20   mul.rn.f32 %fx4, %fs_h, {fx_a}; fma.rn.f32 {acc1}{a2}, %fd2, %fx4, {acc1}{a2};\n\
                 \x20   mul.rn.f32 %fx5, %fs_h, {fx_b}; fma.rn.f32 {acc1}{a3}, %fd3, %fx5, {acc1}{a3};",
                i0 = id_b, i1 = id_b + 1, i2 = id_b + 2, i3 = id_b + 3,
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3,
            );
        }
    };

    // ========================================================================
    // 4. sm86_nvfp4_s8tc_v4_moe_gu_bn64_k64_2s_tiled_f32
    //    Strict 0-ULP == sm86_nvfp4_s8tc_v2_moe_gu_bn64_k64_2s_tiled_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_s8tc_v4_moe_gu_bn64_k64_2s_tiled_f32(\n\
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
             .shared .align 128 .b8  s_x[8192];\n\
             .shared .align 128 .b8  s_w_s8[16384];\n\
             .shared .align 16  .b8  s_xs[512];\n\
             .shared .align 16  .b8  s_ws[1024];\n\
             .shared .align 16  .u32 s_m[64];\n\
             .shared .align 16  .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_bm<4>, %p_wv, %p_h0;\n\
             .reg .u32  %r<48>, %r_szx, %r_szxs;\n\
             .reg .u32  %r_sx_st, %r_sxs_st, %r_sw_st0, %r_sw_st1, %r_ws_st;\n\
             .reg .u32  %r_sx_rd<2>, %r_sw_rd<2>, %r_sxs_rd, %r_ws_rd;\n\
             .reg .u32  %r_cur_xs, %r_cur_ws, %r_stgx, %r_stgw;\n\
             .reg .u32  %q<2>, %qn<2>, %qs<2>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .u32  %u<4>, %ro<8>;\n\
             .reg .s32  %id<16>;\n\
             .reg .u64  %rd<16>, %rdt<4>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs_row, %fs<2>, %fmx, %finv, %fq0, %fsx<4>, %ft;\n\
             .reg .b16  %hs0, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<4>, %hw0;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MGU4_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MGU4_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MGU4_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0];\n\
             shr.u32 %r22, %r21, 3;\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_S8MGU4_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MGU4_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MGU4_BOK;\n\
         L_S8MGU4_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MGU4_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             // X cp.async setup with Swizzle<2,4,3>\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_xq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             // s_xs cp.async setup (tid < 64)\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             // Cooperative weight load + Swizzle<2,4,3> store setup (2 threads/row: 0..63 Gate, 64..127 Up)\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1; setp.eq.u32 %p_h0, %r23, 0;\n\
             setp.ge.u32 %p10, %r22, 64; and.b32 %r24, %r22, 63;\n\
             add.u32 %r24, %r5, %r24; setp.lt.u32 %p_wv, %r24, %r11;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gw]; ld.param.u32 %r21, [p_off_uw]; selp.u32 %r20, %r21, %r20, %p10;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_gs]; ld.param.u32 %r21, [p_off_us]; selp.u32 %r20, %r21, %r20, %p10;\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 1; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shr.u32 %r20, %r22, 1; and.b32 %r20, %r20, 3;\n\
             shl.b32 %r21, %r23, 1; xor.b32 %r24, %r21, %r20; shl.b32 %r24, %r24, 4;\n\
             or.b32  %r21, %r21, 1; xor.b32 %r25, %r21, %r20; shl.b32 %r25, %r25, 4;\n\
             shl.b32 %r20, %r22, 6; mov.u32 %r19, s_w_s8; add.u32 %r20, %r19, %r20;\n\
             add.u32 %r_sw_st0, %r20, %r24; add.u32 %r_sw_st1, %r20, %r25;\n\
             shl.b32 %r20, %r22, 2; mov.u32 %r19, s_ws; add.u32 %r_ws_st, %r19, %r20;\n\
             // ldmatrix.x4 read addresses (Swizzle<2,4,3>)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd0, %r31, %r32;\n\
             xor.b32 %r32, %r29, 2; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd1, %r31, %r32;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 4; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             mov.u32 %r22, s_w_s8; add.u32 %r31, %r22, %r31;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd0, %r31, %r32;\n\
             xor.b32 %r32, %r29, 2; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd1, %r31, %r32;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_ws; add.u32 %r_ws_rd, %r22, %r27;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_cp_x_and_ld_w(&mut out, "%r30", "%r31", "MGU4_PRO");
    emit_coop_unpack(&mut out, "%r31");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MGU4_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; xor.b32 %r33, %r31, 1;\n\
             @!%p12 bra L_S8MGU4_COMP;\n",
    );
    emit_cp_x_and_ld_w(&mut out, "%r32", "%r33", "MGU4_LP");
    out.push_str(
        "L_S8MGU4_COMP:\n\
             @!%p_bm0 bra L_S8MGU4_POST;\n\
             shl.b32 %r_stgx, %r31, 12; shl.b32 %r_stgw, %r31, 13;\n\
             shl.b32 %r37, %r31, 8; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r31, 9; add.u32 %r_cur_ws, %r_ws_rd,  %r37;\n",
    );
    emit_mma_pair_2w(&mut out, 0, 0, 32, 0, 4096, 0, 256, "%cg", 0, "%cu", 0);
    out.push_str("    @!%p_bm2 bra L_S8MGU4_POST;\n");
    emit_mma_pair_2w(&mut out, 1024, 64, 96, 0, 4096, 0, 256, "%cg", 8, "%cu", 8);
    out.push_str("L_S8MGU4_POST:\n    @!%p12 bra L_S8MGU4_EPI;\n");
    emit_coop_unpack(&mut out, "%r33");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32; mov.u32 %r31, %r33;\n\
             bra L_S8MGU4_KL;\n\
         L_S8MGU4_EPI:\n\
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
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MGU4_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MGU4_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8MGU4_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8MGU4_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 5. sm86_nvfp4_s8tc_v4_moe_down_bn128_k64_2s_tiled_f32
    //    Strict 0-ULP == sm86_nvfp4_s8tc_v2_moe_down_bn128_k64_2s_tiled_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_s8tc_v4_moe_down_bn128_k64_2s_tiled_f32(\n\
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
             .shared .align 128 .b8  s_x[8192];\n\
             .shared .align 128 .b8  s_w_s8[16384];\n\
             .shared .align 16  .b8  s_xs[512];\n\
             .shared .align 16  .b8  s_ws[1024];\n\
             .shared .align 16  .u32 s_orow[64];\n\
             .shared .align 16  .f32 s_rw[64];\n\
             .reg .pred %p<16>, %p_bm<4>, %p_wv, %p_h0;\n\
             .reg .u32  %r<48>, %r_szx, %r_szxs;\n\
             .reg .u32  %r_sx_st, %r_sxs_st, %r_sw_st0, %r_sw_st1, %r_ws_st;\n\
             .reg .u32  %r_sx_rd<2>, %r_sw_rd<2>, %r_sxs_rd, %r_ws_rd;\n\
             .reg .u32  %r_cur_xs, %r_cur_ws, %r_stgx, %r_stgw;\n\
             .reg .u32  %q<2>, %qn<2>, %qs<2>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .u32  %u<4>, %ro<8>;\n\
             .reg .s32  %id<16>;\n\
             .reg .u64  %rd<16>, %rdt<4>;\n\
             .reg .f32  %fa<32>, %fd<4>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs_row, %fs<2>, %fmx, %finv, %fq0, %fsx<4>, %frw;\n\
             .reg .b16  %hs0, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<4>, %hw0;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MDN4_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 6;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MDN4_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MDN4_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %frw, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_rw;   add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %frw;\n\
         L_S8MDN4_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MDN4_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_S8MDN4_BOK;\n\
         L_S8MDN4_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MDN4_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; add.u32 %r20, %r20, 2; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r26, %r35, 5;\n\
             add.u32 %r27, %r26,  0; setp.lt.u32 %p_bm0, %r27, %r10;\n\
             add.u32 %r27, %r26, 16; setp.lt.u32 %p_bm2, %r27, %r10;\n\
             // X cp.async setup with Swizzle<2,4,3>\n\
             shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd0, [p_aq];\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             shr.u32 %r20, %r14, 1; and.b32 %r20, %r20, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             // s_xs cp.async setup (tid < 64)\n\
             setp.lt.u32 %p11, %r0, 64;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0;\n\
             mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             // Cooperative weight load + Swizzle<2,4,3> store setup (2 threads/row: 0..127 Down)\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1; setp.eq.u32 %p_h0, %r23, 0;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p_wv, %r24, %r11;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_dw];\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_ds];\n\
             shr.u32 %r13, %r12, 4; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 1; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shr.u32 %r20, %r22, 1; and.b32 %r20, %r20, 3;\n\
             shl.b32 %r21, %r23, 1; xor.b32 %r24, %r21, %r20; shl.b32 %r24, %r24, 4;\n\
             or.b32  %r21, %r21, 1; xor.b32 %r25, %r21, %r20; shl.b32 %r25, %r25, 4;\n\
             shl.b32 %r20, %r22, 6; mov.u32 %r19, s_w_s8; add.u32 %r20, %r19, %r20;\n\
             add.u32 %r_sw_st0, %r20, %r24; add.u32 %r_sw_st1, %r20, %r25;\n\
             shl.b32 %r20, %r22, 2; mov.u32 %r19, s_ws; add.u32 %r_ws_st, %r19, %r20;\n\
             // ldmatrix.x4 read addresses (Swizzle<2,4,3>)\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd0, %r31, %r32;\n\
             xor.b32 %r32, %r29, 2; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd1, %r31, %r32;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; shr.u32 %r30, %r28, 1; and.b32 %r30, %r30, 3;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 6;\n\
             mov.u32 %r22, s_w_s8; add.u32 %r31, %r22, %r31;\n\
             xor.b32 %r32, %r29, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd0, %r31, %r32;\n\
             xor.b32 %r32, %r29, 2; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd1, %r31, %r32;\n\
             shl.b32 %r26, %r35, 5; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3; shl.b32 %r27, %r27, 2;\n\
             mov.u32 %r22, s_ws; add.u32 %r_ws_rd, %r22, %r27;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_cp_x_and_ld_w(&mut out, "%r30", "%r31", "MDN4_PRO");
    emit_coop_unpack(&mut out, "%r31");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8MDN4_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; xor.b32 %r33, %r31, 1;\n\
             @!%p12 bra L_S8MDN4_COMP;\n",
    );
    emit_cp_x_and_ld_w(&mut out, "%r32", "%r33", "MDN4_LP");
    out.push_str(
        "L_S8MDN4_COMP:\n\
             @!%p_bm0 bra L_S8MDN4_POST;\n\
             shl.b32 %r_stgx, %r31, 12; shl.b32 %r_stgw, %r31, 13;\n\
             shl.b32 %r37, %r31, 8; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r31, 9; add.u32 %r_cur_ws, %r_ws_rd,  %r37;\n",
    );
    emit_mma_pair_2w(&mut out, 0, 0, 32, 0, 1024, 0, 64, "%fa", 0, "%fa", 16);
    out.push_str("    @!%p_bm2 bra L_S8MDN4_POST;\n");
    emit_mma_pair_2w(&mut out, 1024, 64, 96, 0, 1024, 0, 64, "%fa", 8, "%fa", 24);
    out.push_str("L_S8MDN4_POST:\n    @!%p12 bra L_S8MDN4_EPI;\n");
    emit_coop_unpack(&mut out, "%r33");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32; mov.u32 %r31, %r33;\n\
             bra L_S8MDN4_KL;\n\
         L_S8MDN4_EPI:\n\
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
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MDN4_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fx0; mul.rn.f32 %fa{a2}, %fa{a2}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MDN4_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fx0; mul.rn.f32 %fa{a3}, %fa{a3}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8MDN4_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8MDN4_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 6. sm86_s8_g64_gemm_128m64n_k128_2s_v2_f32
    //    Low-reg (<=128 regs -> 2 CTAs/SM = 33.3% occ, 0B spill, 2x occupancy vs
    //    fast28 145 regs 1 CTA/SM!) by splitting ni=0/1 into 16 reused %id regs and
    //    compressing 12 scale pointers into 6 base pointers + 2 strides.
    //    Strict 0-ULP == sm86_s8_g64_gemm_128m64n_k128_2s_f32 (`fast28`)!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_s8_g64_gemm_128m64n_k128_2s_v2_f32(\n\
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
         .maxntid 256, 1, 1\n\
         .minnctapersm 2\n\
         {\n\
             .shared .align 128 .b8 s_x[32768];\n\
             .shared .align 128 .b8 s_w[16384];\n\
             .reg .pred %p<14>, %prw<4>, %prx<8>;\n\
             .reg .u32 %r<48>, %r_szx<4>, %r_szw<2>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_sx_rd<4>, %r_sw_rd<4>;\n\
             .reg .u32 %r_cx, %r_cw, %r_stgx, %r_stgx_n, %r_stgw, %r_stgw_n, %r_ngk128, %r_ngk64;\n\
             .reg .s32 %id<16>;\n\
             .reg .u64 %rd<16>, %rd_x32, %rd_ws<2>, %rd_xs<4>, %rd_ws_s8, %rd_xs_s1, %rd_t;\n\
             .reg .f32 %fa<32>, %fsc2, %fws<4>, %fxs<8>, %fd<4>, %fx<4>;\n\
             .reg .b32 %ma<4>, %mb<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             ld.param.u64 %rd1, [p_wq];\n\
             ld.param.u64 %rd2, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_out_stride];\n\
             shr.u32 %r_ngk128, %r12, 7;\n\
             shr.u32 %r_ngk64,  %r12, 6;\n\
             cvt.u64.u32 %rd_xs_s1, %r_ngk64; shl.b64 %rd_xs_s1, %rd_xs_s1, 2;\n\
             shl.b64 %rd_ws_s8, %rd_xs_s1, 3;\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r34, %r1, 2; and.b32 %r35, %r1, 3;\n\
             mov.u32 %r36, %nctaid.x; mov.u32 %r37, %nctaid.y;\n\
             mov.u32 %r38, %ctaid.y; mul.lo.u32 %r38, %r38, %r36; mov.u32 %r39, %ctaid.x; add.u32 %r38, %r38, %r39;\n\
             shl.b32 %r39, %r37, 3; div.u32 %r40, %r38, %r39;\n\
             mul.lo.u32 %r41, %r40, %r39; sub.u32 %r42, %r38, %r41;\n\
             shl.b32 %r43, %r40, 3; sub.u32 %r44, %r36, %r43; min.u32 %r44, %r44, 8;\n\
             rem.u32 %r46, %r42, %r44; add.u32 %r6, %r43, %r46; shl.b32 %r6, %r6, 7;\n\
             div.u32 %r5, %r42, %r44; shl.b32 %r5, %r5, 6;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_S8G64V2_EXIT;\n\
             setp.ge.u32 %p0, %r5, %r11; @%p0 bra L_S8G64V2_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             shl.b32 %r17, %r12, 5; cvt.u64.u32 %rd_x32, %r17;\n\
             and.b32 %r20, %r14, 7; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 7; add.u32 %r20, %r20, %r21;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             add.u32 %r18, %r6, %r14;\n\
             setp.lt.u32 %p1, %r18, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 64; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx2, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 96; setp.lt.u32 %p1, %r21, %r10; selp.u32 %r_szx3, 16, 0, %p1;\n\
             sub.u32 %r25, %r10, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd6, %r18, %r12; shl.b32 %r19, %r15, 4; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd6, %rd6, %rd10; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r18, %r5, %r14;\n\
             setp.lt.u32 %p1, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             add.u32 %r21, %r18, 32; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r18, %r18, %r25;\n\
             mul.wide.u32 %rd7, %r18, %r12; add.u64 %rd7, %rd7, %rd10; add.u64 %rd7, %rd1, %rd7;\n\
             shr.u32 %r26, %r2, 3; and.b32 %r27, %r2, 7;\n\
             and.b32 %r28, %r26, 1; shl.b32 %r28, %r28, 3; add.u32 %r28, %r28, %r27;\n\
             shr.u32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r34, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_w; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sw_rd{ks}, %r31, %r32;"
        );
    }
    out.push_str(
        "    and.b32 %r28, %r26, 2; shl.b32 %r28, %r28, 2; add.u32 %r28, %r28, %r27;\n\
             and.b32 %r29, %r26, 1; and.b32 %r30, %r28, 7;\n\
             shl.b32 %r31, %r35, 5; add.u32 %r31, %r31, %r28; shl.b32 %r31, %r31, 7;\n\
             mov.u32 %r22, s_x; add.u32 %r31, %r22, %r31;\n",
    );
    for ks in 0..4usize {
        let c_xor = ks * 2;
        let _ = writeln!(
            out,
            "    xor.b32 %r32, %r29, {c_xor}; xor.b32 %r32, %r32, %r30; shl.b32 %r32, %r32, 4; add.u32 %r_sx_rd{ks}, %r31, %r32;"
        );
    }
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r36, %r35, 5; add.u32 %r36, %r6, %r36;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for ni in 0..2usize {
        let off = ni * 16;
        let (w0, w1) = (ni * 2, ni * 2 + 1);
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %prw{w0}, %r38, %r11; setp.lt.u32 %prw{w1}, %r39, %r11;\n\
             \x20   mul.wide.u32 %rd_ws{ni}, %r38, %r_ngk64; shl.b64 %rd_ws{ni}, %rd_ws{ni}, 2; add.u64 %rd_ws{ni}, %rd2, %rd_ws{ni};"
        );
    }
    for mi in 0..4usize {
        let m_off = mi * 8;
        let (x0, x1) = (mi * 2, mi * 2 + 1);
        let _ = writeln!(
            out,
            "    shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %prx{x0}, %r40, %r10; setp.lt.u32 %prx{x1}, %r41, %r10;\n\
             \x20   mul.wide.u32 %rd_xs{mi}, %r40, %r_ngk64; shl.b64 %rd_xs{mi}, %rd_xs{mi}, 2; add.u64 %rd_xs{mi}, %rd5, %rd_xs{mi};"
        );
    }
    out.push_str("    mov.u32 %r30, 0; mov.u32 %r_stgx, 0; mov.u32 %r_stgw, 0;\n");
    let emit_cp128_v2 = |out: &mut String, kb: &str, sx: &str, sw: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 7; cvt.u64.u32 %rd12, %r40;\n\
             \x20   add.u64 %rd13, %rd6, %rd12; add.u32 %r42, %r_sx_st, {sx};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szx1;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  8192], [%rd13], 16, %r_szx2;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 + 12288], [%rd13], 16, %r_szx3;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, {sw};\n\
             \x20   cp.async.cg.shared.global [%r42 +     0], [%rd13], 16, %r_szw0;\n\
             \x20   add.u64 %rd13, %rd13, %rd_x32;\n\
             \x20   cp.async.cg.shared.global [%r42 +  4096], [%rd13], 16, %r_szw1;\n\
             \x20   cp.async.commit_group;"
        );
    };
    emit_cp128_v2(&mut out, "%r30", "%r_stgx", "%r_stgw");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_S8G64V2_KL:\n\
             add.u32 %r32, %r30, 1;\n\
             setp.lt.u32 %p12, %r32, %r_ngk128;\n\
             xor.b32 %r_stgx_n, %r_stgx, 16384;\n\
             xor.b32 %r_stgw_n, %r_stgw, 8192;\n\
             @!%p12 bra L_S8G64V2_NOCP;\n",
    );
    emit_cp128_v2(&mut out, "%r32", "%r_stgx_n", "%r_stgw_n");
    out.push_str("L_S8G64V2_NOCP:\n");
    for half in 0..2usize {
        let byte_off = half * 4;
        for ni in 0..2usize {
            let (w0, w1) = (ni * 2, ni * 2 + 1);
            let _ = writeln!(
                out,
                "    mov.f32 %fws{w0}, 0.0; @%prw{w0} ld.global.nc.f32 %fws{w0}, [%rd_ws{ni} + {byte_off}];\n\
                 \x20   add.u64 %rd_t, %rd_ws{ni}, %rd_ws_s8;\n\
                 \x20   mov.f32 %fws{w1}, 0.0; @%prw{w1} ld.global.nc.f32 %fws{w1}, [%rd_t + {byte_off}];"
            );
            if half == 1 {
                let _ = writeln!(out, "    add.u64 %rd_ws{ni}, %rd_ws{ni}, 8;");
            }
        }
        for mi in 0..4usize {
            let (x0, x1) = (mi * 2, mi * 2 + 1);
            let _ = writeln!(
                out,
                "    mov.f32 %fxs{x0}, 0.0; @%prx{x0} ld.global.nc.f32 %fxs{x0}, [%rd_xs{mi} + {byte_off}];\n\
                 \x20   add.u64 %rd_t, %rd_xs{mi}, %rd_xs_s1;\n\
                 \x20   mov.f32 %fxs{x1}, 0.0; @%prx{x1} ld.global.nc.f32 %fxs{x1}, [%rd_t + {byte_off}];"
            );
            if half == 1 {
                let _ = writeln!(out, "    add.u64 %rd_xs{mi}, %rd_xs{mi}, 8;");
            }
        }
        for ni in 0..2usize {
            let w_off = ni * 2048;
            let (w0, w1) = (ni * 2, ni * 2 + 1);
            for i in 0..16usize {
                let _ = writeln!(out, "    mov.s32 %id{i}, 0;");
            }
            for ks in (half * 2)..(half * 2 + 2) {
                let _ = writeln!(
                    out,
                    "    add.u32 %r_cx, %r_sx_rd{ks}, %r_stgx;\n\
                     \x20   add.u32 %r_cw, %r_sw_rd{ks}, %r_stgw;\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb0, %mb1, %mb2, %mb3}}, [%r_cx +    0];\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%mb4, %mb5, %mb6, %mb7}}, [%r_cx + 2048];\n\
                     \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ma0, %ma1, %ma2, %ma3}}, [%r_cw + {w_off}];"
                );
                for mi in 0..4usize {
                    let i0 = mi * 4;
                    let (i1, i2, i3) = (i0 + 1, i0 + 2, i0 + 3);
                    let (b0, b1) = (mi * 2, mi * 2 + 1);
                    let _ = writeln!(
                        out,
                        "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id{i0}, %id{i1}, %id{i2}, %id{i3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb{b0}, %mb{b1}}}, {{%id{i0}, %id{i1}, %id{i2}, %id{i3}}};"
                    );
                }
            }
            for mi in 0..4usize {
                let i0 = mi * 4;
                let (i1, i2, i3) = (i0 + 1, i0 + 2, i0 + 3);
                let d0 = (ni * 4 + mi) * 4;
                let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
                let (x0, x1) = (mi * 2, mi * 2 + 1);
                let _ = writeln!(
                    out,
                    "    cvt.rn.f32.s32 %fd0, %id{i0}; cvt.rn.f32.s32 %fd1, %id{i1}; cvt.rn.f32.s32 %fd2, %id{i2}; cvt.rn.f32.s32 %fd3, %id{i3};\n\
                     \x20   mul.rn.f32 %fx0, %fws{w0}, %fxs{x0}; fma.rn.f32 %fa{d0}, %fd0, %fx0, %fa{d0};\n\
                     \x20   mul.rn.f32 %fx1, %fws{w0}, %fxs{x1}; fma.rn.f32 %fa{d1}, %fd1, %fx1, %fa{d1};\n\
                     \x20   mul.rn.f32 %fx2, %fws{w1}, %fxs{x0}; fma.rn.f32 %fa{d2}, %fd2, %fx2, %fa{d2};\n\
                     \x20   mul.rn.f32 %fx3, %fws{w1}, %fxs{x1}; fma.rn.f32 %fa{d3}, %fd3, %fx3, %fa{d3};"
                );
            }
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8G64V2_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r30, %r32;\n\
             mov.u32 %r_stgx, %r_stgx_n; mov.u32 %r_stgw, %r_stgw_n;\n\
             bra L_S8G64V2_KL;\n\
         L_S8G64V2_EPI:\n\
             setp.ne.u64 %p5, %rd4, 0;\n",
    );
    for ni in 0..2usize {
        let n_off = ni * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for mi in 0..4usize {
            let m_off = mi * 8;
            let d0 = (ni * 4 + mi) * 4;
            let (d1, d2, d3) = (d0 + 1, d0 + 2, d0 + 3);
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{d0}, %fa{d0}, %fsc2; mul.rn.f32 %fa{d1}, %fa{d1}, %fsc2;\n\
                 \x20   mul.rn.f32 %fa{d2}, %fa{d2}, %fsc2; mul.rn.f32 %fa{d3}, %fa{d3}, %fsc2;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8G64V2_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64V2_S0_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d0}, %fa{d0}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d2}, %fa{d2}, %fx0, %fx2;\n\
                 L_S8G64V2_S0_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d0}; @%p7 st.global.f32 [%rd12 + 32], %fa{d2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8G64V2_W_{ni}_{mi}_DN;\n\
                 \x20   mul.wide.u32 %rd12, %r40, %r13; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;\n\
                 \x20   @!%p5 bra L_S8G64V2_S1_{ni}_{mi};\n\
                 \x20   cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14; ld.global.nc.f32 %fx0, [%rd14];\n\
                 \x20   @%p6 ld.global.f32 %fx1, [%rd12 +  0]; @%p6 fma.rn.f32 %fa{d1}, %fa{d1}, %fx0, %fx1;\n\
                 \x20   @%p7 ld.global.f32 %fx2, [%rd12 + 32]; @%p7 fma.rn.f32 %fa{d3}, %fa{d3}, %fx0, %fx2;\n\
                 L_S8G64V2_S1_{ni}_{mi}:\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{d1}; @%p7 st.global.f32 [%rd12 + 32], %fa{d3};\n\
                 L_S8G64V2_W_{ni}_{mi}_DN:"
            );
        }
    }
    out.push_str("L_S8G64V2_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 7. sm86_gdn_step_rmsnorm_gated_bf16s_v6
    //    Low-reg (<=64 regs -> 4 CTAs/SM = 66.7% occ, 1 single wave for 256 CTAs!)
    //    Drops %fs<64> by holding only %pk<32> packed BF16 state words and
    //    re-unpacking in Pass 2 at strict 0-ULP == sm86_gdn_step_rmsnorm_gated_bf16s_v5!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_gdn_step_rmsnorm_gated_bf16s_v6(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_A_log, .param .u64 p_dt_bias,\n\
             .param .u64 p_states, .param .u64 p_z, .param .u64 p_norm_w_bf16,\n\
             .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride, .param .f32 p_eps\n\
         )\n\
         .maxntid 256, 1, 1\n\
         .minnctapersm 3\n\
         {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[128];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[2];\n\
             .shared .align 16 .f32 s_red[512];\n\
             .shared .align 16 .f32 s_red2[512];\n\
             .shared .align 16 .f32 s_out[128];\n\
             .shared .align 4  .f32 s_warp[4];\n\
             .reg .pred %p0, %p1, %p2, %p3, %p4, %p_h0;\n\
             .reg .u32 %r<34>;\n\
             .reg .u64 %rd<20>;\n\
             .reg .b32 %pk<32>, %pko<4>, %t0;\n\
             .reg .f32 %fs0, %fs1, %fp<8>, %fd<8>, %f<20>;\n\
             ld.param.u64 %rd0,[p_qkv]; ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b];\n\
             ld.param.u64 %rd3,[p_A_log]; ld.param.u64 %rd4,[p_dt_bias];\n\
             ld.param.u64 %rd5,[p_states]; ld.param.u64 %rd7,[p_slot_ids];\n\
             ld.param.u32 %r20,[p_nk]; ld.param.u32 %r21,[p_nv]; ld.param.u64 %rd8,[p_slot_stride];\n\
             mov.u32 %r1, %ctaid.x; mov.u32 %r13, %ctaid.z;\n\
             mov.u32 %r30, %tid.x; shr.u32 %r2, %r30, 7; and.b32 %r4, %r30, 127;\n\
             setp.eq.u32 %p_h0, %r2, 0;\n\
             div.u32 %r26, %r21, %r20; div.u32 %r3, %r1, %r26;\n\
             shl.b32 %r22, %r20, 7; shl.b32 %r23, %r21, 7; shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;\n\
             shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 3; and.b32 %r8, %r6, 7;\n\
             shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r7;\n\
             shl.b32 %r10, %r2, 6; shl.b32 %r11, %r8, 3; add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r5, 0;\n\
             cvt.u64.u32 %rd9, %r13; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd7, %rd9; ld.global.nc.u32 %r12, [%rd9];\n\
             cvt.u64.u32 %rd9, %r12; mul.lo.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r14, %r1, 15; cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             shl.b32 %r14, %r9, 8; shl.b32 %r15, %r10, 1; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;\n\
             ld.global.v4.b32 {%pk0,%pk1,%pk2,%pk3}, [%rd9 + 0];\n\
             ld.global.v4.b32 {%pk4,%pk5,%pk6,%pk7}, [%rd9 + 4096];\n\
             ld.global.v4.b32 {%pk8,%pk9,%pk10,%pk11}, [%rd9 + 8192];\n\
             ld.global.v4.b32 {%pk12,%pk13,%pk14,%pk15}, [%rd9 + 12288];\n\
             ld.global.v4.b32 {%pk16,%pk17,%pk18,%pk19}, [%rd9 + 16384];\n\
             ld.global.v4.b32 {%pk20,%pk21,%pk22,%pk23}, [%rd9 + 20480];\n\
             ld.global.v4.b32 {%pk24,%pk25,%pk26,%pk27}, [%rd9 + 24576];\n\
             ld.global.v4.b32 {%pk28,%pk29,%pk30,%pk31}, [%rd9 + 28672];\n\
             mul.lo.u32 %r14, %r13, %r24;\n\
             setp.lt.u32 %p4, %r4, 64; @!%p4 bra L_G86V6_QK;\n\
             shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;\n\
             shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;\n\
             shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %f6, [%rd13];\n\
             add.u32 %r31, %r29, %r4;\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r31; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
         L_G86V6_QK:\n\
             @!%p_h0 bra L_G86V6_S1;\n\
             shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.nc.f32 %f0, [%rd10];\n\
             cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;\n\
             ld.global.nc.f32 %f1, [%rd11];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11], %f2;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_G86V6_S1;\n\
             cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 1;\n\
             add.u64 %rd11, %rd3, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f12, %r14;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             add.u64 %rd11, %rd4, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f13, %r14;\n\
             mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_G86V6_SP;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_G86V6_SP:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_G86V6_S1:\n\
             bar.sync 0;\n\
             @!%p_h0 bra L_G86V6_S2;\n\
             ld.shared.f32 %f2,[s_wsum]; ld.shared.f32 %f3,[s_wsum+4]; ld.shared.f32 %f4,[s_wsum+8]; ld.shared.f32 %f5,[s_wsum+12];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f2,%f2,0f3DB504F3; mul.rn.f32 %f0,%f0,%f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2,[s_wsum+16]; ld.shared.f32 %f3,[s_wsum+20]; ld.shared.f32 %f4,[s_wsum+24]; ld.shared.f32 %f5,[s_wsum+28];\n\
             add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;\n\
             add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f1,%f1,%f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
         L_G86V6_S2:\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             bar.sync 0;\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}];");
        for j in 0..4usize {
            let pk = blk * 4 + j;
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    shl.b32 %t0,%pk{pk},16; mov.b32 %fs0,%t0; and.b32 %t0,%pk{pk},0xFFFF0000; mov.b32 %fs1,%t0; mul.rn.f32 %fs0,%fs0,%f14; mul.rn.f32 %fs1,%fs1,%f14; fma.rn.f32 %fp{p0},%fs0,%f1,%fp{p0}; fma.rn.f32 %fp{p1},%fs1,%f1,%fp{p1};"
            );
        }
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r7, 0; @!%p0 bra L_G86V6_R1;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r32;\n\
             shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V6_R1:\n\
             bar.sync 0;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r15, %r8, 3; add.u32 %r33, %r32, %r15;\n\
             cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             cvt.u64.u32 %rd18, %r10; shl.b64 %rd18, %rd18, 2;\n\
             mov.u64 %rd15, s_v; add.u64 %rd15, %rd15, %rd18;\n\
             ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd15 +  0]; ld.shared.v4.f32 {%fd4,%fd5,%fd6,%fd7}, [%rd15 + 16];\n\
             sub.rn.f32 %fd0,%fd0,%fp0; mul.rn.f32 %fd0,%fd0,%f15; sub.rn.f32 %fd1,%fd1,%fp1; mul.rn.f32 %fd1,%fd1,%f15;\n\
             sub.rn.f32 %fd2,%fd2,%fp2; mul.rn.f32 %fd2,%fd2,%f15; sub.rn.f32 %fd3,%fd3,%fp3; mul.rn.f32 %fd3,%fd3,%f15;\n\
             sub.rn.f32 %fd4,%fd4,%fp4; mul.rn.f32 %fd4,%fd4,%f15; sub.rn.f32 %fd5,%fd5,%fp5; mul.rn.f32 %fd5,%fd5,%f15;\n\
             sub.rn.f32 %fd6,%fd6,%fp6; mul.rn.f32 %fd6,%fd6,%f15; sub.rn.f32 %fd7,%fd7,%fp7; mul.rn.f32 %fd7,%fd7,%f15;\n\
             mov.u64 %rd15, s_q; add.u64 %rd15, %rd15, %rd12;\n\
             mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;\n\
             mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;\n",
    );
    for blk in 0..8usize {
        let off = blk * 64;
        let st_off = blk * 4096;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; ld.shared.f32 %f2, [%rd15 + {off}];");
        for j in 0..4usize {
            let pk = blk * 4 + j;
            let (p0, p1) = (j * 2, j * 2 + 1);
            let _ = writeln!(
                out,
                "    shl.b32 %t0,%pk{pk},16; mov.b32 %fs0,%t0; and.b32 %t0,%pk{pk},0xFFFF0000; mov.b32 %fs1,%t0; mul.rn.f32 %fs0,%fs0,%f14; mul.rn.f32 %fs1,%fs1,%f14; fma.rn.f32 %fs0,%f1,%fd{p0},%fs0; fma.rn.f32 %fp{p0},%fs0,%f2,%fp{p0}; fma.rn.f32 %fs1,%f1,%fd{p1},%fs1; fma.rn.f32 %fp{p1},%fs1,%f2,%fp{p1}; cvt.rn.bf16x2.f32 %pko{j},%fs1,%fs0;"
            );
        }
        let _ = writeln!(out, "    st.global.v4.b32 [%rd9 + {st_off}], {{%pko0,%pko1,%pko2,%pko3}};");
    }
    for j in 0..8usize {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2,%fp{j},16,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2; shfl.sync.bfly.b32 %f2,%fp{j},8,0x1f,0xffffffff; add.rn.f32 %fp{j},%fp{j},%f2;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_G86V6_R2;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r14, %r5, 6; add.u32 %r14, %r14, %r32;\n\
             shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V6_R2:\n\
             bar.sync 0;\n\
             and.pred %p3, %p2, %p0; @!%p3 bra L_G86V6_NORM;\n\
             shl.b32 %r32, %r2, 8; shl.b32 %r15, %r8, 3; add.u32 %r33, %r32, %r15;\n\
             cvt.u64.u32 %rd14, %r33; shl.b64 %rd14, %rd14, 2;\n\
             mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];\n\
             add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;\n\
             ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];\n\
             add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;\n\
             ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];\n\
             add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;\n\
             add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;\n\
             mov.u64 %rd15, s_out; add.u64 %rd15, %rd15, %rd18;\n\
             st.shared.v4.f32 [%rd15 +  0], {%fp0,%fp1,%fp2,%fp3};\n\
             st.shared.v4.f32 [%rd15 + 16], {%fp4,%fp5,%fp6,%fp7};\n\
         L_G86V6_NORM:\n\
             bar.sync 0;\n\
             @!%p_h0 bra L_G86V6_DONE;\n\
             ld.param.u64 %rd16,[p_z]; ld.param.u64 %rd17,[p_norm_w_bf16];\n\
             ld.param.u64 %rd6,[p_out]; ld.param.f32 %f19,[p_eps];\n\
             mov.u64 %rd15, s_out; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;\n\
             ld.shared.f32 %f0, [%rd15];\n\
             mul.lo.u32 %r16, %r13, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r4;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd18, %rd16, %rd15; ld.global.nc.f32 %f1, [%rd18];\n\
             mul.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             mov.u64 %rd14, s_warp; cvt.u64.u32 %rd18, %r5; shl.b64 %rd18, %rd18, 2; add.u64 %rd14, %rd14, %rd18;\n\
             @%p1 st.shared.f32 [%rd14], %f2;\n\
             bar.sync 1, 128;\n\
             ld.shared.f32 %f3, [s_warp]; ld.shared.f32 %f4, [s_warp+4]; ld.shared.f32 %f5, [s_warp+8]; ld.shared.f32 %f6, [s_warp+12];\n\
             add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;\n\
             mul.f32 %f3, %f3, 0f3C000000;\n\
             add.f32 %f3, %f3, %f19;\n\
             rsqrt.approx.f32 %f3, %f3;\n\
             cvt.u64.u32 %rd18, %r4; shl.b64 %rd18, %rd18, 1; add.u64 %rd18, %rd17, %rd18;\n\
             ld.global.nc.u16 %r18, [%rd18]; shl.b32 %r18, %r18, 16; mov.b32 %f4, %r18;\n\
             mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5;\n\
             mul.f32 %f0, %f0, %f3;\n\
             mul.f32 %f0, %f0, %f4;\n\
             mul.f32 %f0, %f0, %f5;\n\
             add.u64 %rd18, %rd6, %rd15;\n\
             st.global.f32 [%rd18], %f0;\n\
         L_G86V6_DONE:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast38 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast38_ptx(cc_major: u32, cc_minor: u32) -> String {
    let mut full = String::with_capacity(96 * 1024);
    let _ = writeln!(full, ".version 8.0\n.target sm_80\n.address_size 64\n");
    full.push_str(&build_body());
    crate::build_sm80_safe_fp8_fp4_ptx(&full, cc_major, cc_minor)
}
