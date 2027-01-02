//! Wave 2 (`w2-r1`): Blackwell-only (`sm_120a` / `sm_121a`) `0-ULP` wide-tile MoE kernels.
//! Loaded ONLY when `cc_major >= 12` (never on Ampere `sm_86`, Ada `sm_89`, or Hopper `sm_90`),
//! strictly preserving 0-ULP identity on Wave 1 architectures and `0-ULP` bit-identity with
//! `ptx_sm120_fast19` (`sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32` & `down_bn16_p2_f32`).
//!
//! 1. `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_f32`:
//!    256-thread 2-quad `BN=64` MoE Gate+Up+SwiGLU sharing cooperative `s_x[16384]`
//!    (`4x` fewer CTAs and `4x` fewer X DRAM/L2 loads than `bn16_p2`, native `sm_120`
//!    `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2`, identical `m16n8k16` + SK=4 tree reduction).
//!    Grid: `(I / 64, min(m * 8, 256), 1)`, Block: `(256, 1, 1)`. Requires `H % 512 == 0, I % 64 == 0`.
//! 2. `sm120_nvfp4_moe_ptrtbl_zstc_down_bn128_256_f32`:
//!    256-thread 2-quad `BN=128` MoE Down sharing cooperative `s_buf[16384]`
//!    (`8x` fewer CTAs than `bn16_p2`, native `sm_120` `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2`,
//!    double-buffered 4-tile `BN=16` weight prefetch per quad, identical `m16n8k16` + SK=4 tree reduction).
//!    Grid: `(H / 128, min(m * 8, 256), 1)`, Block: `(256, 1, 1)`. Requires `H % 128 == 0, I == 512`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_w2_moe.rs")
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

fn emit_quant_e2m1_nibble(out: &mut String, val_reg: &str, out_reg: &str) {
    let _ = writeln!(
        out,
        "    abs.f32 %fa, {val_reg};\n\
         \x20   setp.ge.f32 %pq, %fa, 0.25; selp.u32 {out_reg}, 1, 0, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 0.75; selp.u32 {out_reg}, 2, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.25; selp.u32 {out_reg}, 3, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 1.75; selp.u32 {out_reg}, 4, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 2.50; selp.u32 {out_reg}, 5, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 3.50; selp.u32 {out_reg}, 6, {out_reg}, %pq;\n\
         \x20   setp.ge.f32 %pq, %fa, 5.00; selp.u32 {out_reg}, 7, {out_reg}, %pq;\n\
         \x20   mov.b32 %rsb, {val_reg}; shr.u32 %rsb, %rsb, 28; and.b32 %rsb, %rsb, 8;\n\
         \x20   or.b32 {out_reg}, {out_reg}, %rsb;"
    );
}

fn emit_swiglu_row_quant_g16_moe(
    out: &mut String,
    val_lo: &str,
    val_hi: &str,
    row_reg: &str,
    tile_ch_reg: &str,
) {
    let _ = writeln!(
        out,
        "    mul.rn.f32 {val_lo}, {val_lo}, %fboost; mul.rn.f32 {val_hi}, {val_hi}, %fboost;\n\
         \x20   abs.f32 %fmax, {val_lo}; abs.f32 %ftq, {val_hi}; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax, 16, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  8, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   shfl.sync.bfly.b32 %ftq, %fmax,  4, 0x1f, 0xffffffff; max.f32 %fmax, %fmax, %ftq;\n\
         \x20   mul.rn.f32 %fsc, %fmax, 0f3E2AAAAB;\n\
         \x20   mov.f32 %fzero, 0.0;\n\
         \x20   cvt.rn.satfinite.e4m3x2.f32 %he0, %fzero, %fsc;\n\
         \x20   cvt.rn.f16x2.e4m3x2 %hf0, %he0;\n\
         \x20   mov.b32 {{%hs0, %hs1}}, %hf0;\n\
         \x20   cvt.f32.f16 %fsq, %hs0;\n\
         \x20   setp.gt.f32 %p_nz, %fsq, 0.0;\n\
         \x20   rcp.rn.f32 %finv, %fsq;\n\
         \x20   selp.f32 %finv, %finv, 0.0, %p_nz;\n\
         \x20   mul.rn.f32 {val_lo}, {val_lo}, %finv; mul.rn.f32 {val_hi}, {val_hi}, %finv;"
    );
    emit_quant_e2m1_nibble(out, val_lo, "%qn0");
    emit_quant_e2m1_nibble(out, val_hi, "%qn1");
    let _ = writeln!(
        out,
        "    shfl.sync.down.b32 %qnt, %qn0,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  4, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  4; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1,  8, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt,  8; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn0, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn0, %qn0, %qnt;\n\
         \x20   shfl.sync.down.b32 %qnt, %qn1, 16, 0x1f, 0xffffffff; shl.b32 %qnt, %qnt, 16; or.b32 %qn1, %qn1, %qnt;\n\
         \x20   shr.u32 %r31, %r11, 1; mul.wide.u32 %rd19, {row_reg}, %r31;\n\
         \x20   shr.u32 %r32, {tile_ch_reg}, 1; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxq, %rd19;\n\
         \x20   @%p_r30 st.global.v2.u32 [%rd19], {{%qn0, %qn1}};\n\
         \x20   shr.u32 %r31, %r11, 4; mul.wide.u32 %rd19, {row_reg}, %r31;\n\
         \x20   shr.u32 %r32, {tile_ch_reg}, 4; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxs, %rd19;\n\
         \x20   cvt.u32.u16 %r33, %he0;\n\
         \x20   @%p_r30 st.global.u8 [%rd19], %r33;"
    );
}

/// Emit native Blackwell `mxf4nvf4` MoE Gate+Up+SwiGLU decode kernel with fused NVFP4-g16 epilogue.
/// `bn_tiles = 1` (`BN=16`) and `bn_tiles = 2` (`BN=32`) are strict `0-ULP` bit-identical to each other,
/// `0-ULP` placement-invariant (`p_slab` == `p_ptrs`), and `0-ULP` batch-invariant (`M=1..64`).
fn emit_sm120_moe_mxf4_dec_gu(out: &mut String, sym: &str, lbl: &str, bn_tiles: usize) {
    let n_shift = if bn_tiles == 2 { 5 } else { 4 };
    let s_red_bytes = bn_tiles * 4096;
    let acc_count = bn_tiles * 4;
    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_slab,\n\
         \x20   .param .u64 p_ptrs,\n\
         \x20   .param .u64 p_scale2,\n\
         \x20   .param .u64 p_pairs,\n\
         \x20   .param .u64 p_cnt,\n\
         \x20   .param .u64 p_out_xq,\n\
         \x20   .param .u64 p_out_xs,\n\
         \x20   .param .u64 p_stride,\n\
         \x20   .param .u32 p_off_gw,\n\
         \x20   .param .u32 p_off_gs,\n\
         \x20   .param .u32 p_off_uw,\n\
         \x20   .param .u32 p_off_us,\n\
         \x20   .param .u32 p_H,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_max_m,\n\
         \x20   .param .f32 p_inv_boost_in,\n\
         \x20   .param .f32 p_boost_out\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<14>, %p_odd, %p_hi, %p_r30, %p_r40, %p_r41, %p_nz, %pq, %pr0, %psb0;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1, %sfn0, %sfn1;\n\
         \x20   .reg .b32  %xb0, %xb1, %xb2, %xb3, %xsf0, %xsf1;\n\
         \x20   .reg .b32  %v<4>, %w<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<44>, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<32>, %rd_w8, %rd_w16, %rd_s8, %rd_s16, %rd_oxq, %rd_oxs;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u, %finvb, %fboost;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd13, [p_cnt];\n\
         \x20   mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
         \x20   ld.global.nc.u32 %r35, [%rd8];\n\
         \x20   setp.ge.u32 %p0, %r35, 256; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
         \x20   ld.global.nc.u32 %r10, [%rd8];\n\
         \x20   setp.eq.u32 %p0, %r10, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd21, [p_slab];\n\
         \x20   ld.param.u64 %rd20, [p_ptrs];\n\
         \x20   ld.param.u64 %rd2, [p_scale2];\n\
         \x20   ld.param.u64 %rd3, [p_pairs];\n\
         \x20   ld.param.u64 %rd_oxq, [p_out_xq];\n\
         \x20   ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u64 %rd22, [p_stride];\n\
         \x20   ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
         \x20   ld.param.u32 %r36, [p_off_uw]; ld.param.u32 %r37, [p_off_us];\n\
         \x20   ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
         \x20   ld.param.f32 %finvb, [p_inv_boost_in];\n\
         \x20   ld.param.f32 %fboost, [p_boost_out];\n\
         \x20   setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_{lbl}_PTRS;\n\
         \x20   cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd22; add.u64 %rd8, %rd21, %rd8;\n\
         \x20   bra L_{lbl}_BOK;\n\
         L_{lbl}_PTRS:\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
         \x20   ld.global.nc.u64 %rd8, [%rd8];\n\
         \x20   setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_{lbl}_EXIT;\n\
         L_{lbl}_BOK:\n\
         \x20   mul.lo.u32 %r38, %r35, 3; cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
         \x20   ld.global.nc.f32 %fs2g, [%rd9 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
         \x20   ld.global.nc.f32 %fs2u, [%rd9 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r39, %r4, 1; setp.ne.u32 %p_odd, %r39, 0;\n\
         \x20   and.b32 %r39, %r4, 2; setp.ne.u32 %p_hi, %r39, 0;\n\
         \x20   setp.eq.u32 %p_r40, %r4, 0; setp.eq.u32 %p_r41, %r4, 1;\n\
         \x20   or.pred %p11, %p_r40, %p_r41;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {n_shift};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
         \x20   shl.b32 %r16, %r14, 4; cvt.u64.u32 %rd_w16, %r16;\n\
         \x20   mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
         \x20   cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
         \x20   cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r16, %r13, 3; cvt.u64.u32 %rd_s8, %r16;\n\
         \x20   shl.b32 %r16, %r13, 4; cvt.u64.u32 %rd_s16, %r16;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p_r40;\n\
         \x20   mul.wide.u32 %rd9, %r16, %r13;\n\
         \x20   cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
         \x20   cvt.u64.u32 %rd27, %r37; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
         \x20   mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.u32 %r6, 0;\n\
         L_{lbl}_T0:\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10; and.pred %psb0, %p_r40, %pr0;\n\
         \x20   mov.u64 %rd7, %rd0; mov.u64 %rd9, %rd1;\n\
         \x20   @!%pr0 bra L_{lbl}_XPOK;\n\
         \x20   cvt.u64.u32 %rd19, %r17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   ld.global.nc.u32 %r17, [%rd19]; shr.u32 %r17, %r17, 3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd19, %r9; add.u64 %rd7, %rd7, %rd19; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;\n\
         L_{lbl}_XPOK:"
    );
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %xsf0, 0; mov.b32 %xsf1, 0;\n\
         \x20   mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
         \x20   add.u64 %rd19, %rd7, %rd10; @%pr0  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd19];\n\
         \x20   add.u64 %rd19, %rd9, %rd11; @%psb0 ld.global.nc.v2.u32 {{%xsf0, %xsf1}}, [%rd19];\n\
         \x20   add.u64 %rd23, %rd5, %rd10; add.u64 %rd24, %rd6, %rd11;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%w0, %w1, %w2, %w3}}, [%rd23];\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfn0, %sfn1}}, [%rd24];"
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%xb0", "%xb1", "%xb2", "%xb3");
    out.push_str(
        "    add.u64 %rd19, %rd23, %rd_w8;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {%v0, %v1, %v2, %v3}, [%rd19];\n",
    );
    // Sequence of (is_up, tile_idx): Gate_0, Up_0 [, Gate_1, Up_1]
    let total_steps = bn_tiles * 2;
    for step in 0..total_steps {
        let t = step / 2;
        let is_up = (step & 1) != 0;
        let b = t * 4;
        let acc = if is_up { "%cu" } else { "%cg" };
        // Transpose current tile: for step==0, W_lo is in %w0..3 and W_hi is in %v0..3;
        // for step>0, W_lo is in %v0..3 and W_hi is in %w0..3.
        if step == 0 {
            emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
            emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        } else {
            emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
            emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        }
        out.push_str("    mov.b32 %sfa0, %sfn0; mov.b32 %sfa1, %sfn1;\n");
        // Prefetch next step's W_lo (%v0..3) + W_hi (%w0..3) + WS (%sfn0..1) BEFORE current MMA!
        if step + 1 < total_steps {
            let nt = (step + 1) / 2;
            let n_up = ((step + 1) & 1) != 0;
            let (w_base, s_base) = if n_up { ("%rd26", "%rd27") } else { ("%rd5", "%rd6") };
            if nt == 0 {
                let _ = writeln!(
                    out,
                    "    add.u64 %rd23, {w_base}, %rd10; add.u64 %rd24, {s_base}, %rd11;"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    add.u64 %rd23, {w_base}, %rd10; add.u64 %rd23, %rd23, %rd_w16;\n\
                     \x20   add.u64 %rd24, {s_base}, %rd11; add.u64 %rd24, %rd24, %rd_s16;"
                );
            }
            out.push_str(
                "    add.u64 %rd19, %rd23, %rd_w8;\n\
                 \x20   mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
                 \x20   ld.global.nc.L2::256B.v4.u32 {%v0, %v1, %v2, %v3}, [%rd23];\n\
                 \x20   ld.global.nc.L2::256B.v4.u32 {%w0, %w1, %w2, %w3}, [%rd19];\n\
                 \x20   @%p11 ld.global.nc.v2.u32 {%sfn0, %sfn1}, [%rd24];\n",
            );
        }
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{{acc}{b0}, {acc}{b1}, {acc}{b2}, {acc}{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xb0, %xb1}}, {{{acc}{b0}, {acc}{b1}, {acc}{b2}, {acc}{b3}}}, %sfa0, {{0, 0}}, %xsf0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{{acc}{b0}, {acc}{b1}, {acc}{b2}, {acc}{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xb2, %xb3}}, {{{acc}{b0}, {acc}{b1}, {acc}{b2}, {acc}{b3}}}, %sfa1, {{0, 0}}, %xsf1, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..bn_tiles {
        let off_g = t * 4096;
        let off_u = off_g + 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off_g}], {{%cg{}, %cg{}, %cg{}, %cg{}}};\n\
             \x20   st.shared.v4.f32 [%rd18 + {off_u}], {{%cu{}, %cu{}, %cu{}, %cu{}}};",
            b, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {bn_tiles}; @%p2 bra L_{lbl}_NEXT;\n\
         \x20   shl.b32 %r22, %r1, 12; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    out.push_str(
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g;\n\
         \x20   mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    let _ = write!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u;\n\
         \x20   mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r30, %r1, 4; add.u32 %r30, %r5, %r30;\n\
         \x20   setp.eq.u64 %p12, %rd_oxs, 0;\n\
         \x20   @!%p12 bra L_{lbl}_QOUT;\n\
         \x20   add.u32 %r31, %r30, %r3;\n\
         \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
         \x20   setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_{lbl}_NEXT;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   ld.global.nc.u32 %r29, [%rd19];\n\
         \x20   mul.wide.u32 %rd19, %r29, %r11; cvt.u64.u32 %rd18, %r31; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd_oxq, %rd19;\n\
         \x20   st.global.f32 [%rd19 +  0], %cg0;\n\
         \x20   st.global.f32 [%rd19 + 32], %cg2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_{lbl}_NEXT;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   ld.global.nc.u32 %r29, [%rd19];\n\
         \x20   mul.wide.u32 %rd19, %r29, %r11; cvt.u64.u32 %rd18, %r31; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd_oxq, %rd19;\n\
         \x20   st.global.f32 [%rd19 +  0], %cg1;\n\
         \x20   st.global.f32 [%rd19 + 32], %cg3;\n\
         \x20   bra L_{lbl}_NEXT;\n\
         L_{lbl}_QOUT:\n\
         \x20   setp.eq.u32 %p13, %r3, 0;\n\
         \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
         \x20   setp.lt.u32 %p3, %r28, %r10;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   mov.u32 %r29, 0; @%p3 ld.global.nc.u32 %r29, [%rd19];\n\
         \x20   and.pred %p_r30, %p13, %p3;\n"
    );
    emit_swiglu_row_quant_g16_moe(out, "%cg0", "%cg2", "%r29", "%r30");
    out.push_str(
        "    add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r10;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   mov.u32 %r29, 0; @%p4 ld.global.nc.u32 %r29, [%rd19];\n\
         \x20   and.pred %p_r30, %p13, %p4;\n",
    );
    emit_swiglu_row_quant_g16_moe(out, "%cg1", "%cg3", "%r29", "%r30");
    let _ = writeln!(
        out,
        "L_{lbl}_NEXT:\n\
         \x20   add.u32 %r6, %r6, 8;\n\
         \x20   setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_{lbl}_EXIT;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_T0;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Emit native Blackwell `mxf4nvf4` MoE Down+Weight+Scatter decode kernel (`bn_tiles` in `{2, 4}`).
/// `bn_tiles = 2` (`BN=32`) and `bn_tiles = 4` (`BN=64`) are strict `0-ULP` bit-identical to each other,
/// `0-ULP` placement-invariant (`p_slab` == `p_ptrs`), and `0-ULP` batch-invariant (`M=1..64`).
fn emit_sm120_moe_mxf4_dec_down(out: &mut String, sym: &str, lbl: &str, bn_tiles: usize) {
    let n_shift = if bn_tiles == 4 { 6 } else { 5 };
    let s_red_bytes = bn_tiles * 2048;
    let acc_count = bn_tiles * 4;
    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_ab,\n\
         \x20   .param .u64 p_as,\n\
         \x20   .param .u64 p_slab,\n\
         \x20   .param .u64 p_ptrs,\n\
         \x20   .param .u64 p_scale2,\n\
         \x20   .param .u64 p_pairs,\n\
         \x20   .param .u64 p_wts,\n\
         \x20   .param .u64 p_cnt,\n\
         \x20   .param .u64 p_tmp,\n\
         \x20   .param .u64 p_stride,\n\
         \x20   .param .u32 p_off_dw,\n\
         \x20   .param .u32 p_off_ds,\n\
         \x20   .param .u32 p_H,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_max_m,\n\
         \x20   .param .f32 p_inv_boost\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<12>, %p_odd, %p_hi, %p_r40, %p_r41, %pr0, %psb0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1, %sfn0, %sfn1;\n\
         \x20   .reg .b32  %xb0, %xb1, %xb2, %xb3, %xsf0, %xsf1;\n\
         \x20   .reg .b32  %v<4>, %w<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<40>;\n\
         \x20   .reg .u64  %rd<28>, %rd_w8, %rd_w16, %rd_s8, %rd_s16;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %fsc2, %finvb, %fwt;\n\
         \x20   ld.param.u64 %rd13, [p_cnt];\n\
         \x20   mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
         \x20   ld.global.nc.u32 %r35, [%rd8];\n\
         \x20   setp.ge.u32 %p0, %r35, 256; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
         \x20   ld.global.nc.u32 %r10, [%rd8];\n\
         \x20   setp.eq.u32 %p0, %r10, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   ld.param.u64 %rd0, [p_ab];\n\
         \x20   ld.param.u64 %rd1, [p_as];\n\
         \x20   ld.param.u64 %rd21, [p_slab];\n\
         \x20   ld.param.u64 %rd20, [p_ptrs];\n\
         \x20   ld.param.u64 %rd2, [p_scale2];\n\
         \x20   ld.param.u64 %rd3, [p_pairs];\n\
         \x20   ld.param.u64 %rd4, [p_wts];\n\
         \x20   ld.param.u64 %rd16, [p_tmp];\n\
         \x20   ld.param.u64 %rd22, [p_stride];\n\
         \x20   ld.param.u32 %r26, [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
         \x20   ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
         \x20   ld.param.f32 %finvb, [p_inv_boost];\n\
         \x20   setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_{lbl}_PTRS;\n\
         \x20   cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd22; add.u64 %rd8, %rd21, %rd8;\n\
         \x20   bra L_{lbl}_BOK;\n\
         L_{lbl}_PTRS:\n\
         \x20   cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
         \x20   ld.global.nc.u64 %rd8, [%rd8];\n\
         \x20   setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_{lbl}_EXIT;\n\
         L_{lbl}_BOK:\n\
         \x20   mul.lo.u32 %r38, %r35, 3; cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
         \x20   ld.global.nc.f32 %fsc2, [%rd9 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r39, %r4, 1; setp.ne.u32 %p_odd, %r39, 0;\n\
         \x20   and.b32 %r39, %r4, 2; setp.ne.u32 %p_hi, %r39, 0;\n\
         \x20   setp.eq.u32 %p_r40, %r4, 0; setp.eq.u32 %p_r41, %r4, 1;\n\
         \x20   or.pred %p11, %p_r40, %p_r41;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {n_shift};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
         \x20   shl.b32 %r16, %r14, 4; cvt.u64.u32 %rd_w16, %r16;\n\
         \x20   mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
         \x20   cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r16, %r13, 3; cvt.u64.u32 %rd_s8, %r16;\n\
         \x20   shl.b32 %r16, %r13, 4; cvt.u64.u32 %rd_s16, %r16;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p_r40;\n\
         \x20   mul.wide.u32 %rd9, %r16, %r13;\n\
         \x20   cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
         \x20   mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
         \x20   shr.u32 %r15, %r12, 7;\n\
         \x20   mov.u32 %r6, 0;\n\
         L_{lbl}_T0:\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10; and.pred %psb0, %p_r40, %pr0;\n\
         \x20   mov.u64 %rd7, %rd0; mov.u64 %rd9, %rd1;\n\
         \x20   @!%pr0 bra L_{lbl}_XPOK;\n\
         \x20   cvt.u64.u32 %rd19, %r17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
         \x20   ld.global.nc.u32 %r17, [%rd19];\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd19, %r9; add.u64 %rd7, %rd7, %rd19; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;\n\
         L_{lbl}_XPOK:"
    );
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %xsf0, 0; mov.b32 %xsf1, 0;\n\
         \x20   mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
         \x20   add.u64 %rd19, %rd7, %rd10; @%pr0  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd19];\n\
         \x20   add.u64 %rd19, %rd9, %rd11; @%psb0 ld.global.nc.v2.u32 {{%xsf0, %xsf1}}, [%rd19];\n\
         \x20   add.u64 %rd23, %rd5, %rd10; add.u64 %rd24, %rd6, %rd11;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {{%w0, %w1, %w2, %w3}}, [%rd23];\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfn0, %sfn1}}, [%rd24];"
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%xb0", "%xb1", "%xb2", "%xb3");
    out.push_str(
        "    add.u64 %rd19, %rd23, %rd_w8;\n\
         \x20   ld.global.nc.L2::256B.v4.u32 {%v0, %v1, %v2, %v3}, [%rd19];\n",
    );
    for t in 0..bn_tiles {
        let b = t * 4;
        if t == 0 {
            emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
            emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        } else {
            emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
            emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
        }
        out.push_str("    mov.b32 %sfa0, %sfn0; mov.b32 %sfa1, %sfn1;\n");
        if t + 1 < bn_tiles {
            out.push_str(
                "    add.u64 %rd23, %rd23, %rd_w16; add.u64 %rd24, %rd24, %rd_s16;\n\
                 \x20   add.u64 %rd19, %rd23, %rd_w8;\n\
                 \x20   mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
                 \x20   ld.global.nc.L2::256B.v4.u32 {%v0, %v1, %v2, %v3}, [%rd23];\n\
                 \x20   ld.global.nc.L2::256B.v4.u32 {%w0, %w1, %w2, %w3}, [%rd19];\n\
                 \x20   @%p11 ld.global.nc.v2.u32 {%sfn0, %sfn1}, [%rd24];\n",
            );
        }
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xb0, %xb1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsf0, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xb2, %xb3}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsf1, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 4;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..bn_tiles {
        let off = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b, b + 1, b + 2, b + 3
        );
    }
    out.push_str("    bar.sync 0;\n");
    if bn_tiles < 4 {
        let _ = writeln!(out, "    setp.ge.u32 %p2, %r1, {bn_tiles}; @%p2 bra L_{lbl}_NEXT;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r22, %r1, 11; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk4_tree_reduce_v4(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    shl.b32 %r24, %r1, 4; add.u32 %r24, %r5, %r24; add.u32 %r24, %r24, %r3;\n\
         \x20   shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
         \x20   setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_{lbl}_NEXT;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2;\n\
         \x20   add.u64 %rd25, %rd14, %rd19; ld.global.nc.u32 %r29, [%rd25];\n\
         \x20   add.u64 %rd25, %rd15, %rd19; ld.global.nc.f32 %fwt, [%rd25];\n\
         \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
         \x20   mul.rn.f32 %c0, %c0, %fwt; mul.rn.f32 %c2, %c2, %fwt;\n\
         \x20   mul.wide.u32 %rd25, %r29, %r11; cvt.u64.u32 %rd26, %r24; add.u64 %rd25, %rd25, %rd26;\n\
         \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd16, %rd25;\n\
         \x20   st.global.f32 [%rd25 +  0], %c0;\n\
         \x20   st.global.f32 [%rd25 + 32], %c2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_{lbl}_NEXT;\n\
         \x20   cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2;\n\
         \x20   add.u64 %rd25, %rd14, %rd19; ld.global.nc.u32 %r29, [%rd25];\n\
         \x20   add.u64 %rd25, %rd15, %rd19; ld.global.nc.f32 %fwt, [%rd25];\n\
         \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
         \x20   mul.rn.f32 %c1, %c1, %fwt; mul.rn.f32 %c3, %c3, %fwt;\n\
         \x20   mul.wide.u32 %rd25, %r29, %r11; cvt.u64.u32 %rd26, %r24; add.u64 %rd25, %rd25, %rd26;\n\
         \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd16, %rd25;\n\
         \x20   st.global.f32 [%rd25 +  0], %c1;\n\
         \x20   st.global.f32 [%rd25 + 32], %c3;\n\
         L_{lbl}_NEXT:\n\
         \x20   add.u32 %r6, %r6, 8;\n\
         \x20   setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_{lbl}_EXIT;\n\
         \x20   bar.sync 0;\n\
         \x20   bra L_{lbl}_T0;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

fn emit_gu_sx_substeps(out: &mut String, w_pfx: &str, acc: &str) {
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
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn emit_dn_xb_substeps(out: &mut String, w_pfx: &str, acc: &str) {
    for sub in 0..8usize {
        let wa = format!("{w_pfx}{}", sub >> 1);
        let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (b0, b1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r42, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r42 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r42, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r42 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{b0}, %xb{b1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{b0}, %xb{b1}}}, {acc};"
            );
        }
    }
}

fn build_raw_body() -> String {
    let mut out = String::with_capacity(48 * 1024);

    // ========================================================================
    // 1. sm120_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_f32
    //    Grid: (I / 64, grid_y, 1), Block: (256, 1, 1), SMEM: 16,384 B.
    //    Strict 0-ULP == sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_p2_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_gu_bn64_256_f32(\n\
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
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hs0, %hs1, %hsn0, %hsn1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %r_sxp, %r_sxs;\n\
             .reg .u64  %rd<28>, %rd_w8, %rd_s8;\n\
             .reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft<4>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0,  [p_x];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12,  [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2G64_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2G64_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_W2G64_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2G64_BASE_OK;\n\
         L_W2G64_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2G64_EXIT;\n\
         L_W2G64_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r41, %r40, 5; add.u32 %r5, %r5, %r41;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd_s8, %r19;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             mov.u32 %r_sxp, s_x;\n\
             shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
             shl.b32 %r42, %r40, 10; add.u32 %r_sxs, %r_sxp, %r42;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_W2G64_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2G64_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_W2G64_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; shl.b32 %r43, %r40, 4; add.u32 %r18, %r18, %r43;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2G64_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
             mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_W2G64_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2G64_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    for sub in 0..4usize {
        let off = sub * 16;
        let sx_off = sub * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%r_sxs + {sx_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u64 %rd19, %rd26, %rd21;\n\
             ld.global.nc.L2::256B.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_gu_sx_substeps(&mut out, "%rw", "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    add.u64 %rd19, %rd5, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             add.u64 %rd19, %rd6, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hs1, [%rd19];\n\
             // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_gu_sx_substeps(&mut out, "%rwn", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u64 %rd19, %rd26, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_w8;\n\
             ld.global.nc.L2::256B.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn0, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd_s8;\n\
             ld.global.nc.b16 %hsn1, [%rd19];\n\
             // @E4M3X2_F16X2 %hs0 %sca\n\
             // @E4M3X2_F16X2 %hs1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_gu_sx_substeps(&mut out, "%rw", "{%fg4, %fg5, %fg6, %fg7}");
    out.push_str(
        "    // @E4M3X2_F16X2 %hsn0 %sca\n\
             // @E4M3X2_F16X2 %hsn1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_gu_sx_substeps(&mut out, "%rwn", "{%fu4, %fu5, %fu6, %fu7}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 4;\n\
             bra L_W2G64_KB;\n\
         L_W2G64_RED:\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r42, %r40, 13;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29; add.u32 %r28, %r28, %r42;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 2048], {%fu0, %fu1, %fu2, %fu3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fg4, %fg5, %fg6, %fg7};\n\
             st.shared.v4.f32 [%rd9 + 6144], {%fu4, %fu5, %fu6, %fu7};\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r1, 2; @%p2 bra L_W2G64_NEXT;\n\
             shl.b32 %r38, %r1, 12; add.u32 %r38, %r38, %r42; add.u32 %r38, %r38, %r29;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n\
             shl.b32 %r38, %r1, 4; add.u32 %r8, %r7, %r38;\n",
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
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2G64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg0;\n\
             st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2G64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fg1;\n\
             st.global.f32 [%rd11 + 32], %fg3;\n\
         L_W2G64_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2G64_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2G64_T0;\n\
         L_W2G64_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_moe_ptrtbl_zstc_down_bn128_256_f32
    //    Grid: (H / 128, grid_y, 1), Block: (256, 1, 1), SMEM: 16,384 B.
    //    Requires: H % 128 == 0, I == 512.
    //    Strict 0-ULP == sm120_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_down_bn128_256_f32(\n\
             .param .u64 p_act_in,\n\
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
             .shared .align 16 .b8 s_buf[16384];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa0, %hsa1, %hsna0, %hsna1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2DN_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2DN_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_W2DN_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2DN_BASE_OK;\n\
         L_W2DN_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2DN_EXIT;\n\
         L_W2DN_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r38, %r0, 7; and.b32 %r39, %r0, 127;\n\
             shr.u32 %r1, %r39, 5; and.b32 %r2, %r39, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r40, %r0, 5; and.b32 %r41, %r0, 31;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r42, %r38, 6; add.u32 %r5, %r5, %r42;\n\
             add.u32 %r7, %r5, %r3;\n\
             shl.b32 %r8, %r1, 4; add.u32 %r8, %r7, %r8;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 256; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shl.b32 %r9, %r1, 3; shl.b32 %r16, %r4, 1; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 32; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             mov.u64 %rd19, s_buf;\n\
             shl.b32 %r28, %r40, 10; shl.b32 %r29, %r41, 5; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd23, %r28; add.u64 %rd23, %rd19, %rd23;\n\
             shl.b32 %r28, %r3, 10; shl.b32 %r29, %r1, 8; add.u32 %r28, %r28, %r29;\n\
             shl.b32 %r29, %r4, 6; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd19, %rd24;\n\
             shl.b32 %r43, %r38, 13; cvt.u64.u32 %rd25, %r43; add.u64 %rd25, %rd19, %rd25;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd25, %rd21;\n\
             shl.b32 %r28, %r1, 11; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd22, %r28; add.u64 %rd22, %rd25, %rd22;\n\
             mov.u32 %r6, 0;\n\
         L_W2DN_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2DN_EXIT;\n\
             ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +    0];\n\
             ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 2048];\n\
             ld.global.nc.b16 %hsa0, [%rd6 +   0];\n\
             ld.global.nc.b16 %hsa1, [%rd6 + 256];\n\
             add.u32 %r17, %r6, %r40; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
             mov.b32 %xb4, 0; mov.b32 %xb5, 0; mov.b32 %xb6, 0; mov.b32 %xb7, 0;\n\
             @!%pr0 bra L_W2DN_XST;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r41, 4;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 +  0];\n\
             cvt.rn.f16x2.f32 %xb0, %fx1, %fx0; cvt.rn.f16x2.f32 %xb1, %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 16];\n\
             cvt.rn.f16x2.f32 %xb2, %fx5, %fx4; cvt.rn.f16x2.f32 %xb3, %fx7, %fx6;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7 + 32];\n\
             cvt.rn.f16x2.f32 %xb4, %fx1, %fx0; cvt.rn.f16x2.f32 %xb5, %fx3, %fx2;\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd7 + 48];\n\
             cvt.rn.f16x2.f32 %xb6, %fx5, %fx4; cvt.rn.f16x2.f32 %xb7, %fx7, %fx6;\n\
         L_W2DN_XST:\n\
             st.shared.v4.b32 [%rd23 +  0], {%xb0, %xb1, %xb2, %xb3};\n\
             st.shared.v4.b32 [%rd23 + 16], {%xb4, %xb5, %xb6, %xb7};\n\
             bar.sync 0;\n\
             ld.shared.v4.b32 {%xb0,  %xb1,  %xb2,  %xb3},  [%rd24 +  0];\n\
             ld.shared.v4.b32 {%xb4,  %xb5,  %xb6,  %xb7},  [%rd24 + 16];\n\
             ld.shared.v4.b32 {%xb8,  %xb9,  %xb10, %xb11}, [%rd24 + 32];\n\
             ld.shared.v4.b32 {%xb12, %xb13, %xb14, %xb15}, [%rd24 + 48];\n\
             bar.sync 0;\n",
    );
    for tile in 0..4usize {
        let sr = tile * 2048;
        let (cw, ch0, ch1, nw, nh0, nh1) = if (tile & 1) == 0 {
            ("%rw", "%hsa0", "%hsa1", "%rwn", "%hsna0", "%hsna1")
        } else {
            ("%rwn", "%hsna0", "%hsna1", "%rw", "%hsa0", "%hsa1")
        };
        if tile < 3 {
            let nw0 = (tile + 1) * 4096;
            let nw8 = nw0 + 2048;
            let ns0 = (tile + 1) * 512;
            let ns8 = ns0 + 256;
            let _ = writeln!(
                out,
                "    ld.global.nc.L2::256B.v4.u32 {{{nw}0, {nw}1, {nw}2, {nw}3}}, [%rd5 + {nw0}];\n\
                 \x20   ld.global.nc.L2::256B.v4.u32 {{{nw}4, {nw}5, {nw}6, {nw}7}}, [%rd5 + {nw8}];\n\
                 \x20   ld.global.nc.b16 {nh0}, [%rd6 + {ns0}];\n\
                 \x20   ld.global.nc.b16 {nh1}, [%rd6 + {ns8}];"
            );
        }
        let _ = writeln!(
            out,
            "    // @E4M3X2_F16X2 {ch0} %sca\n\
             \x20   // @E4M3X2_F16X2 {ch1} %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
        );
        emit_dn_xb_substeps(&mut out, cw, "{%fa0, %fa1, %fa2, %fa3}");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd21 + {sr}], {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd22 +    0];\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 +  512];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd22 + 1024];\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22 + 1536];\n\
             add.rn.f32 %fx4, %fx4, %fx0; add.rn.f32 %fx5, %fx5, %fx1;\n\
             add.rn.f32 %fx6, %fx6, %fx2; add.rn.f32 %fx7, %fx7, %fx3;\n\
             add.rn.f32 %fa0, %fa0, %fx4; add.rn.f32 %fa1, %fa1, %fx5;\n\
             add.rn.f32 %fa2, %fa2, %fx6; add.rn.f32 %fa3, %fa3, %fx7;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2DN_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2DN_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_W2DN_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2DN_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2DN_T0;\n\
         L_W2DN_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2b. sm120_nvfp4_moe_ptrtbl_zstc_down_bn64_f32
    //     128-thread, BN=64 low-register (<=60 regs, 2x fast19 occupancy, 4x fewer CTAs),
    //     native sm_120 e2m1x2/e4m3x2, 0-ULP == fast19 down_bn16_p2.
    //     Grid: (H / 64, grid_y, 1), Block: (128, 1, 1), SMEM: 8,192 B. Requires I == 512.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_down_bn64_f32(\n\
             .param .u64 p_act_in,\n\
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
             .shared .align 16 .b8 s_red[8192];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa0, %hsa1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>;\n\
             .reg .u64  %rd<24>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2DN64_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2DN64_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_W2DN64_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2DN64_BASE_OK;\n\
         L_W2DN64_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2DN64_EXIT;\n\
         L_W2DN64_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             add.u32 %r7, %r5, %r3;\n\
             shl.b32 %r8, %r1, 4; add.u32 %r8, %r7, %r8;\n\
             shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 256; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shl.b32 %r9, %r1, 3; shl.b32 %r16, %r4, 1; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd9, %r7, 32; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             mov.u64 %rd19, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd19, %rd21;\n\
             shl.b32 %r28, %r1, 11; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd22, %r28; add.u64 %rd22, %rd19, %rd22;\n\
             mov.u32 %r6, 0;\n\
         L_W2DN64_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2DN64_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_W2DN64_XLD;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r4, 5; shl.b32 %r19, %r1, 7; add.u32 %r18, %r18, %r19;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2DN64_XLD:\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_W2DN64_TILES;\n",
    );
    for sub in 0..8usize {
        let off = sub * 16;
        let (b0, b1) = (sub * 2, sub * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    out.push_str("L_W2DN64_TILES:\n");
    for tile in 0..4usize {
        let w0 = tile * 4096;
        let w8 = w0 + 2048;
        let s0 = tile * 512;
        let s8 = s0 + 256;
        let sr = tile * 2048;
        let _ = writeln!(
            out,
            "    ld.global.nc.L2::256B.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd5 + {w0}];\n\
             \x20   ld.global.nc.L2::256B.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd5 + {w8}];\n\
             \x20   ld.global.nc.b16 %hsa0, [%rd6 + {s0}];\n\
             \x20   ld.global.nc.b16 %hsa1, [%rd6 + {s8}];\n\
             \x20   // @E4M3X2_F16X2 %hsa0 %sca\n\
             \x20   // @E4M3X2_F16X2 %hsa1 %scb\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n\
             \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;"
        );
        emit_dn_xb_substeps(&mut out, "%rw", "{%fa0, %fa1, %fa2, %fa3}");
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd21 + {sr}], {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd22", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2DN64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2DN64_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_W2DN64_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2DN64_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2DN64_T0;\n\
         L_W2DN64_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2c & 2d. sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_f32 (m < 4)
    //        & sm120_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_f32 (m >= 4)
    //     128-thread, <=60 regs (66.7% occ = 2x fast19!), zero bar.sync in K-loop,
    //     native sm_120 e2m1x2/e4m3x2, 0-ULP == fast19 gu_bn16_p2.
    // ========================================================================
    for (kname, tag, bn_shift, ntiles) in [
        ("sm120_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_f32", "W2G16", 4usize, 1usize),
        ("sm120_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_f32", "W2G32", 5usize, 2usize),
    ] {
        let acc_decl = if ntiles == 1 {
            ".reg .f32  %fg<4>, %fu<4>, %fx<8>, %ft<4>, %fgsc2, %fusc2;"
        } else {
            ".reg .f32  %fg<8>, %fu<8>, %fx<8>, %ft<4>, %fgsc2, %fusc2;"
        };
        let _ = writeln!(
            out,
            ".visible .entry {kname}(\n\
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
             {{\n\
                 .shared .align 16 .b8 s_x[8192];\n\
                 .reg .pred %p<10>, %pr0;\n\
                 .reg .b16  %hs0, %hs1;\n\
                 .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
                 .reg .u32  %r<40>, %rw<8>, %r_sxp;\n\
                 .reg .u64  %rd<28>, %rd_w8, %rd_s8;\n\
                 {acc_decl}\n\
                 ld.param.u64 %rd0,  [p_x];\n\
                 ld.param.u64 %rd1,  [p_slab];\n\
                 ld.param.u64 %rd20, [p_ptrs];\n\
                 ld.param.u64 %rd2,  [p_scale2];\n\
                 ld.param.u64 %rd3,  [p_bucket_pairs];\n\
                 ld.param.u64 %rd13, [p_bucket_cnt];\n\
                 ld.param.u64 %rd17, [p_act_out];\n\
                 ld.param.u64 %rd18, [p_stride];\n\
                 ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
                 ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
                 ld.param.u32 %r12,  [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
                 mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
                 ld.global.nc.u32 %r35, [%rd8];\n\
                 setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_{tag}_EXIT;\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
                 ld.global.nc.u32 %r10, [%rd8];\n\
                 setp.eq.u32 %p0, %r10, 0; @%p0 bra L_{tag}_EXIT;\n\
                 setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_{tag}_PTRS;\n\
                 cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
                 bra L_{tag}_BASE_OK;\n\
             L_{tag}_PTRS:\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
                 ld.global.nc.u64 %rd8, [%rd8];\n\
                 setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_{tag}_EXIT;\n\
             L_{tag}_BASE_OK:\n\
                 mul.lo.u32 %r37, %r35, 3;\n\
                 cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
                 ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
                 ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
                 mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
                 shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
                 mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, {bn_shift};\n\
                 add.u32 %r7, %r5, %r3;\n\
                 shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
                 shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
                 mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
                 cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
                 cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
                 shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
                 shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd_s8, %r19;\n\
                 mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
                 cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
                 cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
                 mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
                 mov.u32 %r_sxp, s_x;\n\
                 shl.b32 %r16, %r1, 11; add.u32 %r_sxp, %r_sxp, %r16;\n\
                 shl.b32 %r16, %r2, 3;  add.u32 %r_sxp, %r_sxp, %r16;\n\
                 shr.u32 %r15, %r12, 7;\n\
                 mov.u32 %r6, 0;\n\
             L_{tag}_T0:\n\
                 setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{tag}_EXIT;\n\
                 add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
                 mov.u64 %rd7, %rd0;\n\
                 @!%pr0 bra L_{tag}_XP_OK;\n\
                 cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
                 ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
                 mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
                 shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             L_{tag}_XP_OK:\n\
                 mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
                 mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;"
        );
        if ntiles == 2 {
            out.push_str(
                "    mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;\n\
                     mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;\n",
            );
        }
        let _ = writeln!(
            out,
            "    mov.u32 %r25, %r1;\n\
             L_{tag}_KB:\n\
                 setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{tag}_RED;\n\
                 cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;"
        );
        for sub in 0..8usize {
            let off = sub * 16;
            let sx_off = sub * 256;
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
                 \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
                 \x20   st.shared.v2.b32 [%r_sxp + {sx_off}], {{%mb0, %mb1}};"
            );
        }
        for t in 0..ntiles {
            let fg_acc = if t == 0 { "{%fg0, %fg1, %fg2, %fg3}" } else { "{%fg4, %fg5, %fg6, %fg7}" };
            let fu_acc = if t == 0 { "{%fu0, %fu1, %fu2, %fu3}" } else { "{%fu4, %fu5, %fu6, %fu7}" };
            let _ = writeln!(
                out,
                "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;"
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n");
            }
            out.push_str(
                "    ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
                     shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n",
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n");
            }
            out.push_str(
                "    ld.global.nc.b16 %hs0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs1, [%rd19];\n\
                     // @E4M3X2_F16X2 %hs0 %sca\n\
                     // @E4M3X2_F16X2 %hs1 %scb\n\
                     prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                     prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
            );
            emit_gu_sx_substeps(&mut out, "%rw", fg_acc);
            out.push_str("    add.u64 %rd19, %rd26, %rd21;\n");
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n");
            }
            out.push_str(
                "    ld.global.nc.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
                     add.u64 %rd19, %rd27, %rd22;\n",
            );
            if t == 1 {
                out.push_str("    add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n");
            }
            out.push_str(
                "    ld.global.nc.b16 %hs0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs1, [%rd19];\n\
                     // @E4M3X2_F16X2 %hs0 %sca\n\
                     // @E4M3X2_F16X2 %hs1 %scb\n\
                     prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                     prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
            );
            emit_gu_sx_substeps(&mut out, "%rw", fu_acc);
        }
        let _ = writeln!(
            out,
            "    add.u32 %r25, %r25, 4;\n\
                 bra L_{tag}_KB;\n\
             L_{tag}_RED:\n\
                 bar.sync 0;\n\
                 mov.u64 %rd8, s_x;\n\
                 shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
                 cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
                 st.shared.v4.f32 [%rd9 +    0], {{%fg0, %fg1, %fg2, %fg3}};\n\
                 st.shared.v4.f32 [%rd9 + 2048], {{%fu0, %fu1, %fu2, %fu3}};"
        );
        if ntiles == 2 {
            out.push_str(
                "    st.shared.v4.f32 [%rd9 + 4096], {%fg4, %fg5, %fg6, %fg7};\n\
                     st.shared.v4.f32 [%rd9 + 6144], {%fu4, %fu5, %fu6, %fu7};\n",
            );
        }
        if ntiles == 1 {
            let _ = writeln!(
                out,
                "    bar.sync 0;\n\
                     setp.ne.u32 %p2, %r1, 0; @%p2 bra L_{tag}_NEXT;\n\
                     cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n\
                     mov.u32 %r8, %r7;"
            );
        } else {
            let _ = writeln!(
                out,
                "    bar.sync 0;\n\
                     setp.ge.u32 %p2, %r1, 2; @%p2 bra L_{tag}_NEXT;\n\
                     shl.b32 %r38, %r1, 12; add.u32 %r38, %r38, %r29;\n\
                     cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n\
                     shl.b32 %r38, %r1, 4; add.u32 %r8, %r7, %r38;"
            );
        }
        emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
        out.push_str(
            "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
                 mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;\n\
                 add.u64 %rd10, %rd10, 2048;\n",
        );
        emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
                 mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;\n\
                 mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
                 mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
                 mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
                 mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
                 shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
                 setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg0;\n\
                 st.global.f32 [%rd11 + 32], %fg2;\n\
                 add.u32 %r28, %r28, 1;\n\
                 setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg1;\n\
                 st.global.f32 [%rd11 + 32], %fg3;\n\
             L_{tag}_NEXT:\n\
                 add.u32 %r6, %r6, 8;\n\
                 setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_{tag}_EXIT;\n\
                 bar.sync 0;\n\
                 bra L_{tag}_T0;\n\
             L_{tag}_EXIT:\n\
                 ret;\n}}\n\n"
        );
    }

    // ========================================================================
    // 3. sm120_dma_mb_signal_u32
    //    Grid: (1, 1, 1), Block: (64, 1, 1).
    //    Inspects `p_exp_ptrs_vram[eid]` for all active experts `d_bucket_cnt[256..256+max_act]`:
    //    - WARM fast-path (zero cold experts): writes `0` to GPU-local `p_gpu_has_cold_elem` and
    //      releases `p_mb_ready_elem = 2` (skip sentinel, zero PCIe payload, zero `membar.sys`,
    //      zero CPU wait in `wait_prep_cold`).
    //    - COLD path (>= 1 cold expert): copies active expert IDs into per-layer mapped pinned
    //      host `p_mb_active[0..max_act]`, writes `1` to `p_gpu_has_cold_elem`, `membar.sys`, and
    //      releases `p_mb_ready_elem = 1` for lockstep Copy-Engine H2D staging overlapped behind
    //      Pass 1 VRAM MoE + `shared_down_proj`.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_dma_mb_signal_u32(\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u64 p_exp_ptrs_vram,\n\
             .param .u64 p_gpu_has_cold_elem,\n\
             .param .u64 p_mb_active,\n\
             .param .u64 p_mb_ready_elem,\n\
             .param .u32 p_max_act\n\
         )\n\
         {\n\
             .shared .u32 s_has_cold;\n\
             .reg .pred %p<5>;\n\
             .reg .u32 %r<7>;\n\
             .reg .u64 %rd<9>;\n\
             ld.param.u64 %rd0, [p_bucket_cnt];\n\
             ld.param.u64 %rd1, [p_exp_ptrs_vram];\n\
             ld.param.u64 %rd2, [p_gpu_has_cold_elem];\n\
             ld.param.u64 %rd3, [p_mb_active];\n\
             ld.param.u64 %rd4, [p_mb_ready_elem];\n\
             ld.param.u32 %r0,  [p_max_act];\n\
             mov.u32 %r1, %tid.x;\n\
             setp.eq.u32 %p0, %r1, 0;\n\
             @%p0 mov.u32 %r2, 0;\n\
             @%p0 st.shared.u32 [s_has_cold], %r2;\n\
             bar.sync 0;\n\
             mov.u32 %r3, 0xffffffff;\n\
             setp.lt.u32 %p1, %r1, %r0; @!%p1 bra L_DMSIG_CHK_BAR;\n\
             add.u32 %r4, %r1, 256;\n\
             cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;\n\
             ld.global.u32 %r3, [%rd5];\n\
             setp.lt.u32 %p2, %r3, 256; @!%p2 bra L_DMSIG_CHK_BAR;\n\
             cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 3; add.u64 %rd6, %rd1, %rd6;\n\
             ld.global.u64 %rd7, [%rd6];\n\
             setp.eq.u64 %p3, %rd7, 0; @!%p3 bra L_DMSIG_CHK_BAR;\n\
             mov.u32 %r5, 1;\n\
             st.shared.u32 [s_has_cold], %r5;\n\
         L_DMSIG_CHK_BAR:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r6, [s_has_cold];\n\
             setp.eq.u32 %p4, %r6, 0;\n\
             @%p4 bra L_DMSIG_WARM;\n\
             @!%p1 bra L_DMSIG_COLD_BAR;\n\
             cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;\n\
             st.global.wt.u32 [%rd8], %r3;\n\
         L_DMSIG_COLD_BAR:\n\
             bar.sync 0;\n\
             @!%p0 bra L_DMSIG_DONE;\n\
             mov.u32 %r5, 1;\n\
             st.global.u32 [%rd2], %r5;\n\
             membar.sys;\n\
             st.release.sys.global.u32 [%rd4], %r5;\n\
             bra L_DMSIG_DONE;\n\
         L_DMSIG_WARM:\n\
             @!%p0 bra L_DMSIG_DONE;\n\
             mov.u32 %r5, 0;\n\
             st.global.u32 [%rd2], %r5;\n\
             mov.u32 %r5, 2;\n\
             st.release.sys.global.u32 [%rd4], %r5;\n\
         L_DMSIG_DONE:\n\
             ret;\n\
         }\n\n",
    );

    // ========================================================================
    // 4. sm120_dma_mb_wait_prep_cold
    //    Grid: (1, 1, 1), Block: (256, 1, 1).
    //    Checks GPU-local L2 flag `p_gpu_has_cold_elem` first: if 0 (warm layer), writes
    //    `0xffffffff` sentinels and exits immediately (~0.8 us, zero PCIe poll, zero bar.sync!).
    //    Otherwise spins until CPU `dma_stream` finishes staging cold experts
    //    (`p_mb_cpu_done_elem != 0`), then copies token counts and scatters cold staged VRAM
    //    pointers into `p_stage_ptrs_dst` for Pass 2 MoE.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_dma_mb_wait_prep_cold(\n\
             .param .u64 p_gpu_has_cold_elem,\n\
             .param .u64 p_mb_cpu_done_elem,\n\
             .param .u64 p_mb_cold_cnt_elem,\n\
             .param .u64 p_mb_cold_eids,\n\
             .param .u64 p_mb_cold_ptrs,\n\
             .param .u64 p_bucket_cnt_src,\n\
             .param .u64 p_bucket_cnt_cold,\n\
             .param .u64 p_stage_ptrs_dst,\n\
             .param .u32 p_max_act\n\
         )\n\
         {\n\
             .shared .u32 s_ncold;\n\
             .reg .pred %p<3>;\n\
             .reg .u32 %r<10>;\n\
             .reg .u64 %rd<15>;\n\
             ld.param.u64 %rd14, [p_gpu_has_cold_elem];\n\
             ld.param.u64 %rd5, [p_bucket_cnt_cold];\n\
             ld.param.u32 %r0,  [p_max_act];\n\
             mov.u32 %r1, %tid.x;\n\
             ld.global.u32 %r2, [%rd14];\n\
             setp.eq.u32 %p0, %r2, 0;\n\
             @%p0 bra L_DMW_ZERO;\n\
             ld.param.u64 %rd0, [p_mb_cpu_done_elem];\n\
             ld.param.u64 %rd1, [p_mb_cold_cnt_elem];\n\
             ld.param.u64 %rd2, [p_mb_cold_eids];\n\
             ld.param.u64 %rd3, [p_mb_cold_ptrs];\n\
             ld.param.u64 %rd4, [p_bucket_cnt_src];\n\
             ld.param.u64 %rd6, [p_stage_ptrs_dst];\n\
             setp.ne.u32 %p0, %r1, 0; @%p0 bra L_DMW_SYNC;\n\
             mov.u32 %r2, 0;\n\
         L_DMW_POLL:\n\
             ld.acquire.sys.global.u32 %r3, [%rd0];\n\
             setp.ne.u32 %p0, %r3, 0; @%p0 bra L_DMW_GOT;\n\
             add.u32 %r2, %r2, 1;\n\
             setp.ge.u32 %p0, %r2, 5000000; @%p0 bra L_DMW_TIMEOUT;\n\
             nanosleep.u32 200;\n\
             bra L_DMW_POLL;\n\
         L_DMW_TIMEOUT:\n\
             mov.u32 %r4, 0;\n\
             st.shared.u32 [s_ncold], %r4;\n\
             bra L_DMW_SYNC;\n\
         L_DMW_GOT:\n\
             ld.global.cv.u32 %r4, [%rd1];\n\
             st.shared.u32 [s_ncold], %r4;\n\
         L_DMW_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r5, [s_ncold];\n\
             setp.eq.u32 %p0, %r5, 0; @%p0 bra L_DMW_ZERO;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.u32 %r6, [%rd8];\n\
             add.u64 %rd9, %rd5, %rd7; st.global.u32 [%rd9], %r6;\n\
             setp.lt.u32 %p1, %r1, %r0; @!%p1 bra L_DMW_EXIT;\n\
             add.u32 %r7, %r1, 256;\n\
             cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
             setp.lt.u32 %p2, %r1, %r5; @!%p2 bra L_DMW_SENTINEL;\n\
             add.u64 %rd11, %rd2, %rd7; ld.global.cv.u32 %r8, [%rd11];\n\
             st.global.u32 [%rd10], %r8;\n\
             cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 3; add.u64 %rd12, %rd3, %rd12;\n\
             ld.global.cv.u64 %rd13, [%rd12];\n\
             cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 3; add.u64 %rd11, %rd6, %rd11;\n\
             st.global.u64 [%rd11], %rd13;\n\
             bra L_DMW_EXIT;\n\
         L_DMW_ZERO:\n\
             setp.lt.u32 %p1, %r1, %r0; @!%p1 bra L_DMW_EXIT;\n\
             add.u32 %r7, %r1, 256;\n\
             cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
         L_DMW_SENTINEL:\n\
             mov.u32 %r9, 0xffffffff;\n\
             st.global.u32 [%rd10], %r9;\n\
         L_DMW_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    emit_sm120_moe_mxf4_dec_gu(
        &mut out,
        "sm120_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn16_sk4_f32",
        "W2MXG16",
        1,
    );
    emit_sm120_moe_mxf4_dec_gu(
        &mut out,
        "sm120_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn32_sk4_f32",
        "W2MXG32",
        2,
    );
    emit_sm120_moe_mxf4_dec_down(
        &mut out,
        "sm120_nvfp4_moe_ptrtbl_mxf4_dec_down_bn32_sk4_f32",
        "W2MXD32",
        2,
    );
    emit_sm120_moe_mxf4_dec_down(
        &mut out,
        "sm120_nvfp4_moe_ptrtbl_mxf4_dec_down_bn64_sk4_f32",
        "W2MXD64",
        4,
    );
    emit_w2_moe_zstc_down_bn8_p2(&mut out);
    emit_w2_moe_zstc_gu_bn8_p2(&mut out);
    emit_w2_moe_zstc_down_bn16_p2(&mut out);
    emit_sm120_moe_mxf4_dec_gu_bn16_2wg(&mut out);
    emit_w2_moe_mxf4_gu_bn64_k128_2s_tiled(&mut out);
    emit_w2_moe_mxf4_down_bn128_k128_2s_tiled(&mut out);
    emit_w2_moe_bucket_p2_scan_tiles128(&mut out);
    emit_w2_moe_tiles128_from_cnt(&mut out);
    emit_w2_moe_mxf4_gu_bm128_bn64_k128_2s_qout(&mut out);
    emit_w2_moe_mxf4_down_bm128_bn64_k128_2s(&mut out);
    emit_w2_moe_mxf4_gu_bm128_bn64_k128_3s_ldm_qout(&mut out);
    emit_w2_moe_mxf4_down_bm128_bn128_k128_3s_ldm(&mut out);

    out
}

/// 10b. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn16_2wg_sk4_f32` (w2-r25 R25.3)
/// 256-thread (2 warp-groups x 4 warps = 8 warps/CTA = 2,048 active warps at M=1 on 170-SM RTX 5090):
/// wg=0 computes Gate[0..15] and wg=1 computes Up[0..15] in parallel with 2-stage cross-K-iter prefetch
/// and streaming `.cs.L2::256B` weight loads. Strict 0-ULP == `mxf4_dec_gu_bn16_sk4` & `bn32_sk4`.
fn emit_sm120_moe_mxf4_dec_gu_bn16_2wg(out: &mut String) {
    out.push_str(
        ".visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_dec_gu_bn16_2wg_sk4_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_out_xq,\n\
             .param .u64 p_out_xs,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost_in,\n\
             .param .f32 p_boost_out\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[4096];\n\
             .reg .pred %p<16>, %p_odd, %p_hi, %p_r30, %p_r40, %p_r41, %p_nz, %pq, %pr0, %psb0, %p_up, %p_nx;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %hf0;\n\
             .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1, %sfn0, %sfn1;\n\
             .reg .b32  %xb0, %xb1, %xb2, %xb3, %xsf0, %xsf1, %xsfa, %xsfb;\n\
             .reg .b32  %v<4>, %w<4>, %wn<4>, %qt<2>, %qa<4>;\n\
             .reg .u32  %r<46>, %qn0, %qn1, %qnt, %rsb;\n\
             .reg .u64  %rd<32>, %rd_w8, %rd_oxq, %rd_oxs;\n\
             .reg .f32  %cg<4>, %cu<4>, %fx<8>, %ft<4>, %fs2g, %fs2u, %finvb, %fboost;\n\
             .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd13, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.ge.u32 %p0, %r35, 256; @%p0 bra L_W2MX2W_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2MX2W_EXIT;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd21, [p_slab];\n\
             ld.param.u64 %rd20, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_pairs];\n\
             ld.param.u64 %rd_oxq, [p_out_xq];\n\
             ld.param.u64 %rd_oxs, [p_out_xs];\n\
             ld.param.u64 %rd22, [p_stride];\n\
             ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r36, [p_off_uw]; ld.param.u32 %r37, [p_off_us];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost_in];\n\
             ld.param.f32 %fboost, [p_boost_out];\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_W2MX2W_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd22; add.u64 %rd8, %rd21, %rd8;\n\
             bra L_W2MX2W_BOK;\n\
         L_W2MX2W_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2MX2W_EXIT;\n\
         L_W2MX2W_BOK:\n\
             mul.lo.u32 %r38, %r35, 3; cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fs2g, [%rd9 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rd9 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_up, %r40, 1;\n\
             selp.u32 %r41, %r36, %r26, %p_up;\n\
             selp.u32 %r42, %r37, %r27, %p_up;\n\
             and.b32 %r39, %r4, 1; setp.ne.u32 %p_odd, %r39, 0;\n\
             and.b32 %r39, %r4, 2; setp.ne.u32 %p_hi, %r39, 0;\n\
             setp.eq.u32 %p_r40, %r4, 0; setp.eq.u32 %p_r41, %r4, 1;\n\
             or.pred %p11, %p_r40, %p_r41;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             shl.b32 %r16, %r14, 3; cvt.u64.u32 %rd_w8, %r16;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r41; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shr.u32 %r13, %r12, 4;\n\
             selp.u32 %r16, %r7, %r8, %p_r40;\n\
             mul.wide.u32 %rd9, %r16, %r13;\n\
             cvt.u64.u32 %rd6, %r42; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_W2MX2W_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2MX2W_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10; and.pred %psb0, %p_r40, %pr0;\n\
             mov.u64 %rd7, %rd0; mov.u64 %rd9, %rd1;\n\
             @!%pr0 bra L_W2MX2W_XPOK;\n\
             cvt.u64.u32 %rd19, %r17; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
             ld.global.nc.u32 %r17, [%rd19]; shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd19, %r9; add.u64 %rd7, %rd7, %rd19; add.u64 %rd7, %rd0, %rd7;\n\
             mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;\n\
         L_W2MX2W_XPOK:\n\
             mov.f32 %cg0, 0.0; mov.f32 %cg1, 0.0; mov.f32 %cg2, 0.0; mov.f32 %cg3, 0.0;\n\
             mov.u32 %r18, %r1;\n\
             setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_W2MX2W_RED;\n\
             shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
             shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %xsf0, 0; mov.b32 %xsf1, 0; mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
             add.u64 %rd19, %rd7, %rd10; @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd19];\n\
             add.u64 %rd19, %rd9, %rd11; @%psb0 ld.global.nc.v2.u32 {%xsf0, %xsf1}, [%rd19];\n\
             add.u64 %rd23, %rd5, %rd10; add.u64 %rd24, %rd6, %rd11;\n\
             add.u64 %rd19, %rd23, %rd_w8;\n\
             ld.global.cs.L2::256B.v4.u32 {%w0,  %w1,  %w2,  %w3},  [%rd23];\n\
             ld.global.cs.L2::256B.v4.u32 {%wn0, %wn1, %wn2, %wn3}, [%rd19];\n\
             @%p11 ld.global.cs.v2.u32 {%sfn0, %sfn1}, [%rd24];\n\
         L_W2MX2W_KB:\n",
    );
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%xb0", "%xb1", "%xb2", "%xb3");
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%wn0", "%wn1", "%wn2", "%wn3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %sfa0, %sfn0; mov.b32 %sfa1, %sfn1;\n\
             mov.b32 %xsfa, %xsf0; mov.b32 %xsfb, %xsf1;\n\
             add.u32 %r43, %r18, 4;\n\
             setp.lt.u32 %p_nx, %r43, %r15;\n\
             @!%p_nx bra L_W2MX2W_MMA;\n\
             shl.b32 %r20, %r43, 6; cvt.u64.u32 %rd10, %r20;\n\
             shl.b32 %r21, %r43, 3; cvt.u64.u32 %rd11, %r21;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %xsf0, 0; mov.b32 %xsf1, 0; mov.b32 %sfn0, 0; mov.b32 %sfn1, 0;\n\
             add.u64 %rd19, %rd7, %rd10; @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd19];\n\
             add.u64 %rd19, %rd9, %rd11; @%psb0 ld.global.nc.v2.u32 {%xsf0, %xsf1}, [%rd19];\n\
             add.u64 %rd23, %rd5, %rd10; add.u64 %rd24, %rd6, %rd11;\n\
             add.u64 %rd19, %rd23, %rd_w8;\n\
             ld.global.cs.L2::256B.v4.u32 {%w0,  %w1,  %w2,  %w3},  [%rd23];\n\
             ld.global.cs.L2::256B.v4.u32 {%wn0, %wn1, %wn2, %wn3}, [%rd19];\n\
             @%p11 ld.global.cs.v2.u32 {%sfn0, %sfn1}, [%rd24];\n\
         L_W2MX2W_MMA:\n\
             mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cg0, %cg1, %cg2, %cg3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%xb0, %xb1}, {%cg0, %cg1, %cg2, %cg3}, %sfa0, {0, 0}, %xsfa, {0, 0};\n\
             mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cg0, %cg1, %cg2, %cg3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%xb2, %xb3}, {%cg0, %cg1, %cg2, %cg3}, %sfa1, {0, 0}, %xsfb, {0, 0};\n\
             mov.u32 %r18, %r43;\n\
             @%p_nx bra L_W2MX2W_KB;\n\
         L_W2MX2W_RED:\n\
             mov.u64 %rd17, s_red;\n\
             shl.b32 %r44, %r40, 11;\n\
             shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23; add.u32 %r22, %r22, %r44;\n\
             cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;\n\
             st.shared.v4.f32 [%rd18], {%cg0, %cg1, %cg2, %cg3};\n\
             bar.sync 0;\n\
             or.b32 %r44, %r40, %r1; setp.ne.u32 %p2, %r44, 0; @%p2 bra L_W2MX2W_NEXT;\n\
             cvt.u64.u32 %rd18, %r23; add.u64 %rd18, %rd17, %rd18;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    out.push_str(
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g;\n\
             mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
             add.u64 %rd18, %rd18, 2048;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    out.push_str(
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u;\n\
             mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
             mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
             mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
             mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
             mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
             mov.u32 %r30, %r5;\n\
             setp.eq.u64 %p12, %rd_oxs, 0;\n\
             @!%p12 bra L_W2MX2W_QOUT;\n\
             add.u32 %r31, %r30, %r3;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2MX2W_NEXT;\n\
             cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
             ld.global.nc.u32 %r29, [%rd19];\n\
             mul.wide.u32 %rd19, %r29, %r11; cvt.u64.u32 %rd18, %r31; add.u64 %rd19, %rd19, %rd18;\n\
             shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd_oxq, %rd19;\n\
             st.global.f32 [%rd19 +  0], %cg0;\n\
             st.global.f32 [%rd19 + 32], %cg2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2MX2W_NEXT;\n\
             cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
             ld.global.nc.u32 %r29, [%rd19];\n\
             mul.wide.u32 %rd19, %r29, %r11; cvt.u64.u32 %rd18, %r31; add.u64 %rd19, %rd19, %rd18;\n\
             shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd_oxq, %rd19;\n\
             st.global.f32 [%rd19 +  0], %cg1;\n\
             st.global.f32 [%rd19 + 32], %cg3;\n\
             bra L_W2MX2W_NEXT;\n\
         L_W2MX2W_QOUT:\n\
             setp.eq.u32 %p13, %r3, 0;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10;\n\
             cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
             mov.u32 %r29, 0; @%p3 ld.global.nc.u32 %r29, [%rd19];\n\
             and.pred %p_r30, %p13, %p3;\n",
    );
    emit_swiglu_row_quant_g16_moe(out, "%cg0", "%cg2", "%r29", "%r30");
    out.push_str(
        "    add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10;\n\
             cvt.u64.u32 %rd19, %r28; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd14, %rd19;\n\
             mov.u32 %r29, 0; @%p4 ld.global.nc.u32 %r29, [%rd19];\n\
             and.pred %p_r30, %p13, %p4;\n",
    );
    emit_swiglu_row_quant_g16_moe(out, "%cg1", "%cg3", "%r29", "%r30");
    out.push_str(
        "L_W2MX2W_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2MX2W_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2MX2W_T0;\n\
         L_W2MX2W_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 10c. `sm120_w2_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32` (w2-r25 R25.3, 0-ULP == fast15 + .cs.L2::256B)
fn emit_w2_moe_zstc_gu_bn8_p2(out: &mut String) {
    let emit_xb = |o: &mut String, acc: &str, w_base: usize| {
        for sub in 0..8usize {
            let w_idx = w_base + (sub >> 1);
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let xb0 = sub * 2;
            let xb1 = xb0 + 1;
            if is_hi {
                let _ = writeln!(
                    o,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            } else {
                let _ = writeln!(
                    o,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            }
        }
    };
    out.push_str(
        ".visible .entry sm120_w2_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32(\n\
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
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<10>, %pr0, %p_nx;\n\
             .reg .b16  %hsg, %hsu;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<4>, %ft<2>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0,  [p_x];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32,  [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12,  [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2MGU8_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2MGU8_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_W2MGU8_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2MGU8_BASE_OK;\n\
         L_W2MGU8_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2MGU8_EXIT;\n\
         L_W2MGU8_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fgsc2, [%rd9 + 0];\n\
             ld.global.nc.f32 %fusc2, [%rd9 + 4];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5,  %r26; add.u64 %rd5,  %rd8, %rd5;  add.u64 %rd5,  %rd5,  %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6,  %r27; add.u64 %rd6,  %rd8, %rd6;  add.u64 %rd6,  %rd6,  %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.u32 %r6, 0;\n\
         L_W2MGU8_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2MGU8_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_W2MGU8_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2MGU8_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2MGU8_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd26, %rd20; ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; ld.global.cs.b16 %hsg, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd20; ld.global.cs.b16 %hsu, [%rd19];\n\
         L_W2MGU8_KB:\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_W2MGU8_XOK;\n",
    );
    for sub in 0..8usize {
        let off = sub * 16;
        let (b0, b1) = (sub * 2, sub * 2 + 1);
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    out.push_str(
        "L_W2MGU8_XOK:\n\
             // @E4M3X2_F16X2 %hsg %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_xb(out, "{%fg0, %fg1, %fg2, %fg3}", 0);
    out.push_str(
        "    add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd5, %rd20;\n\
             @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd6, %rd20;\n\
             @%p_nx ld.global.cs.b16 %hsg, [%rd19];\n\
             // @E4M3X2_F16X2 %hsu %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_xb(out, "{%fu0, %fu1, %fu2, %fu3}", 4);
    out.push_str(
        "    @!%p_nx bra L_W2MGU8_RED;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd26, %rd20;\n\
             ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd27, %rd20;\n\
             ld.global.cs.b16 %hsu, [%rd19];\n\
             mov.u32 %r25, %r38;\n\
             bra L_W2MGU8_KB;\n\
         L_W2MGU8_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2MGU8_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_w2_sk4_tree_reduce_v2(out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             add.u64 %rd10, %rd10, 1024;\n",
    );
    emit_w2_sk4_tree_reduce_v2(out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2MGU8_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2MGU8_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg1;\n\
         L_W2MGU8_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2MGU8_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2MGU8_T0;\n\
         L_W2MGU8_EXIT:\n\
             ret;\n}\n\n",
    );
}

/// 10d. `sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32` (w2-r25 R25.3, 0-ULP == fast19 + .cs.L2::256B)
fn emit_w2_moe_zstc_down_bn16_p2(out: &mut String) {
    let emit_sub = |o: &mut String, wa_base: usize, wb_base: usize| {
        for sub in 0..8usize {
            let wa = format!("%rw{}", wa_base + (sub >> 1));
            let wb = format!("%rw{}", wb_base + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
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
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
                );
            } else {
                let _ = writeln!(
                    o,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
                );
            }
        }
    };
    out.push_str(
        ".visible .entry sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn16_p2_f32(\n\
             .param .u64 p_act_in,\n\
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
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<10>, %pr0, %p_nx;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<36>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2MDN16_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2MDN16_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_W2MDN16_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2MDN16_BASE_OK;\n\
         L_W2MDN16_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2MDN16_EXIT;\n\
         L_W2MDN16_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9,  %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r14; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd28, %rd5, %rd11; add.u64 %rd5, %rd5, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9,  %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9,  %rd9,  %rd10;\n\
             mul.wide.u32 %rd11, %r8, %r13; add.u64 %rd11, %rd11, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd29, %rd6, %rd11; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r6, 0;\n\
         L_W2MDN16_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2MDN16_EXIT;\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_W2MDN16_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2MDN16_XP_OK:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2MDN16_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; ld.global.cs.b16 %hsa0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; ld.global.cs.b16 %hsa1, [%rd19];\n\
         L_W2MDN16_KB:\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p_nx ld.global.cs.b16 %hsb0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; @%p_nx ld.global.cs.b16 %hsb1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             // @E4M3X2_F16X2 %hsa1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_sub(out, 0, 4);
    out.push_str(
        "    @!%p_nx bra L_W2MDN16_RED;\n\
             mov.u32 %r25, %r38;\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd28, %rd20; @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p_nx ld.global.cs.b16 %hsa0, [%rd19];\n\
             add.u64 %rd19, %rd29, %rd20; @%p_nx ld.global.cs.b16 %hsa1, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsb0 %sca\n\
             // @E4M3X2_F16X2 %hsb1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_sub(out, 8, 12);
    out.push_str(
        "    @!%p_nx bra L_W2MDN16_RED;\n\
             mov.u32 %r25, %r38;\n\
             bra L_W2MDN16_KB;\n\
         L_W2MDN16_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2MDN16_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2MDN16_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2MDN16_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_W2MDN16_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2MDN16_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2MDN16_T0;\n\
         L_W2MDN16_EXIT:\n\
             ret;\n}\n\n",
    );
}

fn emit_w2_sk4_tree_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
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

fn emit_w2_zstc_bn8_substeps_w(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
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

/// 10. `sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32` (w2-r24 R24.4, 0-ULP == fast15 BN=8 + L2::256B)
fn emit_w2_moe_zstc_down_bn8_p2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 10. sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32 (w2-r24 R24.4, L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32(\n\
             .param .u64 p_act_in,\n\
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
             .shared .align 16 .b8 s_red[1024];\n\
             .reg .pred %p<10>, %pr0, %p_nx;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2, %fw;\n\
             ld.param.u64 %rd0,  [p_act_in];\n\
             ld.param.u64 %rd1,  [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2,  [p_scale2];\n\
             ld.param.u64 %rd3,  [p_bucket_pairs];\n\
             ld.param.u64 %rd4,  [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26,  [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11,  [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_W2MDN8_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_W2MDN8_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_W2MDN8_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_W2MDN8_BASE_OK;\n\
         L_W2MDN8_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_W2MDN8_EXIT;\n\
         L_W2MDN8_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9 + 8];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd9, %r7, %r14; cvt.u64.u32 %rd10, %r9; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd14, %rd3, %rd9; add.u64 %rd15, %rd4, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.u32 %r6, 0;\n\
         L_W2MDN8_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_W2MDN8_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_W2MDN8_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_W2MDN8_XP_OK:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_W2MDN8_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.cs.b16 %hsa, [%rd19];\n\
         L_W2MDN8_KB:\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_nx ld.global.cs.b16 %hsb, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_w2_zstc_bn8_substeps_w(out, "{%fa0, %fa1, %fa2, %fa3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_W2MDN8_RED;\n\
             mov.u32 %r25, %r38;\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_nx ld.global.cs.L2::256B.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_nx ld.global.cs.b16 %hsa, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsb %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_w2_zstc_bn8_substeps_w(out, "{%fa0, %fa1, %fa2, %fa3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_W2MDN8_RED;\n\
             mov.u32 %r25, %r38;\n\
             bra L_W2MDN8_KB;\n\
         L_W2MDN8_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_W2MDN8_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_w2_sk4_tree_reduce_v2(out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_W2MDN8_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_W2MDN8_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fa1;\n\
         L_W2MDN8_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_W2MDN8_EXIT;\n\
             bar.sync 0;\n\
             bra L_W2MDN8_T0;\n\
         L_W2MDN8_EXIT:\n\
             ret;\n}\n\n",
    );
}

fn emit_w2_moe_gu_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x;  add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gx,  %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szx;\n\
         \x20   mov.u64 %rdt3, s_wg; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwg, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   mov.u64 %rdt3, s_wu; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwu, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;  add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   add.u64 %rdt4, %rd_gs, %rdt1;\n\
         \x20   mov.u64 %rdt3, s_xs;  add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s0 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   mov.u64 %rdt3, s_wgs; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s1 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   mov.u64 %rdt3, s_wus; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s2 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_w2_moe_dn_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gx, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szx;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_w; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   add.u64 %rdt4, %rd_gw0, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 +    0], [%rdt4], 16, %r_szw0;\n\
         \x20   add.u64 %rdt4, %rd_gw1, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 + 4096], [%rdt4], 16, %r_szw1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;  add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_xs; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gs, %rdt1;\n\
         \x20   @%p_s0 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_ws; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s1 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 11. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32` (w2-r24 R24.4, 0-ULP == fast15 + L2::256B)
fn emit_w2_moe_mxf4_gu_bn64_k128_2s_tiled(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 11. sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32 (w2-r24 R24.4)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32(\n\
             .param .u64 p_xb,\n\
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
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<12>, %p_s0, %p_s1, %p_s2, %p_bm<4>, %p_hn;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szw, %r_szs, %r_st, %r_kb, %r_nk;\n\
             .reg .u64  %rd<12>, %rd_gx, %rd_gwg, %rd_gwu, %rd_gs, %rdt<6>;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %finvb, %ft;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2GU24_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 6;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2GU24_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_W2GU24_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r8, [%rdt0];\n\
             shr.u32 %r9, %r8, 3;\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_m;    add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r9;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
         L_W2GU24_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2GU24_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2GU24_BOK;\n\
         L_W2GU24_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_W2GU24_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rdt0 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             setp.lt.u32 %p1, %r17, %r10;\n\
             selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             ld.param.u64 %rd_gx, [p_xb];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx, %rd_gx, %rdt0;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11;\n\
             selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %rt0, [p_off_gw]; cvt.u64.u32 %rd_gwg, %rt0; add.u64 %rd_gwg, %rd2, %rd_gwg; add.u64 %rd_gwg, %rd_gwg, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_uw]; cvt.u64.u32 %rd_gwu, %rt0; add.u64 %rd_gwu, %rd2, %rd_gwu; add.u64 %rd_gwu, %rd_gwu, %rdt0;\n\
             setp.lt.u32 %p_s0, %r0, 64;\n\
             setp.ge.u32 %p1, %r0, 64;  setp.lt.u32 %p2, %r0, 128; and.pred %p_s1, %p1, %p2;\n\
             setp.ge.u32 %p1, %r0, 128; setp.lt.u32 %p2, %r0, 192; and.pred %p_s2, %p1, %p2;\n\
             and.b32 %r23, %r0, 63; shl.b32 %r_ss_off, %r23, 3;\n\
             mov.u32 %r_szs, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_W2GU24_SC1;\n\
             setp.lt.u32 %p1, %r23, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r23; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_xs]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_W2GU24_SCDN;\n\
         L_W2GU24_SC1:\n\
             or.pred %p1, %p_s1, %p_s2; @!%p1 bra L_W2GU24_SCDN;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_gs]; ld.param.u32 %rt1, [p_off_us];\n\
             selp.u32 %rt0, %rt0, %rt1, %p_s1;\n\
             cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_W2GU24_SCDN:\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             setp.gt.u32 %p_bm0, %r10, %r26;\n\
             add.u32 %rt0, %r26, 8;  setp.gt.u32 %p_bm1, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 16; setp.gt.u32 %p_bm2, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 24; setp.gt.u32 %p_bm3, %r10, %rt0;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    mov.u32 %r_kb, 0;\n    mov.u32 %r_st, 0;\n");
    emit_w2_moe_gu_k128_cp_async(out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_W2GU24_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_W2GU24_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_w2_moe_gu_k128_cp_async(out, "%r_nk", "%rt3");
    out.push_str(
        "L_W2GU24_COMP:\n\
             @!%p_bm0 bra L_W2GU24_NEXT;\n\
             shl.b32 %rt0, %r_st, 12;\n\
             shl.b32 %rt1, %r_st, 9;\n\
             add.u32 %r33, %rt0, %r28;\n\
             add.u32 %r34, %rt1, %r29;\n\
             add.u32 %r35, %rt0, %r31;\n\
             add.u32 %rt2, %rt1, %r32;\n",
    );
    for ks2 in 0..2usize {
        let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
        let s_off = ks2 * 4;
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_x;  add.u32 %rt0, %r33, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r33, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r34; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
             \x20   @%p_bm1 ld.shared.b32 %b2, [%rdt1 +  512]; @%p_bm1 ld.shared.b32 %b3, [%rdt2 +  512]; @%p_bm1 ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
             \x20   @%p_bm2 ld.shared.b32 %b4, [%rdt1 + 1024]; @%p_bm2 ld.shared.b32 %b5, [%rdt2 + 1024]; @%p_bm2 ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
             \x20   @%p_bm3 ld.shared.b32 %b6, [%rdt1 + 1536]; @%p_bm3 ld.shared.b32 %b7, [%rdt2 + 1536]; @%p_bm3 ld.shared.b32 %sfb3, [%rdt3 + {s3}];",
            s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
        );
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_wg; add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_wgs; cvt.u64.u32 %rdt4, %rt2; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg0, %cg1, %cg2, %cg3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg0, %cg1, %cg2, %cg3}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   @!%p_bm1 bra L_W2GU24_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg4, %cg5, %cg6, %cg7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%cg4, %cg5, %cg6, %cg7}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
             \x20   @!%p_bm2 bra L_W2GU24_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg8, %cg9, %cg10, %cg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%cg8, %cg9, %cg10, %cg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
             \x20   @!%p_bm3 bra L_W2GU24_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg12, %cg13, %cg14, %cg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%cg12, %cg13, %cg14, %cg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
             L_W2GU24_U_{ks2}:\n\
             \x20   mov.u64 %rdt0, s_wu; add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_wus; cvt.u64.u32 %rdt4, %rt2; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu0, %cu1, %cu2, %cu3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cu0, %cu1, %cu2, %cu3}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   @!%p_bm1 bra L_W2GU24_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu4, %cu5, %cu6, %cu7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%cu4, %cu5, %cu6, %cu7}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
             \x20   @!%p_bm2 bra L_W2GU24_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu8, %cu9, %cu10, %cu11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%cu8, %cu9, %cu10, %cu11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
             \x20   @!%p_bm3 bra L_W2GU24_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu12, %cu13, %cu14, %cu15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%cu12, %cu13, %cu14, %cu15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
             L_W2GU24_D_{ks2}:"
        );
    }
    out.push_str(
        "L_W2GU24_NEXT:\n\
             @!%p_hn bra L_W2GU24_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_W2GU24_KB;\n\
         L_W2GU24_EPI:\n\
             @!%p_bm0 bra L_W2GU24_EXIT;\n\
             ld.param.u64 %rd5, [p_act];\n\
             add.u32 %r28, %r16, %r25; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2GU24_EXIT;");
        }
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r26; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_W2GU24_E{bm}_R1;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c2};\n\
             L_W2GU24_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_W2GU24_E{bm}_DN;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c3};\n\
             L_W2GU24_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_W2GU24_EXIT:\n    ret;\n}\n\n");
}

/// 12. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32` (w2-r24 R24.4, 0-ULP == fast15 + L2::256B)
fn emit_w2_moe_mxf4_down_bn128_k128_2s_tiled(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 12. sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32 (w2-r24 R24.4)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32(\n\
             .param .u64 p_ab,\n\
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
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_wt[64];\n\
             .reg .pred %p<12>, %p_s0, %p_s1, %p_bm<4>, %p_hn;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szw0, %r_szw1, %r_szs, %r_st, %r_kb, %r_nk;\n\
             .reg .u64  %rd<12>, %rd_gx, %rd_gw0, %rd_gw1, %rd_gs, %rdt<6>;\n\
             .reg .f32  %c<32>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2DN24_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 6;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2DN24_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd6, [p_wts];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd6, %rd6, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_W2DN24_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r8, [%rdt1];\n\
             add.u64 %rdt1, %rd6, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
             mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; st.shared.f32 [%rdt0], %fwt;\n\
         L_W2DN24_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2DN24_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2DN24_BOK;\n\
         L_W2DN24_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_W2DN24_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 7;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             setp.lt.u32 %p1, %r17, %r10;\n\
             selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             ld.param.u64 %rd_gx, [p_ab];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx, %rd_gx, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_dw]; cvt.u64.u32 %rd7, %rt0; add.u64 %rd7, %rd2, %rd7;\n\
             sub.u32 %r22, %r11, 1;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw0, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rd_gw0, %rd7, %rdt0; add.u64 %rd_gw0, %rd_gw0, %rdt1;\n\
             add.u32 %r21, %r16, %r17; add.u32 %r21, %r21, 64; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; add.u64 %rd_gw1, %rd7, %rdt0; add.u64 %rd_gw1, %rd_gw1, %rdt1;\n\
             setp.lt.u32 %p_s0, %r0, 64;\n\
             setp.ge.u32 %p_s1, %r0, 128;\n\
             mov.u32 %r_szs, 0; mov.u32 %r_ss_off, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_W2DN24_SC1;\n\
             shl.b32 %r_ss_off, %r0, 3;\n\
             setp.lt.u32 %p1, %r0, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_as]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_W2DN24_SCDN;\n\
         L_W2DN24_SC1:\n\
             @!%p_s1 bra L_W2DN24_SCDN;\n\
             sub.u32 %r23, %r0, 128; shl.b32 %r_ss_off, %r23, 3;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_ds]; cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_W2DN24_SCDN:\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 5;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             setp.gt.u32 %p_bm0, %r10, %r26;\n\
             add.u32 %rt0, %r26, 8;  setp.gt.u32 %p_bm1, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 16; setp.gt.u32 %p_bm2, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 24; setp.gt.u32 %p_bm3, %r10, %rt0;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str("    mov.u32 %r_kb, 0;\n    mov.u32 %r_st, 0;\n");
    emit_w2_moe_dn_k128_cp_async(out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_W2DN24_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_W2DN24_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_w2_moe_dn_k128_cp_async(out, "%r_nk", "%rt3");
    out.push_str(
        "L_W2DN24_COMP:\n\
             @!%p_bm0 bra L_W2DN24_NEXT;\n\
             shl.b32 %rt0, %r_st, 12; add.u32 %r33, %rt0, %r28;\n\
             shl.b32 %rt1, %r_st, 9;  add.u32 %r34, %rt1, %r29;\n\
             shl.b32 %rt0, %r_st, 13; add.u32 %r35, %rt0, %r31;\n\
             shl.b32 %rt1, %r_st, 10; add.u32 %rt2, %rt1, %r32;\n",
    );
    for ks2 in 0..2usize {
        let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
        let s_off = ks2 * 4;
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_x;  add.u32 %rt0, %r33, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r33, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r34; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
             \x20   @%p_bm1 ld.shared.b32 %b2, [%rdt1 +  512]; @%p_bm1 ld.shared.b32 %b3, [%rdt2 +  512]; @%p_bm1 ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
             \x20   @%p_bm2 ld.shared.b32 %b4, [%rdt1 + 1024]; @%p_bm2 ld.shared.b32 %b5, [%rdt2 + 1024]; @%p_bm2 ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
             \x20   @%p_bm3 ld.shared.b32 %b6, [%rdt1 + 1536]; @%p_bm3 ld.shared.b32 %b7, [%rdt2 + 1536]; @%p_bm3 ld.shared.b32 %sfb3, [%rdt3 + {s3}];",
            s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
        );
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_w; add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %rt2; add.u64 %rdt3, %rdt3, %rdt4;"
        );
        for an in 0..2usize {
            let ao = an * 1024;
            let aso = an * 128 + s_off;
            let cb0 = an * 16;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %a0, [%rdt1 + {a0}]; ld.shared.b32 %a2, [%rdt2 + {a0}];\n\
                 \x20   ld.shared.b32 %a1, [%rdt1 + {a1}]; ld.shared.b32 %a3, [%rdt2 + {a1}];\n\
                 \x20   ld.shared.b32 %sfa, [%rdt3 + {aso}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   @!%p_bm1 bra L_W2DN24_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c4}, %c{c5}, %c{c6}, %c{c7}}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%c{c4}, %c{c5}, %c{c6}, %c{c7}}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   @!%p_bm2 bra L_W2DN24_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c8}, %c{c9}, %c{c10}, %c{c11}}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%c{c8}, %c{c9}, %c{c10}, %c{c11}}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   @!%p_bm3 bra L_W2DN24_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c12}, %c{c13}, %c{c14}, %c{c15}}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%c{c12}, %c{c13}, %c{c14}, %c{c15}}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
                 L_W2DN24_A{an}_{ks2}:",
                a0 = ao, a1 = ao + 512,
                c0 = cb0, c1 = cb0+1, c2 = cb0+2, c3 = cb0+3,
                c4 = cb0+4, c5 = cb0+5, c6 = cb0+6, c7 = cb0+7,
                c8 = cb0+8, c9 = cb0+9, c10 = cb0+10, c11 = cb0+11,
                c12 = cb0+12, c13 = cb0+13, c14 = cb0+14, c15 = cb0+15
            );
        }
    }
    out.push_str(
        "L_W2DN24_NEXT:\n\
             @!%p_hn bra L_W2DN24_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_W2DN24_KB;\n\
         L_W2DN24_EPI:\n\
             @!%p_bm0 bra L_W2DN24_EXIT;\n\
             ld.param.u64 %rd5, [p_tmp];\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r16, %r25; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8;\n\
             \x20   setp.lt.u32 %p4, %r28, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("W2DN24_{an}_{bm}");
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2DN24_ENDAN_{an};");
            }
            let _ = writeln!(
                out,
                "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r26; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2;\n\
                 \x20   mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; ld.shared.u32 %rt0, [%rdt0];\n\
                 \x20   mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; ld.shared.f32 %fwt, [%rdt0];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c0}, %c{c0}, %fwt; mul.rn.f32 %c{c2}, %c{c2}, %fwt;\n\
                 \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
                 \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
                 \x20   @%p4 st.global.f32 [%rdt0 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rdt0 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2;\n\
                 \x20   mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; ld.shared.u32 %rt0, [%rdt0];\n\
                 \x20   mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; ld.shared.f32 %fwt, [%rdt0];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c1}, %c{c1}, %fwt; mul.rn.f32 %c{c3}, %c{c3}, %fwt;\n\
                 \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
                 \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
                 \x20   @%p4 st.global.f32 [%rdt0 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rdt0 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(out, "L_W2DN24_ENDAN_{an}:");
    }
    out.push_str("L_W2DN24_EXIT:\n    ret;\n}\n");
}

/// 13. `sm120_w2_moe_bucket_p2_scan_tiles128_f32` (w2-r28 R28.1a)
/// Drop-in replacement for `q4_moe_bucket_p2_scan_tiles_f32` emitting `BM=128` tile metadata
/// (`tiles[e] = (cnt[e] + 127) >> 7`) into `bucket_cnt[768]` and `bucket_cnt[1024..]`.
/// Leaves `bucket_cnt[0..768]` byte-identical so `q4_moe_bucket_p3_scatter_f32` works unchanged!
fn emit_w2_moe_bucket_p2_scan_tiles128(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 13. sm120_w2_moe_bucket_p2_scan_tiles128_f32 (w2-r28 R28.1a)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_moe_bucket_p2_scan_tiles128_f32(\n\
             .param .u64 p_part,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u32 p_P\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_act[264];\n\
             .shared .align 16 .u32 s_ws[16];\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<26>;\n\
             .reg .u64  %rd<12>;\n\
             ld.param.u64 %rd10, [p_part];\n\
             ld.param.u64 %rd0,  [p_bucket_cnt];\n\
             ld.param.u32 %r23,  [p_P];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r4, %r0, 5;\n\
             and.b32 %r5, %r0, 31;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;\n\
             add.u64 %rd2, %rd0, %rd1;\n\
             add.u64 %rd11, %rd10, %rd1;\n\
             mov.u32 %r1, 0;\n\
             mov.u32 %r24, 0;\n\
         L_W2P2T128_SCAN:\n\
             setp.ge.u32 %p0, %r24, %r23;\n\
             @%p0 bra L_W2P2T128_SCAN_DONE;\n\
             ld.global.u32 %r25, [%rd11];\n\
             st.global.u32 [%rd11], %r1;\n\
             add.u32 %r1, %r1, %r25;\n\
             add.u64 %rd11, %rd11, 1024;\n\
             add.u32 %r24, %r24, 1;\n\
             bra L_W2P2T128_SCAN;\n\
         L_W2P2T128_SCAN_DONE:\n\
             st.global.u32 [%rd2], %r1;\n\
             mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1;\n\
             mov.u32 %r2, 0xffffffff;\n\
             st.shared.u32 [%rd4], %r2;\n\
             setp.gt.u32 %p0, %r1, 0;\n\
             vote.sync.ballot.b32 %r2, %p0, 0xffffffff;\n\
             popc.b32 %r3, %r2;\n\
             mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1;\n\
             and.b32 %r6, %r2, %r6;\n\
             popc.b32 %r6, %r6;\n\
             setp.eq.u32 %p1, %r5, 0;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             @%p1 st.shared.u32 [%rd5], %r3;\n\
             bar.sync 0;\n\
             mov.u32 %r7, 0;\n\
             mov.u32 %r8, 0;\n\
         L_W2P2T128_WSUM:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_W2P2T128_SCAT;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             ld.shared.u32 %r9, [%rd5];\n\
             add.u32 %r7, %r7, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_W2P2T128_WSUM;\n\
         L_W2P2T128_SCAT:\n\
             add.u32 %r7, %r7, %r6;\n\
             @!%p0 bra L_W2P2T128_WR1;\n\
             cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             st.shared.u32 [%rd6], %r0;\n\
         L_W2P2T128_WR1:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r9, [%rd4];\n\
             st.global.u32 [%rd2 + 1024], %r9;\n\
             mov.u32 %r10, %r1;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p4, %r5, 31;\n\
             mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r10;\n\
             bar.sync 0;\n\
             mov.u32 %r12, 0;\n\
             mov.u32 %r8, 0;\n\
         L_W2P2T128_CWS:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_W2P2T128_CWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8];\n\
             add.u32 %r12, %r12, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_W2P2T128_CWS;\n\
         L_W2P2T128_CWD:\n\
             sub.u32 %r13, %r10, %r1;\n\
             add.u32 %r13, %r13, %r12;\n\
             st.global.u32 [%rd2 + 2048], %r13;\n\
             add.u32 %r14, %r1, 127; shr.u32 %r14, %r14, 7;\n\
             mov.u32 %r15, %r14;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             bar.sync 0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r15;\n\
             bar.sync 0;\n\
             mov.u32 %r16, 0;\n\
             mov.u32 %r8, 0;\n\
         L_W2P2T128_TWS:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_W2P2T128_TWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8];\n\
             add.u32 %r16, %r16, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_W2P2T128_TWS;\n\
         L_W2P2T128_TWD:\n\
             sub.u32 %r17, %r15, %r14;\n\
             add.u32 %r17, %r17, %r16;\n\
             setp.eq.u32 %p5, %r0, 255;\n\
             add.u32 %r18, %r17, %r14;\n\
             @%p5 st.global.u32 [%rd0 + 3072], %r18;\n\
             shl.b32 %r19, %r0, 16;\n\
             add.u64 %rd9, %rd0, 4096;\n\
             mov.u32 %r20, 0;\n\
         L_W2P2T128_EMIT:\n\
             setp.ge.u32 %p2, %r20, %r14;\n\
             @%p2 bra L_W2P2T128_EXIT;\n\
             add.u32 %r21, %r17, %r20;\n\
             or.b32  %r22, %r19, %r20;\n\
             cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;\n\
             st.global.u32 [%rd8], %r22;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_W2P2T128_EMIT;\n\
         L_W2P2T128_EXIT:\n\
             ret;\n}\n",
    );
}

/// 14. `sm120_w2_moe_tiles128_from_cnt_f32` (w2-r28 R28.1a)
/// Builds `BM=128` tile metadata from already-populated `bucket_cnt[0..256]` (fallback for `bucket_par`).
fn emit_w2_moe_tiles128_from_cnt(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 14. sm120_w2_moe_tiles128_from_cnt_f32 (w2-r28 R28.1a)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_moe_tiles128_from_cnt_f32(\n\
             .param .u64 p_bucket_cnt\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_ws[16];\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<24>;\n\
             .reg .u64  %rd<10>;\n\
             ld.param.u64 %rd0, [p_bucket_cnt];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r4, %r0, 5;\n\
             and.b32 %r5, %r0, 31;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;\n\
             add.u64 %rd2, %rd0, %rd1;\n\
             ld.global.nc.u32 %r1, [%rd2];\n\
             add.u32 %r14, %r1, 127; shr.u32 %r14, %r14, 7;\n\
             mov.u32 %r15, %r14;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             setp.eq.u32 %p4, %r5, 31;\n\
             mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r15;\n\
             bar.sync 0;\n\
             mov.u32 %r16, 0;\n\
             mov.u32 %r8, 0;\n\
         L_W2T128_TWS:\n\
             setp.ge.u32 %p2, %r8, %r4;\n\
             @%p2 bra L_W2T128_TWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8];\n\
             add.u32 %r16, %r16, %r9;\n\
             add.u32 %r8, %r8, 1;\n\
             bra L_W2T128_TWS;\n\
         L_W2T128_TWD:\n\
             sub.u32 %r17, %r15, %r14;\n\
             add.u32 %r17, %r17, %r16;\n\
             setp.eq.u32 %p5, %r0, 255;\n\
             add.u32 %r18, %r17, %r14;\n\
             @%p5 st.global.u32 [%rd0 + 3072], %r18;\n\
             shl.b32 %r19, %r0, 16;\n\
             add.u64 %rd9, %rd0, 4096;\n\
             mov.u32 %r20, 0;\n\
         L_W2T128_EMIT:\n\
             setp.ge.u32 %p2, %r20, %r14;\n\
             @%p2 bra L_W2T128_EXIT;\n\
             add.u32 %r21, %r17, %r20;\n\
             or.b32  %r22, %r19, %r20;\n\
             cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;\n\
             st.global.u32 [%rd8], %r22;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_W2T128_EMIT;\n\
         L_W2T128_EXIT:\n\
             ret;\n}\n",
    );
}

fn emit_w2_moe_gu128_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   add.u64 %rdt4, %rd_gx0, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 +    0], [%rdt4], 16, %r_szx0;\n\
         \x20   add.u64 %rdt4, %rd_gx1, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 + 4096], [%rdt4], 16, %r_szx1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_wg; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwg, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   mov.u64 %rdt3, s_wu; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwu, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   add.u64 %rdt4, %rd_gs, %rdt1;\n\
         \x20   mov.u64 %rdt3, s_xs; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s0 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;  add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_wgs; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s1 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   mov.u64 %rdt3, s_wus; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s2 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

fn emit_w2_moe_dn128_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   add.u64 %rdt4, %rd_gx0, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 +    0], [%rdt4], 16, %r_szx0;\n\
         \x20   add.u64 %rdt4, %rd_gx1, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3 + 4096], [%rdt4], 16, %r_szx1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_w; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gw, %rdt0;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   add.u64 %rdt4, %rd_gs, %rdt1;\n\
         \x20   mov.u64 %rdt3, s_xs; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s0 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;  add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_ws; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s1 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 15. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_2s_qout_f32` (w2-r28 R28.1a)
/// Lean-verified (`Wave2BlackwellR28.lean`): `37,888 B` SMEM (2 CTAs/SM), streaming `%b0/%b1/%sfb0`
/// (<=110 regs), `BM=128` halves expert weight reloads (`509 -> 272` tiles @ M=2025) and fuses
/// warp-shuffle `NVFP4-g16` `qout` directly into `d_act` (zero-alloc, strict `0-ULP`!).
fn emit_w2_moe_mxf4_gu_bm128_bn64_k128_2s_qout(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 15. sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_2s_qout_f32 (w2-r28 R28.1a)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_2s_qout_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_out_xq,\n\
             .param .u64 p_out_xs,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost,\n\
             .param .f32 p_boost_out\n\
         )\n\
         .maxnreg 128\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_wg[8192];\n\
             .shared .align 16 .b8  s_wu[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_wgs[256];\n\
             .shared .align 16 .u32 s_wus[256];\n\
             .shared .align 16 .u32 s_m[128];\n\
             .shared .align 16 .u32 s_orow[128];\n\
             .reg .pred %p<14>, %p_s0, %p_s1, %p_s2, %p_bm<8>, %p_hn, %p_qout, %p_r30, %p_r3eq0, %p_nz, %pq, %p_tch_ok;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %hf0, %a<4>, %au<4>, %b<2>, %sfa, %sfu, %sfb0;\n\
             .reg .u32  %r<38>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx0, %r_szx1, %r_szw, %r_szs, %r_st, %r_kb, %r_nk;\n\
             .reg .u32  %r_tch, %qn0, %qn1, %qnt, %rsb;\n\
             .reg .u64  %rd<20>, %rd_gx0, %rd_gx1, %rd_gwg, %rd_gwu, %rd_gs, %rd_oxq, %rd_oxs, %rdt<6>;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %finvb, %fboost, %ft;\n\
             .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2GU128_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 7;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2GU128_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_W2GU128_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r8, [%rdt0];\n\
             shr.u32 %r9, %r8, 3;\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_m;    add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r9;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
         L_W2GU128_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2GU128_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2GU128_BOK;\n\
         L_W2GU128_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
             setp.eq.u64 %p0, %rd2, 0; @%p0 bra L_W2GU128_EXIT;\n\
         L_W2GU128_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rdt0 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             ld.param.u64 %rd5, [p_xb];\n\
             setp.lt.u32 %p1, %r17, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx0, %rd5, %rdt0;\n\
             add.u32 %rt1, %r17, 64; setp.lt.u32 %p1, %rt1, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %rt1; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx1, %rd5, %rdt0;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11;\n\
             selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %rt0, [p_off_gw]; cvt.u64.u32 %rd_gwg, %rt0; add.u64 %rd_gwg, %rd2, %rd_gwg; add.u64 %rd_gwg, %rd_gwg, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_uw]; cvt.u64.u32 %rd_gwu, %rt0; add.u64 %rd_gwu, %rd2, %rd_gwu; add.u64 %rd_gwu, %rd_gwu, %rdt0;\n\
             setp.lt.u32 %p_s0, %r0, 128;\n\
             setp.ge.u32 %p1, %r0, 128; setp.lt.u32 %p2, %r0, 192; and.pred %p_s1, %p1, %p2;\n\
             setp.ge.u32 %p_s2, %r0, 192;\n\
             mov.u32 %r_szs, 0; mov.u32 %r_ss_off, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_W2GU128_SC1;\n\
             shl.b32 %r_ss_off, %r0, 3;\n\
             setp.lt.u32 %p1, %r0, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_xs]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_W2GU128_SCDN;\n\
         L_W2GU128_SC1:\n\
             and.b32 %r23, %r0, 63; shl.b32 %r_ss_off, %r23, 3;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_gs]; ld.param.u32 %rt1, [p_off_us];\n\
             selp.u32 %rt0, %rt0, %rt1, %p_s1;\n\
             cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_W2GU128_SCDN:\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 6;\n\
             setp.gt.u32 %p_bm0, %r10, %r26;\n\
             add.u32 %rt0, %r26,  8; setp.gt.u32 %p_bm1, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 16; setp.gt.u32 %p_bm2, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 24; setp.gt.u32 %p_bm3, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 32; setp.gt.u32 %p_bm4, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 40; setp.gt.u32 %p_bm5, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 48; setp.gt.u32 %p_bm6, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 56; setp.gt.u32 %p_bm7, %r10, %rt0;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    mov.u32 %r_kb, 0;\n    mov.u32 %r_st, 0;\n");
    emit_w2_moe_gu128_k128_cp_async(out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_W2GU128_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_W2GU128_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_w2_moe_gu128_k128_cp_async(out, "%r_nk", "%rt3");
    out.push_str(
        "L_W2GU128_COMP:\n\
             @!%p_bm0 bra L_W2GU128_NEXT;\n\
             shl.b32 %rt0, %r_st, 13; add.u32 %r33, %rt0, %r28;\n\
             shl.b32 %rt1, %r_st, 10; add.u32 %r34, %rt1, %r29;\n\
             shl.b32 %rt0, %r_st, 12; add.u32 %r35, %rt0, %r31;\n\
             shl.b32 %rt1, %r_st,  9; add.u32 %r36, %rt1, %r32;\n",
    );
    for ks2 in 0..2usize {
        let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
        let s_off = ks2 * 4;
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_wg;  add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_wgs; cvt.u64.u32 %rdt4, %r36; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %a0,  [%rdt1 +   0]; ld.shared.b32 %a2,  [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %a1,  [%rdt1 + 512]; ld.shared.b32 %a3,  [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
             \x20   mov.u64 %rdt0, s_wu;  add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_wus; cvt.u64.u32 %rdt4, %r36; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %au0, [%rdt1 +   0]; ld.shared.b32 %au2, [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %au1, [%rdt1 + 512]; ld.shared.b32 %au3, [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfu, [%rdt3 + {s_off}];\n\
             \x20   mov.u64 %rdt0, s_x;  add.u32 %rt0, %r33, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r33, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r34; add.u64 %rdt3, %rdt3, %rdt4;"
        );
        for bm in 0..8usize {
            let x_off = bm * 512;
            let xs_off = s_off + bm * 64;
            let c0 = bm * 4;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2GU128_D_{ks2};");
            }
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%rdt1 + {x_off}]; ld.shared.b32 %b1, [%rdt2 + {x_off}]; ld.shared.b32 %sfb0, [%rdt3 + {xs_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cg{c0}, %cg{c1}, %cg{c2}, %cg{c3}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cg{c0}, %cg{c1}, %cg{c2}, %cg{c3}}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%cu{c0}, %cu{c1}, %cu{c2}, %cu{c3}}}, {{%au0, %au1, %au2, %au3}}, {{%b0, %b1}}, {{%cu{c0}, %cu{c1}, %cu{c2}, %cu{c3}}}, %sfu, {{0, 0}}, %sfb0, {{0, 0}};",
                c0 = c0, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3
            );
        }
        let _ = writeln!(out, "L_W2GU128_D_{ks2}:");
    }
    out.push_str(
        "L_W2GU128_NEXT:\n\
             @!%p_hn bra L_W2GU128_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_W2GU128_KB;\n\
         L_W2GU128_EPI:\n\
             @!%p_bm0 bra L_W2GU128_EXIT;\n\
             ld.param.u64 %rd_oxq, [p_out_xq];\n\
             ld.param.u64 %rd_oxs, [p_out_xs];\n\
             ld.param.f32 %fboost, [p_boost_out];\n\
             setp.ne.u64 %p_qout, %rd_oxs, 0;\n\
             add.u32 %r_tch, %r16, %r25;\n\
             setp.lt.u32 %p_tch_ok, %r_tch, %r11;\n\
             setp.eq.u32 %p_r3eq0, %r3, 0;\n\
             and.pred %p_r3eq0, %p_r3eq0, %p_tch_ok;\n\
             add.u32 %r28, %r_tch, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2GU128_EXIT;");
        }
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
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r26; add.u32 %r30, %r30, {m_off};\n\
             \x20   @%p_qout bra L_W2GU128_Q{bm};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_W2GU128_E{bm}_R1;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_oxq, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c2};\n\
             L_W2GU128_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_W2GU128_E{bm}_DN;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_oxq, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c3};\n\
             \x20   bra L_W2GU128_E{bm}_DN;\n\
             L_W2GU128_Q{bm}:\n\
             \x20   setp.lt.u32 %p6, %r30, %r10;\n\
             \x20   mov.u32 %rt0, 0;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   @%p6 ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   and.pred %p_r30, %p_r3eq0, %p6;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
        emit_swiglu_row_quant_g16_moe(out, &format!("%cg{}", c), &format!("%cg{}", c + 2), "%rt0", "%r_tch");
        let _ = writeln!(
            out,
            "    add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;\n\
             \x20   mov.u32 %rt0, 0;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   @%p7 ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   and.pred %p_r30, %p_r3eq0, %p7;"
        );
        emit_swiglu_row_quant_g16_moe(out, &format!("%cg{}", c + 1), &format!("%cg{}", c + 3), "%rt0", "%r_tch");
        let _ = writeln!(out, "L_W2GU128_E{bm}_DN:");
    }
    out.push_str("L_W2GU128_EXIT:\n    ret;\n}\n");
}

/// 16. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn64_k128_2s_f32` (w2-r28 R28.1a + R28.1b)
/// Lean-verified (`Wave2BlackwellR28.lean`): `28,672 B` SMEM (3 CTAs/SM), `%c<32>` (<=80 regs),
/// `BM=128, BN=64`. `p_out_bf16 == 0` -> strict `0-ULP` FP32; `p_out_bf16 != 0` -> L2-resident
/// `BF16` `d_tmp_out` (`63.3 MiB < 96 MiB` L2, eliminates >5.3 GB HBM traffic across 40 layers!).
fn emit_w2_moe_mxf4_down_bm128_bn64_k128_2s(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 16. sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn64_k128_2s_f32 (w2-r28 R28.1)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn64_k128_2s_f32(\n\
             .param .u64 p_ab,\n\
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
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost,\n\
             .param .u32 p_out_bf16\n\
         )\n\
         .maxnreg 80\n\
         {\n\
             .shared .align 16 .b8  s_x[16384];\n\
             .shared .align 16 .b8  s_w[8192];\n\
             .shared .align 16 .u32 s_xs[512];\n\
             .shared .align 16 .u32 s_ws[256];\n\
             .shared .align 16 .u32 s_orow[128];\n\
             .shared .align 16 .f32 s_wt[128];\n\
             .reg .pred %p<12>, %p_s0, %p_s1, %p_bm<8>, %p_hn, %p_bf16;\n\
             .reg .b16  %hb0, %hb1;\n\
             .reg .b32  %hbp, %a<4>, %b<2>, %sfa, %sfb0;\n\
             .reg .u32  %r<38>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx0, %r_szx1, %r_szw, %r_szs, %r_st, %r_kb, %r_nk;\n\
             .reg .u64  %rd<12>, %rd_gx0, %rd_gx1, %rd_gw, %rd_gs, %rdt<6>;\n\
             .reg .f32  %c<32>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2DN128_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 7;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2DN128_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd6, [p_wts];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd6, %rd6, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_W2DN128_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r8, [%rdt1];\n\
             add.u64 %rdt1, %rd6, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
             mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; st.shared.f32 [%rdt0], %fwt;\n\
         L_W2DN128_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2DN128_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2DN128_BOK;\n\
         L_W2DN128_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
             setp.eq.u64 %p0, %rd2, 0; @%p0 bra L_W2DN128_EXIT;\n\
         L_W2DN128_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             ld.param.u64 %rd5, [p_ab];\n\
             setp.lt.u32 %p1, %r17, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx0, %rd5, %rdt0;\n\
             add.u32 %rt1, %r17, 64; setp.lt.u32 %p1, %rt1, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %rt1; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx1, %rd5, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_dw]; cvt.u64.u32 %rd7, %rt0; add.u64 %rd7, %rd2, %rd7;\n\
             sub.u32 %r22, %r11, 1;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18;\n\
             add.u64 %rd_gw, %rd7, %rdt0; add.u64 %rd_gw, %rd_gw, %rdt1;\n\
             setp.lt.u32 %p_s0, %r0, 128;\n\
             setp.ge.u32 %p1, %r0, 128; setp.lt.u32 %p2, %r0, 192; and.pred %p_s1, %p1, %p2;\n\
             mov.u32 %r_szs, 0; mov.u32 %r_ss_off, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_W2DN128_SC1;\n\
             shl.b32 %r_ss_off, %r0, 3;\n\
             setp.lt.u32 %p1, %r0, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_as]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_W2DN128_SCDN;\n\
         L_W2DN128_SC1:\n\
             @!%p_s1 bra L_W2DN128_SCDN;\n\
             sub.u32 %r23, %r0, 128; shl.b32 %r_ss_off, %r23, 3;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_ds]; cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_W2DN128_SCDN:\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 6;\n\
             setp.gt.u32 %p_bm0, %r10, %r26;\n\
             add.u32 %rt0, %r26,  8; setp.gt.u32 %p_bm1, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 16; setp.gt.u32 %p_bm2, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 24; setp.gt.u32 %p_bm3, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 32; setp.gt.u32 %p_bm4, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 40; setp.gt.u32 %p_bm5, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 48; setp.gt.u32 %p_bm6, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 56; setp.gt.u32 %p_bm7, %r10, %rt0;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str("    mov.u32 %r_kb, 0;\n    mov.u32 %r_st, 0;\n");
    emit_w2_moe_dn128_k128_cp_async(out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_W2DN128_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_W2DN128_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_w2_moe_dn128_k128_cp_async(out, "%r_nk", "%rt3");
    out.push_str(
        "L_W2DN128_COMP:\n\
             @!%p_bm0 bra L_W2DN128_NEXT;\n\
             shl.b32 %rt0, %r_st, 13; add.u32 %r33, %rt0, %r28;\n\
             shl.b32 %rt1, %r_st, 10; add.u32 %r34, %rt1, %r29;\n\
             shl.b32 %rt0, %r_st, 12; add.u32 %r35, %rt0, %r31;\n\
             shl.b32 %rt1, %r_st,  9; add.u32 %r36, %rt1, %r32;\n",
    );
    for ks2 in 0..2usize {
        let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
        let s_off = ks2 * 4;
        let _ = writeln!(
            out,
            "    mov.u64 %rdt0, s_w;  add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %r36; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %a0,  [%rdt1 +   0]; ld.shared.b32 %a2,  [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %a1,  [%rdt1 + 512]; ld.shared.b32 %a3,  [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
             \x20   mov.u64 %rdt0, s_x;  add.u32 %rt0, %r33, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r33, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r34; add.u64 %rdt3, %rdt3, %rdt4;"
        );
        for bm in 0..8usize {
            let x_off = bm * 512;
            let xs_off = s_off + bm * 64;
            let c0 = bm * 4;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2DN128_D_{ks2};");
            }
            let _ = writeln!(
                out,
                "    ld.shared.b32 %b0, [%rdt1 + {x_off}]; ld.shared.b32 %b1, [%rdt2 + {x_off}]; ld.shared.b32 %sfb0, [%rdt3 + {xs_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{c0}, %c{c1}, %c{c2}, %c{c3}}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};",
                c0 = c0, c1 = c0 + 1, c2 = c0 + 2, c3 = c0 + 3
            );
        }
        let _ = writeln!(out, "L_W2DN128_D_{ks2}:");
    }
    out.push_str(
        "L_W2DN128_NEXT:\n\
             @!%p_hn bra L_W2DN128_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_W2DN128_KB;\n\
         L_W2DN128_EPI:\n\
             @!%p_bm0 bra L_W2DN128_EXIT;\n\
             ld.param.u64 %rd5, [p_tmp];\n\
             ld.param.u32 %rt0, [p_out_bf16]; setp.ne.u32 %p_bf16, %rt0, 0;\n\
             add.u32 %r28, %r16, %r25; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2DN128_EXIT;");
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r26; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_W2DN128_E{bm}_R1;\n\
             \x20   cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2;\n\
             \x20   mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; ld.shared.f32 %fwt, [%rdt0];\n\
             \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
             \x20   mul.rn.f32 %c{c0}, %c{c0}, %fwt; mul.rn.f32 %c{c2}, %c{c2}, %fwt;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   @%p_bf16 bra L_W2DN128_B0_{bm};\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %c{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %c{c2};\n\
             \x20   bra L_W2DN128_E{bm}_R1;\n\
             L_W2DN128_B0_{bm}:\n\
             \x20   shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   cvt.rn.bf16x2.f32 %hbp, %c{c2}, %c{c0}; mov.b32 {{%hb0, %hb1}}, %hbp;\n\
             \x20   @%p4 st.global.b16 [%rdt0 +  0], %hb0;\n\
             \x20   @%p5 st.global.b16 [%rdt0 + 16], %hb1;\n\
             L_W2DN128_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_W2DN128_E{bm}_DN;\n\
             \x20   cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2;\n\
             \x20   mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; ld.shared.f32 %fwt, [%rdt0];\n\
             \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
             \x20   mul.rn.f32 %c{c1}, %c{c1}, %fwt; mul.rn.f32 %c{c3}, %c{c3}, %fwt;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   @%p_bf16 bra L_W2DN128_B1_{bm};\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %c{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %c{c3};\n\
             \x20   bra L_W2DN128_E{bm}_DN;\n\
             L_W2DN128_B1_{bm}:\n\
             \x20   shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   cvt.rn.bf16x2.f32 %hbp, %c{c3}, %c{c1}; mov.b32 {{%hb0, %hb1}}, %hbp;\n\
             \x20   @%p4 st.global.b16 [%rdt0 +  0], %hb0;\n\
             \x20   @%p5 st.global.b16 [%rdt0 + 16], %hb1;\n\
             L_W2DN128_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_W2DN128_EXIT:\n    ret;\n}\n");
}

fn emit_w2_moe_inc_mod3(out: &mut String, reg: &str, tmp: &str, pred: &str) {
    let _ = writeln!(
        out,
        "    add.u32 {tmp}, {reg}, 1; setp.eq.u32 {pred}, {tmp}, 3; selp.u32 {reg}, 0, {tmp}, {pred};"
    );
}

fn emit_w2_moe_gu128_3s_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13;\n\
         \x20   add.u32 %rt3, %r_sx_st, %rt2;\n\
         \x20   add.u64 %rdt2, %rd_gx0, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 +    0], [%rdt2], 16, %r_szx0;\n\
         \x20   add.u64 %rdt2, %rd_gx1, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 + 4096], [%rdt2], 16, %r_szx1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12;\n\
         \x20   add.u32 %rt3, %r_swg_st, %rt2; add.u64 %rdt2, %rd_gwg, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3], [%rdt2], 16, %r_szw;\n\
         \x20   add.u32 %rt3, %r_swu_st, %rt2; add.u64 %rdt2, %rd_gwu, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3], [%rdt2], 16, %r_szw;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10;\n\
         \x20   add.u32 %rt3, %r_sxs_st, %rt2; add.u64 %rdt2, %rd_gxs, %rdt1; @%p_txs cp.async.ca.shared.global [%rt3], [%rdt2], 8, %r_szxs;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;\n\
         \x20   add.u32 %rt3, %r_swgs_st, %rt2; add.u64 %rdt2, %rd_gwgs, %rdt1; @%p_tws cp.async.ca.shared.global [%rt3], [%rdt2], 8, %r_szws;\n\
         \x20   add.u32 %rt3, %r_swus_st, %rt2; add.u64 %rdt2, %rd_gwus, %rdt1; @%p_tws cp.async.ca.shared.global [%rt3], [%rdt2], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 17. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_3s_ldm_qout_f32` (w2-r29 R29.2a)
/// Lean-verified (`Wave2BlackwellR29.lean`): `56,320 B` dynamic SMEM (`s_x..s_wus` `[0..55296)`,
/// `s_m` `[55296..55808)`, `s_orow` `[55808..56320)`), 3-stage `cp.async.wait_group 1` +
/// hardware `ldmatrix.sync.aligned.m8n8.{x4,x2}` + fused `NVFP4-g16` `qout`. Strict `0-ULP`!
fn emit_w2_moe_mxf4_gu_bm128_bn64_k128_3s_ldm_qout(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 17. sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_3s_ldm_qout_f32 (w2-r29 R29.2a)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_gu_bm128_bn64_k128_3s_ldm_qout_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_out_xq,\n\
             .param .u64 p_out_xs,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost,\n\
             .param .f32 p_boost_out\n\
         )\n\
         {\n\
             .reg .pred %p<14>, %p_t0, %p_tws, %p_txs, %p_bm<8>, %p_qout, %p_r30, %p_r3eq0, %p_nz, %pq, %p_tch_ok;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %hf0, %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<44>, %rt<4>, %r_szx0, %r_szx1, %r_szw, %r_szxs, %r_szws, %r_sc, %r_sn, %r_kb;\n\
             .reg .u32  %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_lwg0, %r_lwg1, %r_lwu0, %r_lwu1, %r_lx0, %r_lx1;\n\
             .reg .u32  %r_sxs_rd, %r_swgs_rd, %r_swus_rd, %r_a0, %r_a1, %r_b0, %r_cur_xs, %r_cur_wgs, %r_cur_wus;\n\
             .reg .u32  %r_sm_base, %r_orow_base, %r_ntok, %r_tch, %r_n0, %r_n1, %r_row, %qn0, %qn1, %qnt, %rsb;\n\
             .reg .u64  %rd<20>, %rd_gx0, %rd_gx1, %rd_gwg, %rd_gwu, %rd_gxs, %rd_gwgs, %rd_gwus, %rd_oxq, %rd_oxs, %rdt<4>;\n\
             .reg .f32  %cg<32>, %cu<32>, %fs2g, %fs2u, %finvb, %fboost, %ft;\n\
             .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2GU128L_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 7;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2GU128L_EXIT;\n\
             sub.u32 %r_ntok, %r5, %r4; min.u32 %r_ntok, %r_ntok, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r25, s_dyn;\n\
             add.u32 %r_sm_base,   %r25, 55296;\n\
             add.u32 %r_orow_base, %r25, 55808;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r_ntok; @!%p0 bra L_W2GU128L_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r8, [%rdt0];\n\
             shr.u32 %r9, %r8, 3;\n\
             shl.b32 %rt0, %r0, 2;\n\
             add.u32 %rt1, %r_sm_base,   %rt0; st.shared.u32 [%rt1], %r9;\n\
             add.u32 %rt1, %r_orow_base, %rt0; st.shared.u32 [%rt1], %r8;\n\
         L_W2GU128L_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2GU128L_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2GU128L_BOK;\n\
         L_W2GU128L_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
             setp.eq.u64 %p0, %rd2, 0; @%p0 bra L_W2GU128L_EXIT;\n\
         L_W2GU128L_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rdt0 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             sub.u32 %r22, %r11, 1;\n\
             setp.lt.u32 %p_tws, %r0, 64; setp.lt.u32 %p_txs, %r0, 128;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3; shl.b32 %r19, %r18, 4;\n\
             cvt.u64.u32 %rdt3, %r19;\n\
             ld.param.u64 %rd5, [p_xb];\n\
             setp.lt.u32 %p1, %r17, %r_ntok; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %r17, 2; add.u32 %rt0, %r_sm_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gx0, %rd5, %rdt0;\n\
             add.u32 %rt1, %r17, 64; setp.lt.u32 %p1, %rt1, %r_ntok; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %rt1, 2; add.u32 %rt0, %r_sm_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gx1, %rd5, %rdt0;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; add.u64 %rdt0, %rdt0, %rdt3;\n\
             ld.param.u32 %rt0, [p_off_gw]; cvt.u64.u32 %rd_gwg, %rt0; add.u64 %rd_gwg, %rd2, %rd_gwg; add.u64 %rd_gwg, %rd_gwg, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_uw]; cvt.u64.u32 %rd_gwu, %rt0; add.u64 %rd_gwu, %rd2, %rd_gwu; add.u64 %rd_gwu, %rd_gwu, %rdt0;\n\
             setp.lt.u32 %p1, %r0, %r_ntok; and.pred %p1, %p1, %p_txs; selp.u32 %r_szxs, 8, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %r0, 2; add.u32 %rt0, %r_sm_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             ld.param.u64 %rd_gxs, [p_xs]; mul.wide.u32 %rdt0, %r20, %r14; add.u64 %rd_gxs, %rd_gxs, %rdt0;\n\
             add.u32 %r21, %r16, %r0; setp.lt.u32 %p2, %r21, %r11; and.pred %p2, %p2, %p_tws; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r14;\n\
             ld.param.u32 %rt0, [p_off_gs]; cvt.u64.u32 %rd_gwgs, %rt0; add.u64 %rd_gwgs, %rd2, %rd_gwgs; add.u64 %rd_gwgs, %rd_gwgs, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_us]; cvt.u64.u32 %rd_gwus, %rt0; add.u64 %rd_gwus, %rd2, %rd_gwus; add.u64 %rd_gwus, %rd_gwus, %rdt0;\n\
             shr.u32 %rt0, %r17, 1; and.b32 %rt0, %rt0, 3; xor.b32 %rt0, %r18, %rt0;\n\
             shl.b32 %r20, %r17, 6; shl.b32 %rt0, %rt0, 4; add.u32 %r20, %r20, %rt0;\n\
             add.u32 %r_sx_st,   %r25, %r20;\n\
             add.u32 %r23, %r25, 24576; add.u32 %r_swg_st, %r23, %r20;\n\
             add.u32 %r24, %r25, 36864; add.u32 %r_swu_st, %r24, %r20;\n\
             shl.b32 %r26, %r0, 3;\n\
             add.u32 %r27, %r25, 49152; add.u32 %r_sxs_st,  %r27, %r26;\n\
             add.u32 %r28, %r25, 52224; add.u32 %r_swgs_st, %r28, %r26;\n\
             add.u32 %r29, %r25, 53760; add.u32 %r_swus_st, %r29, %r26;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             setp.gt.u32 %p_bm0, %r_ntok, %r8;\n\
             add.u32 %rt0, %r8,  8; setp.gt.u32 %p_bm1, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 16; setp.gt.u32 %p_bm2, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 24; setp.gt.u32 %p_bm3, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 32; setp.gt.u32 %p_bm4, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 40; setp.gt.u32 %p_bm5, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 48; setp.gt.u32 %p_bm6, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 56; setp.gt.u32 %p_bm7, %r_ntok, %rt0;\n\
             shr.u32 %r30, %r2, 3; and.b32 %r34, %r2, 7;\n\
             and.b32 %r35, %r30, 1; shl.b32 %r35, %r35, 3; or.b32 %r35, %r35, %r34;\n\
             add.u32 %r35, %r7, %r35;\n\
             shr.u32 %r36, %r35, 1; and.b32 %r36, %r36, 3;\n\
             shr.u32 %r37, %r30, 1; xor.b32 %r36, %r37, %r36;\n\
             shl.b32 %r35, %r35, 6; shl.b32 %r36, %r36, 4; add.u32 %r35, %r35, %r36;\n\
             xor.b32 %r36, %r35, 32;\n\
             add.u32 %r_lwg0, %r23, %r35; add.u32 %r_lwg1, %r23, %r36;\n\
             add.u32 %r_lwu0, %r24, %r35; add.u32 %r_lwu1, %r24, %r36;\n\
             and.b32 %r37, %r30, 1; add.u32 %r35, %r8, %r34;\n\
             shr.u32 %r36, %r35, 1; and.b32 %r36, %r36, 3; xor.b32 %r36, %r37, %r36;\n\
             shl.b32 %r35, %r35, 6; shl.b32 %r36, %r36, 4; add.u32 %r35, %r35, %r36;\n\
             xor.b32 %r36, %r35, 32;\n\
             add.u32 %r_lx0, %r25, %r35; add.u32 %r_lx1, %r25, %r36;\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r34, %r30, 3; add.u32 %r_sxs_rd, %r27, %r34;\n\
             add.u32 %r30, %r7, %r3; add.u32 %r34, %r30, 8; selp.u32 %r35, %r30, %r34, %p_t0; shl.b32 %r35, %r35, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r35; add.u32 %r_swus_rd, %r29, %r35;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2GU128L_EPI;\n\
         \x20   mov.u32 %r_kb, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_moe_gu128_3s_cp_async(out, "%r_kb", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2GU128L_INIT;\n\
         \x20   mov.u32 %r38, 1; mov.u32 %r39, 1;\n",
    );
    emit_w2_moe_gu128_3s_cp_async(out, "%r38", "%r39");
    out.push_str(
        "L_W2GU128L_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2GU128L_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r_kb, %r15; @%p0 bra L_W2GU128L_EPI;\n\
         \x20   add.u32 %r38, %r_kb, 1; setp.lt.u32 %p0, %r38, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r38, %r_kb, 2; setp.ge.u32 %p0, %r38, %r15; @%p0 bra L_W2GU128L_COMP;\n",
    );
    emit_w2_moe_gu128_3s_cp_async(out, "%r38", "%r_sn");
    out.push_str(
        "L_W2GU128L_COMP:\n\
         \x20   @!%p_bm0 bra L_W2GU128L_NEXT;\n\
         \x20   shl.b32 %r40, %r_sc, 12;\n\
         \x20   shl.b32 %r41, %r_sc, 13;\n\
         \x20   shl.b32 %rt0, %r_sc, 10; add.u32 %r_cur_xs, %r_sxs_rd, %rt0;\n\
         \x20   shl.b32 %rt0, %r_sc,  9; add.u32 %r_cur_wgs, %r_swgs_rd, %rt0; add.u32 %r_cur_wus, %r_swus_rd, %rt0;\n",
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
            "    add.u32 %r_a0, {lwg}, %r40; add.u32 %r_a1, {lwu}, %r40; add.u32 %r_b0, {lx}, %r41;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a1];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2GU128L_D_{ksub};");
            }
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
        let _ = writeln!(out, "L_W2GU128L_D_{ksub}:");
    }
    out.push_str("L_W2GU128L_NEXT:\n");
    emit_w2_moe_inc_mod3(out, "%r_sc", "%r42", "%p0");
    emit_w2_moe_inc_mod3(out, "%r_sn", "%r42", "%p0");
    out.push_str(
        "    add.u32 %r_kb, %r_kb, 1; bra L_W2GU128L_LOOP;\n\
         L_W2GU128L_EPI:\n\
         \x20   @!%p_bm0 bra L_W2GU128L_EXIT;\n\
         \x20   ld.param.u64 %rd_oxq, [p_out_xq];\n\
         \x20   ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.f32 %fboost, [p_boost_out];\n\
         \x20   setp.ne.u64 %p_qout, %rd_oxs, 0;\n\
         \x20   add.u32 %r_tch, %r16, %r7;\n\
         \x20   setp.lt.u32 %p_tch_ok, %r_tch, %r11;\n\
         \x20   setp.eq.u32 %p_r3eq0, %r3, 0;\n\
         \x20   and.pred %p_r3eq0, %p_r3eq0, %p_tch_ok;\n\
         \x20   add.u32 %r_n0, %r_tch, %r3;\n\
         \x20   add.u32 %r_n1, %r_n0, 8;\n\
         \x20   setp.lt.u32 %p4, %r_n0, %r11;\n\
         \x20   setp.lt.u32 %p5, %r_n1, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        if bm > 0 {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2GU128L_EXIT;");
        }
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
            "    shl.b32 %r_row, %r4, 1; add.u32 %r_row, %r_row, %r8; add.u32 %r_row, %r_row, {m_off};\n\
             \x20   @%p_qout bra L_W2GU128L_Q{bm};\n\
             \x20   setp.lt.u32 %p6, %r_row, %r_ntok; @!%p6 bra L_W2GU128L_E{bm}_R1;\n\
             \x20   shl.b32 %rt1, %r_row, 2; add.u32 %rt1, %r_orow_base, %rt1; ld.shared.u32 %rt0, [%rt1];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r_n0; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_oxq, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c2};\n\
             L_W2GU128L_E{bm}_R1:\n\
             \x20   add.u32 %r_row, %r_row, 1;\n\
             \x20   setp.lt.u32 %p7, %r_row, %r_ntok; @!%p7 bra L_W2GU128L_E{bm}_DN;\n\
             \x20   shl.b32 %rt1, %r_row, 2; add.u32 %rt1, %r_orow_base, %rt1; ld.shared.u32 %rt0, [%rt1];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r_n0; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_oxq, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c3};\n\
             \x20   bra L_W2GU128L_E{bm}_DN;\n\
             L_W2GU128L_Q{bm}:\n\
             \x20   setp.lt.u32 %p6, %r_row, %r_ntok;\n\
             \x20   mov.u32 %rt0, 0; shl.b32 %rt1, %r_row, 2; add.u32 %rt1, %r_orow_base, %rt1; @%p6 ld.shared.u32 %rt0, [%rt1];\n\
             \x20   and.pred %p_r30, %p_r3eq0, %p6;",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
        emit_swiglu_row_quant_g16_moe(out, &format!("%cg{}", c), &format!("%cg{}", c + 2), "%rt0", "%r_tch");
        let _ = writeln!(
            out,
            "    add.u32 %r_row, %r_row, 1;\n\
             \x20   setp.lt.u32 %p7, %r_row, %r_ntok;\n\
             \x20   mov.u32 %rt0, 0; shl.b32 %rt1, %r_row, 2; add.u32 %rt1, %r_orow_base, %rt1; @%p7 ld.shared.u32 %rt0, [%rt1];\n\
             \x20   and.pred %p_r30, %p_r3eq0, %p7;"
        );
        emit_swiglu_row_quant_g16_moe(out, &format!("%cg{}", c + 1), &format!("%cg{}", c + 3), "%rt0", "%r_tch");
        let _ = writeln!(out, "L_W2GU128L_E{bm}_DN:");
    }
    out.push_str("L_W2GU128L_EXIT:\n    ret;\n}\n");
}

fn emit_w2_moe_dn128_3s_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13;\n\
         \x20   add.u32 %rt3, %r_sw_st, %rt2;\n\
         \x20   add.u64 %rdt2, %rd_gw0, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 +    0], [%rdt2], 16, %r_szw0;\n\
         \x20   add.u64 %rdt2, %rd_gw1, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 + 4096], [%rdt2], 16, %r_szw1;\n\
         \x20   add.u32 %rt3, %r_sx_st, %rt2;\n\
         \x20   add.u64 %rdt2, %rd_gx0, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 +    0], [%rdt2], 16, %r_szx0;\n\
         \x20   add.u64 %rdt2, %rd_gx1, %rdt0; cp.async.cg.shared.global.L2::256B [%rt3 + 4096], [%rdt2], 16, %r_szx1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10;\n\
         \x20   add.u32 %rt3, %r_sws_st, %rt2; add.u64 %rdt2, %rd_gws, %rdt1; @%p_tws cp.async.ca.shared.global [%rt3], [%rdt2], 8, %r_szws;\n\
         \x20   add.u32 %rt3, %r_sxs_st, %rt2; add.u64 %rdt2, %rd_gxs, %rdt1; @%p_tws cp.async.ca.shared.global [%rt3], [%rdt2], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// 18. `sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn128_k128_3s_ldm_f32` (w2-r29 R29.2b)
/// Lean-verified (`Wave2BlackwellR29.lean`): `56,320 B` dynamic SMEM, `BN=128 x BM=128 x BK=128`,
/// 3-stage `cp.async.wait_group 1` + `ldmatrix.m8n8.{x4,x2}` + 2-half `64x132` (`33,792 B < 55,296 B`)
/// coalesced SMEM epilogue emitting 100% coalesced `st.global.v4.f32` (`512 B`/warp). Strict `0-ULP`!
fn emit_w2_moe_mxf4_down_bm128_bn128_k128_3s_ldm(out: &mut String) {
    out.push_str(
        "\n// ============================================================================\n\
         // 18. sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn128_k128_3s_ldm_f32 (w2-r29 R29.2b)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_nvfp4_moe_ptrtbl_mxf4_down_bm128_bn128_k128_3s_ldm_f32(\n\
             .param .u64 p_ab,\n\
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
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost,\n\
             .param .u32 p_out_bf16\n\
         )\n\
         {\n\
             .reg .pred %p<12>, %p_t0, %p_tws, %p_bm<8>, %p_bf16, %p_h0w, %p_h1w, %p_v4;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hbp0, %hbp1;\n\
             .reg .u32  %r<44>, %rt<4>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_sc, %r_sn, %r_kb;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_lw0, %r_lw1, %r_lx0, %r_lx1;\n\
             .reg .u32  %r_sws_rd, %r_sxs_rd, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u32  %r_orow_base, %r_wt_base, %r_ntok, %r_epi_w, %r_epi_r, %r_nc, %r_it, %r_rm;\n\
             .reg .u64  %rd<12>, %rd_gw0, %rd_gw1, %rd_gx0, %rd_gx1, %rd_gws, %rd_gxs, %rdt<4>;\n\
             .reg .f32  %c<64>, %fv<4>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r1, %ctaid.y;\n\
             ld.global.nc.u32 %r2, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_W2DN128L_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 7;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_W2DN128L_EXIT;\n\
             sub.u32 %r_ntok, %r5, %r4; min.u32 %r_ntok, %r_ntok, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r23, s_dyn;\n\
             add.u32 %r_orow_base, %r23, 55296;\n\
             add.u32 %r_wt_base,   %r23, 55808;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd6, [p_wts];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd6, %rd6, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r_ntok; @!%p0 bra L_W2DN128L_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r8, [%rdt1];\n\
             add.u64 %rdt1, %rd6, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             shl.b32 %rt0, %r0, 2;\n\
             add.u32 %rt1, %r_orow_base, %rt0; st.shared.u32 [%rt1], %r8;\n\
             add.u32 %rt1, %r_wt_base,   %rt0; st.shared.f32 [%rt1], %fwt;\n\
         L_W2DN128L_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_W2DN128L_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_W2DN128L_BOK;\n\
         L_W2DN128L_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
             setp.eq.u64 %p0, %rd2, 0; @%p0 bra L_W2DN128L_EXIT;\n\
         L_W2DN128L_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 7;\n\
             sub.u32 %r22, %r11, 1;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3; shl.b32 %r19, %r18, 4;\n\
             cvt.u64.u32 %rdt3, %r19;\n\
             ld.param.u32 %rt0, [p_off_dw]; cvt.u64.u32 %rd7, %rt0; add.u64 %rd7, %rd2, %rd7;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw0, 16, 0, %p1;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gw0, %rd7, %rdt0;\n\
             add.u32 %r21, %r16, %r17; add.u32 %r21, %r21, 64; setp.lt.u32 %p1, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p1;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gw1, %rd7, %rdt0;\n\
             ld.param.u64 %rd5, [p_ab];\n\
             setp.lt.u32 %p1, %r17, %r_ntok; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %r17, 2; add.u32 %rt0, %r_orow_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gx0, %rd5, %rdt0;\n\
             add.u32 %rt1, %r17, 64; setp.lt.u32 %p1, %rt1, %r_ntok; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %rt1, 2; add.u32 %rt0, %r_orow_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             mul.wide.u32 %rdt0, %r20, %r13; add.u64 %rdt0, %rdt0, %rdt3; add.u64 %rd_gx1, %rd5, %rdt0;\n\
             add.u32 %r21, %r16, %r0; setp.lt.u32 %p2, %r21, %r11; and.pred %p2, %p2, %p_tws; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r14;\n\
             ld.param.u32 %rt0, [p_off_ds]; cvt.u64.u32 %rd_gws, %rt0; add.u64 %rd_gws, %rd2, %rd_gws; add.u64 %rd_gws, %rd_gws, %rdt0;\n\
             setp.lt.u32 %p1, %r0, %r_ntok; and.pred %p1, %p1, %p_tws; selp.u32 %r_szxs, 8, 0, %p1;\n\
             mov.u32 %r20, 0; shl.b32 %rt0, %r0, 2; add.u32 %rt0, %r_orow_base, %rt0; @%p1 ld.shared.u32 %r20, [%rt0];\n\
             ld.param.u64 %rd_gxs, [p_as]; mul.wide.u32 %rdt0, %r20, %r14; add.u64 %rd_gxs, %rd_gxs, %rdt0;\n\
             shr.u32 %rt0, %r17, 1; and.b32 %rt0, %rt0, 3; xor.b32 %rt0, %r18, %rt0;\n\
             shl.b32 %r20, %r17, 6; shl.b32 %rt0, %rt0, 4; add.u32 %r20, %r20, %rt0;\n\
             add.u32 %r_sw_st, %r23, %r20;\n\
             add.u32 %r24, %r23, 24576; add.u32 %r_sx_st, %r24, %r20;\n\
             shl.b32 %r25, %r0, 3;\n\
             add.u32 %r26, %r23, 49152; add.u32 %r_sws_st, %r26, %r25;\n\
             add.u32 %r27, %r23, 52224; add.u32 %r_sxs_st, %r27, %r25;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             setp.eq.u32 %p_h0w, %r8, 0;\n\
             setp.ne.u32 %p_h1w, %r8, 0;\n\
             setp.gt.u32 %p_bm0, %r_ntok, %r8;\n\
             add.u32 %rt0, %r8,  8; setp.gt.u32 %p_bm1, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 16; setp.gt.u32 %p_bm2, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 24; setp.gt.u32 %p_bm3, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 32; setp.gt.u32 %p_bm4, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 40; setp.gt.u32 %p_bm5, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 48; setp.gt.u32 %p_bm6, %r_ntok, %rt0;\n\
             add.u32 %rt0, %r8, 56; setp.gt.u32 %p_bm7, %r_ntok, %rt0;\n\
             shr.u32 %r28, %r2, 3; and.b32 %r29, %r2, 7;\n\
             and.b32 %r30, %r28, 1; shl.b32 %r30, %r30, 3; or.b32 %r30, %r30, %r29;\n\
             add.u32 %r30, %r7, %r30;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3;\n\
             shr.u32 %r33, %r28, 1; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lw0, %r23, %r30; add.u32 %r_lw1, %r23, %r31;\n\
             and.b32 %r33, %r28, 1; add.u32 %r30, %r8, %r29;\n\
             shr.u32 %r31, %r30, 1; and.b32 %r31, %r31, 3; xor.b32 %r31, %r33, %r31;\n\
             shl.b32 %r30, %r30, 6; shl.b32 %r31, %r31, 4; add.u32 %r30, %r30, %r31;\n\
             xor.b32 %r31, %r30, 32;\n\
             add.u32 %r_lx0, %r24, %r30; add.u32 %r_lx1, %r24, %r31;\n\
             add.u32 %r28, %r8, %r3; shl.b32 %r29, %r28, 3; add.u32 %r_sxs_rd, %r27, %r29;\n\
             add.u32 %r28, %r7, %r3; add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_sws_rd, %r26, %r31;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2DN128L_EPI;\n\
         \x20   mov.u32 %r_kb, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_moe_dn128_3s_cp_async(out, "%r_kb", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2DN128L_INIT;\n\
         \x20   mov.u32 %r38, 1; mov.u32 %r39, 1;\n",
    );
    emit_w2_moe_dn128_3s_cp_async(out, "%r38", "%r39");
    out.push_str(
        "L_W2DN128L_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2DN128L_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r_kb, %r15; @%p0 bra L_W2DN128L_EPI;\n\
         \x20   add.u32 %r38, %r_kb, 1; setp.lt.u32 %p0, %r38, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r38, %r_kb, 2; setp.ge.u32 %p0, %r38, %r15; @%p0 bra L_W2DN128L_COMP;\n",
    );
    emit_w2_moe_dn128_3s_cp_async(out, "%r38", "%r_sn");
    out.push_str(
        "L_W2DN128L_COMP:\n\
         \x20   @!%p_bm0 bra L_W2DN128L_NEXT;\n\
         \x20   shl.b32 %r40, %r_sc, 13;\n\
         \x20   shl.b32 %rt0, %r_sc, 10; add.u32 %r_sws_cur, %r_sws_rd, %rt0; add.u32 %r_sxs_cur, %r_sxs_rd, %rt0;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 { ("%r_lw0", "%r_lx0") } else { ("%r_lw1", "%r_lx1") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r40; add.u32 %r_b0, {lx}, %r40;\n\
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
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_W2DN128L_D_{ksub};");
            }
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
        let _ = writeln!(out, "L_W2DN128L_D_{ksub}:");
    }
    out.push_str("L_W2DN128L_NEXT:\n");
    emit_w2_moe_inc_mod3(out, "%r_sc", "%r42", "%p0");
    emit_w2_moe_inc_mod3(out, "%r_sn", "%r42", "%p0");
    out.push_str(
        "    add.u32 %r_kb, %r_kb, 1; bra L_W2DN128L_LOOP;\n\
         L_W2DN128L_EPI:\n\
         \x20   ld.param.u64 %rd5, [p_tmp];\n\
         \x20   ld.param.u32 %rt0, [p_out_bf16]; setp.ne.u32 %p_bf16, %rt0, 0;\n\
         \x20   mul.lo.u32 %rt0, %r4, 1056; add.u32 %rt1, %r7, %r3; shl.b32 %rt1, %rt1, 2;\n\
         \x20   add.u32 %r_epi_w, %r23, %rt0; add.u32 %r_epi_w, %r_epi_w, %rt1;\n\
         \x20   shl.b32 %rt0, %r2, 2; add.u32 %r_nc, %r16, %rt0;\n\
         \x20   add.u32 %rt1, %r_nc, 4; setp.le.u32 %p_v4, %rt1, %r11;\n\
         \x20   mul.lo.u32 %rt0, %r1, 528; shl.b32 %rt1, %r2, 4; add.u32 %r_epi_r, %r23, %rt0; add.u32 %r_epi_r, %r_epi_r, %rt1;\n",
    );
    for half in 0..2usize {
        let p_hw = if half == 0 { "%p_h0w" } else { "%p_h1w" };
        let half_base = half * 64;
        if half == 1 {
            out.push_str("    setp.le.u32 %p0, %r_ntok, 64; @%p0 bra L_W2DN128L_EXIT;\n");
        }
        let _ = writeln!(
            out,
            "    bar.sync 0;\n\
             \x20   @!{p_hw} bra L_W2DN128L_H{half}_ST;"
        );
        for an in 0..2usize {
            let n_off_b = an * 64;
            for bm in 0..8usize {
                let c = (an * 8 + bm) * 4;
                let off0 = bm * 4224 + n_off_b;
                let off1 = off0 + 528;
                let _ = writeln!(
                    out,
                    "    st.shared.f32 [%r_epi_w + {}], %c{c0}; st.shared.f32 [%r_epi_w + {}], %c{c2};\n\
                     \x20   st.shared.f32 [%r_epi_w + {}], %c{c1}; st.shared.f32 [%r_epi_w + {}], %c{c3};",
                    off0, off0 + 32, off1, off1 + 32,
                    c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
                );
            }
        }
        let _ = writeln!(
            out,
            "L_W2DN128L_H{half}_ST:\n\
             \x20   bar.sync 0;\n\
             \x20   @!%p_v4 bra L_W2DN128L_H{half}_DN;\n\
             \x20   mov.u32 %r_it, 0;\n\
             L_W2DN128L_H{half}_LP:\n\
             \x20   setp.ge.u32 %p0, %r_it, 8; @%p0 bra L_W2DN128L_H{half}_DN;\n\
             \x20   shl.b32 %r_rm, %r_it, 3; add.u32 %r_rm, %r_rm, %r1;\n\
             \x20   add.u32 %rt0, %r_rm, {half_base};\n\
             \x20   setp.lt.u32 %p1, %rt0, %r_ntok; @!%p1 bra L_W2DN128L_H{half}_DN;\n\
             \x20   shl.b32 %rt1, %rt0, 2;\n\
             \x20   add.u32 %rt2, %r_orow_base, %rt1; ld.shared.u32 %rt3, [%rt2];\n\
             \x20   add.u32 %rt2, %r_wt_base,   %rt1; ld.shared.f32 %fwt, [%rt2];\n\
             \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
             \x20   mul.lo.u32 %rt2, %r_it, 4224; add.u32 %rt2, %r_epi_r, %rt2;\n\
             \x20   ld.shared.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rt2];\n\
             \x20   mul.rn.f32 %fv0, %fv0, %fwt; mul.rn.f32 %fv1, %fv1, %fwt;\n\
             \x20   mul.rn.f32 %fv2, %fv2, %fwt; mul.rn.f32 %fv3, %fv3, %fwt;\n\
             \x20   mul.wide.u32 %rdt0, %rt3, %r11; cvt.u64.u32 %rdt1, %r_nc; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   @%p_bf16 bra L_W2DN128L_H{half}_B16;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   st.global.v4.f32 [%rdt0], {{%fv0, %fv1, %fv2, %fv3}};\n\
             \x20   bra L_W2DN128L_H{half}_NX;\n\
             L_W2DN128L_H{half}_B16:\n\
             \x20   shl.b64 %rdt0, %rdt0, 1; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   cvt.rn.bf16x2.f32 %hbp0, %fv1, %fv0; cvt.rn.bf16x2.f32 %hbp1, %fv3, %fv2;\n\
             \x20   st.global.v2.b32 [%rdt0], {{%hbp0, %hbp1}};\n\
             L_W2DN128L_H{half}_NX:\n\
             \x20   add.u32 %r_it, %r_it, 1; bra L_W2DN128L_H{half}_LP;\n\
             L_W2DN128L_H{half}_DN:"
        );
    }
    out.push_str("L_W2DN128L_EXIT:\n    ret;\n}\n");
}

/// Build Blackwell-only (`sm_120a` / `sm_121a`) Wave 2 MoE PTX with native `e2m1x2` & `e4m3x2`.
pub fn build_sm120_w2_moe_ptx(target_arch: &str) -> String {
    let raw = build_raw_body();
    let mut pre = String::with_capacity(raw.len() + 16_384);
    let _ = writeln!(pre, ".version 8.7\n.target {target_arch}\n.address_size 64\n\n.extern .shared .align 64 .b8 s_dyn[];\n");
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
