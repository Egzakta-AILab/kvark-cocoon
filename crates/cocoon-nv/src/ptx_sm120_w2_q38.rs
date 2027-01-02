//! Wave 2 (`w2-r3`): Blackwell-only (`sm_120a` / `sm_121a`) `0-ULP` software-pipelined
//! MXF4 decode kernels + V32 high-occupancy WY-GDN prefill scan (`ptx_sm120_w2_q38.rs`).
//!
//! Loaded ONLY when `cc_major >= 12` (never on Ampere `sm_86`, Ada `sm_89`, or Hopper `sm_90`).
//!
//! 1. `sm120_w2_mxf4_sk8_dec_pipe2_bm{8,16}_bn16_f32`:
//!    256-thread (`SK=8`) zero-spill 2-stage K-pipelined `W` + single-stream `X` MXF4 decode.
//!    Replaces spilling 512-thread `sk16_dec_pipe2`; `0-ULP` == `fast22 sk8_dec` and `0-ULP`
//!    batch-invariant across `M=1..64` with `bm32_bn32`.
//! 2. `sm120_w2_mxf4_sk8_dec_pipe2_bm32_bn32_f32`:
//!    256-thread (`SK=8`) `BN=32, BM=32` MXF4 decode (2 N-tiles sharing `X`, `16 KiB` `s_red`).
//!    `0-ULP` == `fast22 sk8_dec_bm32_bn16`.
//! 3. `sm120_w2_mxf4_sk8_swiglu_pipe2_bm{8,16,32}_bn16_f32`:
//!    Ping-pong Gate/Up `W` prefetch + single-stream `X` for `BM=16,32` (eliminates register spills
//!    while keeping winning `BM=8` 1,506 GB/s path) + optional fused `NVFP4-g16` epilogue.
//!    `0-ULP` == `fast22 sk8_swiglu`.
//! 4. `sm120_w2_mxf4_sk8_multi3_pipe2_bm{8,16}_bn16_f32` & `bm32_bn32_f32`:
//!    2-stage K-pipelined `W` + single-stream `X` (`BM=8,16`) and `BN=32` (`BM=32`), zero spills.
//!    `0-ULP` == `fast22 sk8_multi3`.
//! 5. `sm120_w2_gdn_chunk64_wy_scan_v32_f32`:
//!    32 V-cols/CTA (`Grid=(nv, 4, 1)`, `256` threads, `30.0 KiB` SMEM, `%fs<16>`, `%fa<8>`)
//!    register-resident WY-GDN scan doubling CTA wave fill (128 CTAs Qwen4 / 192 CTAs Qwen3.8)
//!    and halving per-chunk sequential MMAs vs `wy_scan_v64`. `0-ULP` == `wy_scan_v64`/`wy_scan_gen`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_w2_q38.rs")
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

fn emit_sk4_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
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

fn emit_sk8_tree_reduce(out: &mut String, ptr: &str, d0: &str, d1: &str, d2: &str, d3: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [{ptr} +    0];\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} +  512];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 1024];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 1536];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 2048];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 2560];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [{ptr} + 3072];\n\
         \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [{ptr} + 3584];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1; add.rn.f32 {d2}, {d2}, %fx2; add.rn.f32 {d3}, {d3}, %fx3;"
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

fn emit_swiglu_row_quant_g16(out: &mut String, val_lo: &str, val_hi: &str, row_reg: &str) {
    let _ = writeln!(
        out,
        "    mul.rn.f32 {val_lo}, {val_lo}, 4.0; mul.rn.f32 {val_hi}, {val_hi}, 4.0;\n\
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
         \x20   shr.u32 %r32, %r5, 1; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxq, %rd19;\n\
         \x20   @%p_r30 st.global.v2.u32 [%rd19], {{%qn0, %qn1}};\n\
         \x20   shr.u32 %r31, %r11, 4; mul.wide.u32 %rd19, {row_reg}, %r31;\n\
         \x20   shr.u32 %r32, %r5, 4; cvt.u64.u32 %rd18, %r32; add.u64 %rd19, %rd19, %rd18; add.u64 %rd19, %rd_oxs, %rd19;\n\
         \x20   cvt.u32.u16 %r33, %he0;\n\
         \x20   @%p_r30 st.global.u8 [%rd19], %r33;"
    );
}

/// 1 & 4. Zero-spill 256-thread (`SK=8`) 2-stage K-pipelined `W` + single-stream `X` MXF4 decode
/// (`BM in {8, 16}`, `BN=16`, `is_multi3 = false` or `true`).
/// Strict `0-ULP` bit-identity with `fast22 sk8_dec` and `fast22 sk8_multi3`.
fn emit_sk8_pipe2_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize, is_multi3: bool) {
    let tiles = bm / 8;
    let m_shift = if bm == 16 { 4 } else { 3 };
    let tile_red_bytes = 8 * 512; // 4096
    let s_red_bytes = tiles * tile_red_bytes;
    let acc_count = tiles * 4;

    let _ = writeln!(out, ".visible .entry {sym}(");
    if is_multi3 {
        out.push_str(
            "    .param .u64 p_xb,\n\
                 .param .u64 p_xs,\n\
                 .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
                 .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
                 .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
                 .param .u32 p_M,\n\
                 .param .u32 p_K\n",
        );
    } else {
        out.push_str(
            "    .param .u64 p_xb,\n\
                 .param .u64 p_xs,\n\
                 .param .u64 p_w,\n\
                 .param .u64 p_ws,\n\
                 .param .f32 p_scale2,\n\
                 .param .u64 p_out,\n\
                 .param .u64 p_accum_scale,\n\
                 .param .u32 p_M,\n\
                 .param .u32 p_N,\n\
                 .param .u32 p_K\n",
        );
    }
    let _ = writeln!(
        out,
        ")\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_nxt, %pn9, %pn10, %pn11, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa0, %sfa1, %csfa0, %csfa1, %sfb0, %sfb1, %csfb0, %csfb1;\n\
         \x20   .reg .b32  %w<4>, %v<4>, %xb<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r12, [p_K];"
    );
    if is_multi3 {
        let _ = writeln!(
            out,
            "    mov.u64 %rd20, 0;\n\
             \x20   ld.param.u32 %r30, [p_t0];\n\
             \x20   ld.param.u32 %r31, [p_t1];\n\
             \x20   mov.u32 %r32, %ctaid.x;\n\
             \x20   setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_{lbl}_SEL0;\n\
             \x20   sub.u32 %r32, %r32, %r30;\n\
             \x20   setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_{lbl}_SEL1;\n\
             \x20   sub.u32 %r32, %r32, %r31;\n\
             \x20   ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.f32 %fsc2, [p_sc2];\n\
             \x20   ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             \x20   bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL0:\n\
             \x20   ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.f32 %fsc2, [p_sc0];\n\
             \x20   ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             \x20   bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL1:\n\
             \x20   ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.f32 %fsc2, [p_sc1];\n\
             \x20   ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             L_{lbl}_SELD:\n\
             \x20   shl.b32 %r5, %r32, 4;"
        );
    } else {
        out.push_str(
            "    ld.param.u64 %rd2, [p_w];\n\
                 ld.param.u64 %rd3, [p_ws];\n\
                 ld.param.f32 %fsc2, [p_scale2];\n\
                 ld.param.u64 %rd4, [p_out];\n\
                 ld.param.u64 %rd20, [p_accum_scale];\n\
                 ld.param.u32 %r11, [p_N];\n\
                 mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n",
        );
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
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
    // Prologue: prefetch initial W_lo + W_hi + WS for k = %r1 upfront in parallel!
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {{%w0, %w1, %w2, %w3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         L_{lbl}_KB:\n\
         \x20   add.u64 %rd13, %rd7, %rd10;\n\
         \x20   add.u64 %rd15, %rd9, %rd11;\n\
         \x20   mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
         \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
         \x20   @%pr0  ld.global.nc.v4.u32 {{%xb0, %xb1, %xb2, %xb3}}, [%rd13];\n\
         \x20   @%psb0 ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
         \x20   add.u32 %r28, %r18, 8;\n\
         \x20   setp.lt.u32 %p_nxt, %r28, %r15;\n\
         \x20   and.pred %pn9,  %p_nxt, %p9;\n\
         \x20   and.pred %pn10, %p_nxt, %p10;\n\
         \x20   and.pred %pn11, %p_nxt, %p11;"
    );
    // Transpose cur W -> %a, IMMEDIATELY prefetch next W (k+8) -> (%w, %v, %sfa), then stream X tiles & MMA!
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %csfa0, %sfa0; mov.b32 %csfa1, %sfa1;\n\
             shl.b32 %r20, %r28, 6; cvt.u64.u32 %rd10, %r20;\n\
             shl.b32 %r21, %r28, 3; cvt.u64.u32 %rd11, %r21;\n\
             mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
             add.u64 %rd12, %rd5, %rd10;\n\
             @%pn9  ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%rd12];\n\
             add.u64 %rd12, %rd12, %rd16;\n\
             @%pn10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n\
             add.u64 %rd14, %rd6, %rd11;\n\
             @%pn11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n",
    );
    for t in 0..tiles {
        let b = t * 4;
        emit_quad_transpose_4x4(out, "%xb0", "%xb1", "%xb2", "%xb3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        if t + 1 < tiles {
            let nt = t + 1;
            let _ = writeln!(
                out,
                "    mov.b32 %csfb0, %sfb0; mov.b32 %csfb1, %sfb1;\n\
                 \x20   add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                 \x20   mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
                 \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
                 \x20   @%pr{nt}  ld.global.nc.v4.u32 {{%xb0, %xb1, %xb2, %xb3}}, [%rd13];\n\
                 \x20   @%psb{nt} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %csfa0, {{0, 0}}, %csfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %csfa1, {{0, 0}}, %csfb1, {{0, 0}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        } else {
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %csfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %csfa1, {{0, 0}}, %sfb1, {{0, 0}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r28;\n\
         \x20   @%p_nxt bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off = t * tile_red_bytes;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd18 + {off}], {{%c{}, %c{}, %c{}, %c{}}};",
            b, b + 1, b + 2, b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, 12; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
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
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c0, %c0, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c2, %c2, %fx0, %fx2;\n\
         L_{lbl}_S0:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @!%p12 bra L_{lbl}_S1;\n\
         \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd19 +  0]; @%p9  fma.rn.f32 %c1, %c1, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd19 + 32]; @%p10 fma.rn.f32 %c3, %c3, %fx0, %fx2;\n\
         L_{lbl}_S1:\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// 2. 256-thread (`SK=8`) `BN=32, BM=32` MXF4 decode (`dec` or `multi3`):
/// 2 N-tiles sharing single-stream `X` in registers -> 2x fewer `X` loads & transposes, `16 KiB` `s_red`.
/// Strict `0-ULP` bit-identity with `fast22 sk8_dec_bm32_bn16` / `fast22 sk8_multi3_bm32_bn16`!
fn emit_sk8_bm32_bn32_dec_or_multi3(out: &mut String, sym: &str, lbl: &str, is_multi3: bool) {
    let s_red_bytes = 16384usize;
    let _ = writeln!(out, ".visible .entry {sym}(");
    if is_multi3 {
        out.push_str(
            "    .param .u64 p_xb,\n\
                 .param .u64 p_xs,\n\
                 .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
                 .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
                 .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
                 .param .u32 p_M,\n\
                 .param .u32 p_K\n",
        );
    } else {
        out.push_str(
            "    .param .u64 p_xb,\n\
                 .param .u64 p_xs,\n\
                 .param .u64 p_w,\n\
                 .param .u64 p_ws,\n\
                 .param .f32 p_scale2,\n\
                 .param .u64 p_out,\n\
                 .param .u64 p_accum_scale,\n\
                 .param .u32 p_M,\n\
                 .param .u32 p_N,\n\
                 .param .u32 p_K\n",
        );
    }
    let _ = writeln!(
        out,
        ")\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<4>, %psb<4>, %pq9, %pq10, %pq11;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %d0_0, %d1_0, %d2_0, %d3_0, %d0_1, %d1_1, %d2_1, %d3_1, %sfd0, %sfd1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfb0, %sfb1;\n\
         \x20   .reg .b32  %w<4>, %v<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<40>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_w16, %rd_s16;\n\
         \x20   .reg .f32  %c<16>, %e<16>, %fx<8>, %fa<4>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r12, [p_K];"
    );
    if is_multi3 {
        let _ = writeln!(
            out,
            "    mov.u64 %rd20, 0;\n\
             \x20   ld.param.u32 %r30, [p_t0];\n\
             \x20   ld.param.u32 %r31, [p_t1];\n\
             \x20   mov.u32 %r32, %ctaid.x;\n\
             \x20   setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_{lbl}_SEL0;\n\
             \x20   sub.u32 %r32, %r32, %r30;\n\
             \x20   setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_{lbl}_SEL1;\n\
             \x20   sub.u32 %r32, %r32, %r31;\n\
             \x20   ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.f32 %fsc2, [p_sc2];\n\
             \x20   ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             \x20   bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL0:\n\
             \x20   ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.f32 %fsc2, [p_sc0];\n\
             \x20   ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             \x20   bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL1:\n\
             \x20   ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.f32 %fsc2, [p_sc1];\n\
             \x20   ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             L_{lbl}_SELD:\n\
             \x20   shl.b32 %r5, %r32, 5;"
        );
    } else {
        out.push_str(
            "    ld.param.u64 %rd2, [p_w];\n\
                 ld.param.u64 %rd3, [p_ws];\n\
                 ld.param.f32 %fsc2, [p_scale2];\n\
                 ld.param.u64 %rd4, [p_out];\n\
                 ld.param.u64 %rd20, [p_accum_scale];\n\
                 ld.param.u32 %r11, [p_N];\n\
                 mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n",
        );
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 5;\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, 32;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   add.u32 %r33, %r7, 16; add.u32 %r34, %r7, 24;\n\
         \x20   setp.lt.u32 %p9,  %r7,  %r11; setp.lt.u32 %p10,  %r8,  %r11;\n\
         \x20   setp.lt.u32 %pq9, %r33, %r11; setp.lt.u32 %pq10, %r34, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shl.b32 %r13, %r14, 4; cvt.u64.u32 %rd_w16, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   shl.b32 %r27, %r13, 4; cvt.u64.u32 %rd_s16, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9;  and.pred %p5, %p7, %p10;  or.pred %p11,  %p4, %p5;\n\
         \x20   and.pred %p4, %p6, %pq9; and.pred %p5, %p7, %pq10; or.pred %pq11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd3, %rd6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;\n\
         \x20   setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n\
         \x20   add.u32 %r26, %r3,  8; setp.lt.u32 %pr1, %r26, %r19; and.pred %psb1, %p6, %pr1;\n\
         \x20   add.u32 %r26, %r3, 16; setp.lt.u32 %pr2, %r26, %r19; and.pred %psb2, %p6, %pr2;\n\
         \x20   add.u32 %r26, %r3, 24; setp.lt.u32 %pr3, %r26, %r19; and.pred %psb3, %p6, %pr3;\n\
         \x20   shr.u32 %r15, %r12, 7;"
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0; mov.f32 %e{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {{%w0, %w1, %w2, %w3}}, [%rd12];\n\
         \x20   add.u64 %rd13, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];"
    );
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %sfd0, 0; mov.b32 %sfd1, 0;\n\
             add.u64 %rd12, %rd12, %rd_w16;\n\
             @%pq9  ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%rd12];\n\
             add.u64 %rd13, %rd12, %rd16;\n\
             @%pq10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd13];\n\
             add.u64 %rd14, %rd14, %rd_s16;\n\
             @%pq11 ld.global.nc.v2.u32 {%sfd0, %sfd1}, [%rd14];\n\
             add.u64 %rd13, %rd7, %rd10;\n\
             add.u64 %rd15, %rd9, %rd11;\n",
    );
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%d0_0", "%d2_0", "%d0_1", "%d2_1");
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%d1_0", "%d3_0", "%d1_1", "%d3_1");
    out.push_str(
        "    mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
             @%pr0  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd13];\n\
             @%psb0 ld.global.nc.v2.u32 {%sfb0, %sfb1}, [%rd15];\n",
    );
    for t in 0..4usize {
        let b = t * 4;
        emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        if t + 1 < 4 {
            let nt = t + 1;
            let _ = writeln!(
                out,
                "    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                 \x20   mov.b32 %w0, %sfb0; mov.b32 %w1, %sfb1;\n\
                 \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
                 \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
                 \x20   @%pr{nt}  ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd13];\n\
                 \x20   @%psb{nt} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %w0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %w1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, {{%d0_0, %d1_0, %d2_0, %d3_0}}, {{%b0_0, %b1_0}}, {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, %sfd0, {{0, 0}}, %w0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, {{%d0_1, %d1_1, %d2_1, %d3_1}}, {{%b0_1, %b1_1}}, {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, %sfd1, {{0, 0}}, %w1, {{0, 0}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        } else {
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, {{%d0_0, %d1_0, %d2_0, %d3_0}}, {{%b0_0, %b1_0}}, {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, %sfd0, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, {{%d0_1, %d1_1, %d2_1, %d3_1}}, {{%b0_1, %b1_1}}, {{%e{b0}, %e{b1}, %e{b2}, %e{b3}}}, %sfd1, {{0, 0}}, %sfb1, {{0, 0}};",
                b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;\n\
         \x20   setp.ne.u64 %p12, %rd20, 0;"
    );

    let emit_store_pass = |o: &mut String, tag: &str, col_reg: &str, p_lo: &str, p_hi: &str| {
        let _ = writeln!(
            o,
            "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
             \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_END_{tag};\n\
             \x20   add.u32 %r25, %r6, %r24;\n\
             \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd22, {col_reg}; add.u64 %rd19, %rd19, %rd22;\n\
             \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
             \x20   @!%p12 bra L_{lbl}_S0_{tag};\n\
             \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
             \x20   @{p_lo} ld.global.f32 %fx1, [%rd19 +  0]; @{p_lo} fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
             \x20   @{p_hi} ld.global.f32 %fx2, [%rd19 + 32]; @{p_hi} fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
             L_{lbl}_S0_{tag}:\n\
             \x20   @{p_lo} st.global.f32 [%rd19 +  0], %fa0;\n\
             \x20   @{p_hi} st.global.f32 [%rd19 + 32], %fa2;\n\
             \x20   add.u32 %r24, %r24, 1;\n\
             \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_END_{tag};\n\
             \x20   add.u32 %r25, %r6, %r24;\n\
             \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd22, {col_reg}; add.u64 %rd19, %rd19, %rd22;\n\
             \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
             \x20   @!%p12 bra L_{lbl}_S1_{tag};\n\
             \x20   cvt.u64.u32 %rd21, %r25; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd20, %rd21; ld.global.nc.f32 %fx0, [%rd21];\n\
             \x20   @{p_lo} ld.global.f32 %fx1, [%rd19 +  0]; @{p_lo} fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
             \x20   @{p_hi} ld.global.f32 %fx2, [%rd19 + 32]; @{p_hi} fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
             L_{lbl}_S1_{tag}:\n\
             \x20   @{p_lo} st.global.f32 [%rd19 +  0], %fa1;\n\
             \x20   @{p_hi} st.global.f32 [%rd19 + 32], %fa3;\n\
             L_{lbl}_END_{tag}:"
        );
    };

    for (nt, (acc_p, col_r, plo, phi)) in [
        ("%c", "%r7", "%p9", "%p10"),
        ("%e", "%r33", "%pq9", "%pq10"),
    ]
    .iter()
    .enumerate()
    {
        let tag = format!("N{nt}");
        for t in 0..4usize {
            let off = t * 4096;
            let b = t * 4;
            let _ = writeln!(
                out,
                "    st.shared.v4.f32 [%rd18 + {off}], {{{acc_p}{}, {acc_p}{}, {acc_p}{}, {acc_p}{}}};",
                b, b + 1, b + 2, b + 3
            );
        }
        let _ = writeln!(
            out,
            "    bar.sync 0;\n\
             \x20   setp.ge.u32 %p2, %r1, 4; @%p2 bra L_{lbl}_END_{tag};\n\
             \x20   shl.b32 %r22, %r1, 12; add.u32 %r22, %r22, %r23;\n\
             \x20   cvt.u64.u32 %rd24, %r22; add.u64 %rd24, %rd17, %rd24;"
        );
        emit_sk8_tree_reduce(out, "%rd24", "%fa0", "%fa1", "%fa2", "%fa3");
        emit_store_pass(out, &tag, col_r, plo, phi);
        if nt == 0 {
            out.push_str("    bar.sync 0;\n");
        }
    }
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// 3. Ping-pong Gate/Up `W` prefetch MXF4 SwiGLU (`SK=8`, `BM in {8, 16, 32}`, `BN=16`).
/// `BM=8` holds `X` in registers (1 tile = 6 regs -> 1,506 GB/s); `BM=16,32` streams `X`
/// 1 tile at a time from L1 cache to keep register count low (zero spills).
/// Strict `0-ULP` bit-identity with `fast22 sk8_swiglu`, with optional fused `NVFP4-g16` epilogue.
fn emit_sk8_swiglu_pipe2_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = match bm {
        8 => 3,
        16 => 4,
        _ => 5,
    };
    let tile_red_bytes = 8 * 512; // 4096
    let half_red = tiles * tile_red_bytes;
    let s_red_bytes = half_red * 2;
    let acc_count = tiles * 4;
    let keep_x_in_regs = bm == 8;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_wgs,\n\
         \x20   .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_wus,\n\
         \x20   .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_out_xq,\n\
         \x20   .param .u64 p_out_xs,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_oxq, %p_r30, %p_nz, %pq, %p_nxt, %pn9, %pn10, %pn11, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1, %csfa0, %csfa1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfb0, %sfb1, %csfb0, %csfb1;\n\
         \x20   .reg .b32  %w<4>, %v<4>, %xb<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_oxq, %rd_oxs, %rd_xcur, %rd_xscur;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_wgs];\n\
         \x20   ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu];\n\
         \x20   ld.param.u64 %rd21, [p_wus];\n\
         \x20   ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd_oxq, [p_out_xq];\n\
         \x20   ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_I];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd12, %r16, %r13;\n\
         \x20   add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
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
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    // Prologue: prefetch initial Gate W
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
         \x20   mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {{%w0, %w1, %w2, %w3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {{%v0, %v1, %v2, %v3}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         L_{lbl}_KB:\n\
         \x20   add.u64 %rd_xcur, %rd7, %rd10;\n\
         \x20   add.u64 %rd_xscur, %rd9, %rd11;\n\
         \x20   mov.u64 %rd13, %rd_xcur; mov.u64 %rd15, %rd_xscur;\n\
         \x20   mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
         \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
         \x20   @%pr0  ld.global.nc.v4.u32 {{%xb0, %xb1, %xb2, %xb3}}, [%rd13];\n\
         \x20   @%psb0 ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];"
    );
    // Transpose Gate W -> %a, IMMEDIATELY prefetch Up W -> (%w, %v, %sfa)
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %csfa0, %sfa0; mov.b32 %csfa1, %sfa1;\n\
             mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
             add.u64 %rd12, %rd22, %rd10;\n\
             @%p9  ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%rd12];\n\
             add.u64 %rd12, %rd12, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n\
             add.u64 %rd14, %rd23, %rd11;\n\
             @%p11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n",
    );
    if keep_x_in_regs {
        emit_quad_transpose_4x4(out, "%xb0", "%xb1", "%xb2", "%xb3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        out.push_str(
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cg0, %cg1, %cg2, %cg3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%b0_0, %b1_0}, {%cg0, %cg1, %cg2, %cg3}, %csfa0, {0, 0}, %sfb0, {0, 0};\n\
                 mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cg0, %cg1, %cg2, %cg3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%b0_1, %b1_1}, {%cg0, %cg1, %cg2, %cg3}, %csfa1, {0, 0}, %sfb1, {0, 0};\n",
        );
    } else {
        for t in 0..tiles {
            let b = t * 4;
            emit_quad_transpose_4x4(out, "%xb0", "%xb1", "%xb2", "%xb3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            if t + 1 < tiles {
                let nt = t + 1;
                let _ = writeln!(
                    out,
                    "    mov.b32 %csfb0, %sfb0; mov.b32 %csfb1, %sfb1;\n\
                     \x20   add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                     \x20   mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
                     \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
                     \x20   @%pr{nt}  ld.global.nc.v4.u32 {{%xb0, %xb1, %xb2, %xb3}}, [%rd13];\n\
                     \x20   @%psb{nt} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %csfa0, {{0, 0}}, %csfb0, {{0, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %csfa1, {{0, 0}}, %csfb1, {{0, 0}};",
                    b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %csfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %csfa1, {{0, 0}}, %sfb1, {{0, 0}};",
                    b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
                );
            }
        }
        // Reload X[0] from L1 before Up W transposes so it's ready right away!
        out.push_str(
            "    mov.u64 %rd13, %rd_xcur; mov.u64 %rd15, %rd_xscur;\n\
                 mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
                 mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
                 @%pr0  ld.global.nc.v4.u32 {%xb0, %xb1, %xb2, %xb3}, [%rd13];\n\
                 @%psb0 ld.global.nc.v2.u32 {%sfb0, %sfb1}, [%rd15];\n",
        );
    }
    // Transpose Up W -> %a, IMMEDIATELY prefetch NEXT-K Gate W -> (%w, %v, %sfa), then execute Up MMAs!
    emit_quad_transpose_4x4(out, "%w0", "%w1", "%w2", "%w3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%v0", "%v1", "%v2", "%v3", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    out.push_str(
        "    mov.b32 %csfa0, %sfa0; mov.b32 %csfa1, %sfa1;\n\
             add.u32 %r18, %r18, 8;\n\
             setp.lt.u32 %p_nxt, %r18, %r15;\n\
             and.pred %pn9, %p_nxt, %p9; and.pred %pn10, %p_nxt, %p10; and.pred %pn11, %p_nxt, %p11;\n\
             shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
             shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
             mov.b32 %w0, 0; mov.b32 %w1, 0; mov.b32 %w2, 0; mov.b32 %w3, 0;\n\
             mov.b32 %v0, 0; mov.b32 %v1, 0; mov.b32 %v2, 0; mov.b32 %v3, 0;\n\
             mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
             add.u64 %rd12, %rd5, %rd10;\n\
             @%pn9  ld.global.nc.v4.u32 {%w0, %w1, %w2, %w3}, [%rd12];\n\
             add.u64 %rd12, %rd12, %rd16;\n\
             @%pn10 ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd12];\n\
             add.u64 %rd14, %rd6, %rd11;\n\
             @%pn11 ld.global.nc.v2.u32 {%sfa0, %sfa1}, [%rd14];\n",
    );
    if keep_x_in_regs {
        out.push_str(
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cu0, %cu1, %cu2, %cu3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%b0_0, %b1_0}, {%cu0, %cu1, %cu2, %cu3}, %csfa0, {0, 0}, %sfb0, {0, 0};\n\
                 mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 {%cu0, %cu1, %cu2, %cu3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%b0_1, %b1_1}, {%cu0, %cu1, %cu2, %cu3}, %csfa1, {0, 0}, %sfb1, {0, 0};\n",
        );
    } else {
        for t in 0..tiles {
            let b = t * 4;
            emit_quad_transpose_4x4(out, "%xb0", "%xb1", "%xb2", "%xb3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
            if t + 1 < tiles {
                let nt = t + 1;
                let _ = writeln!(
                    out,
                    "    mov.b32 %csfb0, %sfb0; mov.b32 %csfb1, %sfb1;\n\
                     \x20   add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                     \x20   mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
                     \x20   mov.b32 %sfb0, 0; mov.b32 %sfb1, 0;\n\
                     \x20   @%pr{nt}  ld.global.nc.v4.u32 {{%xb0, %xb1, %xb2, %xb3}}, [%rd13];\n\
                     \x20   @%psb{nt} ld.global.nc.v2.u32 {{%sfb0, %sfb1}}, [%rd15];\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %csfa0, {{0, 0}}, %csfb0, {{0, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %csfa1, {{0, 0}}, %csfb1, {{0, 0}};",
                    b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
                );
            } else {
                let _ = writeln!(
                    out,
                    "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %csfa0, {{0, 0}}, %sfb0, {{0, 0}};\n\
                     \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                     \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %csfa1, {{0, 0}}, %sfb1, {{0, 0}};",
                    b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
                );
            }
        }
    }
    let _ = writeln!(
        out,
        "    @%p_nxt bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off_g = t * tile_red_bytes;
        let off_u = half_red + off_g;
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
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, 12; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, {half_red};"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   @%p_oxq bra L_{lbl}_QOUT;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg3;\n\
         \x20   bra L_{lbl}_EXIT;\n\
         L_{lbl}_QOUT:\n\
         \x20   setp.lt.u32 %p3, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p_r30, %p3;\n\
         \x20   setp.eq.u32 %p13, %r3, 0;"
    );
    emit_swiglu_row_quant_g16(out, "%cg0", "%cg2", "%r25");
    let _ = writeln!(
        out,
        "    add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p13, %p4;"
    );
    emit_swiglu_row_quant_g16(out, "%cg1", "%cg3", "%r25");
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// 5. `sm120_w2_gdn_chunk64_wy_scan_v32_f32`:
/// 0-ULP identical to `sm120_gdn_chunk64_wy_scan_v64_f32` & `gdn_chunk64_wy_scan_gen_f32`,
/// with 32 V-cols/CTA (`Grid=(nv, 4, 1)`, `Block=256`, `30.0 KiB` SMEM, `%fs<16>`, `%fa<8>`).
fn emit_gdn_wy_scan_v32_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // 5. sm120_w2_gdn_chunk64_wy_scan_v32_f32 (32 V-cols/CTA, 30 KiB SMEM, %fs<16>)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_gdn_chunk64_wy_scan_v32_f32(\n\
             .param .u64 p_scratch,\n\
             .param .u64 p_decay,\n\
             .param .u64 p_state,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_state_bf16,\n\
             .param .u32 p_nv\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_Sb[8704];\n\
             .shared .align 16 .b8 s_Db[4608];\n\
             .shared .align 16 .b8 s_A[17408];\n\
         \n\
             .reg .pred %p<8>, %p_bf16;\n\
             .reg .u32  %r<52>;\n\
             .reg .u64  %rd<40>;\n\
             .reg .f32  %f<10>, %fa<8>, %fs<16>;\n\
             .reg .b32  %ma<8>, %mb<4>, %pk<4>;\n\
         \n\
             ld.param.u64 %rd0, [p_scratch];\n\
             ld.param.u64 %rd1, [p_decay];\n\
             ld.param.u64 %rd2, [p_state];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r0,  [p_M];\n\
             ld.param.u32 %r1,  [p_n_chunks];\n\
             ld.param.u32 %r45, [p_state_bf16];\n\
             ld.param.u32 %r46, [p_nv];\n\
             shl.b32 %r47, %r46, 7;\n\
             setp.ne.u32 %p_bf16, %r45, 0;\n\
         \n\
             mov.u32 %r2, %ctaid.x;\n\
             mov.u32 %r3, %ctaid.y;\n\
             mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5;\n\
             and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 2;\n\
             and.b32 %r8, %r6, 3;\n\
             shl.b32 %r9, %r3, 5; // v_base = ctaid.y * 32\n\
         \n\
             // State-update warp partition: warp_k = warp>>1 (0..3 -> 32 K rows), warp_v = warp&1 (0..1 -> 16 V cols)\n\
             shr.u32 %r48, %r5, 1; shl.b32 %r48, %r48, 5; add.u32 %r48, %r48, %r7;\n\
             and.b32 %r49, %r5, 1; shl.b32 %r49, %r49, 4;\n\
             shl.b32 %r50, %r8, 1; add.u32 %r50, %r49, %r50;\n\
         \n\
             shl.b32 %r12, %r2, 14; shl.b32 %r13, %r48, 7; add.u32 %r12, %r12, %r13;\n\
             add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r50;\n\
             cvt.u64.u32 %rd4, %r12;\n\
             @!%p_bf16 shl.b64 %rd4, %rd4, 2;\n\
             @%p_bf16  shl.b64 %rd4, %rd4, 1;\n\
             add.u64 %rd4, %rd2, %rd4;\n\
             mov.u64 %rd12, s_Sb;\n",
    );
    for nt in 0..2usize {
        let base_fs = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V32_LDS_B16_{nt};\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   bra L_V32_LDS_SB_{nt};\n\
             L_V32_LDS_B16_{nt}:\n\
             \x20   ld.global.b32 %pk0, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk1, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk2, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk3, [%rd4 + {}];\n\
             \x20   shl.b32 %r20, %pk0, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk0, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk1, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk1, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk2, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk2, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk3, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk3, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             L_V32_LDS_SB_{nt}:\n\
             \x20   add.u32 %r20, %r50, {v_add}; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r48, 1; add.u32 %r20, %r20, %r21;\n\
             \x20   cvt.u64.u32 %rd30, %r20; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20; shr.u32 %r20, %pk0, 16; st.shared.u16 [%rd30 + 272], %r20;\n\
             \x20   and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r20; shr.u32 %r20, %pk1, 16; st.shared.u16 [%rd30 + 288], %r20;\n\
             \x20   and.b32 %r20, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r20; shr.u32 %r20, %pk2, 16; st.shared.u16 [%rd30 + 304], %r20;\n\
             \x20   and.b32 %r20, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r20; shr.u32 %r20, %pk3, 16; st.shared.u16 [%rd30 + 320], %r20;",
            base_fs, base_fs + 1, g_f32_off,
            base_fs + 2, base_fs + 3, g_f32_off + 4096,
            base_fs + 4, base_fs + 5, g_f32_off + 8192,
            base_fs + 6, base_fs + 7, g_f32_off + 12288,
            base_fs + 1, base_fs,
            base_fs + 3, base_fs + 2,
            base_fs + 5, base_fs + 4,
            base_fs + 7, base_fs + 6,
            g_b16_off,
            g_b16_off + 2048,
            g_b16_off + 4096,
            g_b16_off + 6144,
            base_fs, base_fs + 1,
            base_fs + 2, base_fs + 3,
            base_fs + 4, base_fs + 5,
            base_fs + 6, base_fs + 7
        );
    }

    out.push_str(
        "    bar.sync 0;\n\
         \n\
         \x20   // Chunk-op warp partition: warp_m = warp>>1 (0..3 -> 16 M rows), warp_n = warp&1 (0..1 -> 16 V cols)\n\
         \x20   shr.u32 %r16, %r5, 1;\n\
         \x20   and.b32 %r17, %r5, 1;\n\
         \x20   shl.b32 %r18, %r16, 4;\n\
         \x20   shl.b32 %r19, %r17, 4;\n\
         \n\
         \x20   mov.u64 %rd10, s_A;\n\
         \x20   mov.u64 %rd15, s_Db;\n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd9, %r20; add.u64 %rd9, %rd10, %rd9;\n\
         \x20   add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 272; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;\n\
         \n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 144; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;\n\
         \x20   add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 144; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd14, %r22; add.u64 %rd14, %rd15, %rd14;\n\
         \n\
         \x20   add.u32 %r24, %r18, %r7;\n\
         \x20   shl.b32 %r25, %r8, 1; add.u32 %r25, %r19, %r25;\n\
         \x20   mul.lo.u32 %r26, %r25, 144; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;\n\
         \n\
         \x20   // 256-thread cp.async offsets for [64, 128] (4x 16-row stripes)\n\
         \x20   shr.u32 %r26, %r4, 4;\n\
         \x20   and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4;\n\
         \x20   shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29;\n\
         \x20   mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19;\n\
         \n\
         \x20   // 256-thread cp.async offsets for [64, 64] M_intra & [128, 64] K_hat^T\n\
         \x20   shr.u32 %r26, %r4, 3;\n\
         \x20   and.b32 %r27, %r4, 7; shl.b32 %r29, %r27, 4;\n\
         \x20   shl.b32 %r30, %r26, 7; add.u32 %r31, %r30, %r29; cvt.u64.u32 %rd32, %r31;\n\
         \x20   mul.lo.u32 %r31, %r26, 144; add.u32 %r31, %r31, %r29; cvt.u64.u32 %rd33, %r31; add.u64 %rd33, %rd10, %rd33;\n\
         \x20   and.b32 %r31, %r26, 7; xor.b32 %r31, %r27, %r31; shl.b32 %r31, %r31, 4; add.u32 %r31, %r30, %r31;\n\
         \x20   cvt.u64.u32 %rd35, %r31; add.u64 %rd35, %rd10, %rd35;\n\
         \n\
         \x20   // Precompute K_hat^T read base & XOR mask for S update\n\
         \x20   shl.b32 %r34, %r48, 7; cvt.u64.u32 %rd26, %r34; add.u64 %rd26, %rd10, %rd26;\n\
         \x20   shl.b32 %r33, %r7, 4; shl.b32 %r34, %r8, 2; xor.b32 %r33, %r33, %r34;\n\
         \n\
         \x20   mov.u32 %r28, 0;\n\
         L_V32_CHUNK:\n\
         \x20   setp.ge.u32 %p0, %r28, %r1; @%p0 bra L_V32_STORE_S;\n\
         \x20   mul.lo.u32 %r29, %r28, %r46; add.u32 %r29, %r29, %r2;\n\
         \x20   mul.wide.u32 %rd20, %r29, 73728; add.u64 %rd20, %rd0, %rd20;\n\
         \n\
         \x20   // 2a. Load W[64, 128] -> s_A\n\
         \x20   add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2b. Delta = U - W @ S (2 MMAs/k16 per warp!)\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V32_WS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V32_WS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2c. Overlap Q_hat[64, 128] -> s_A behind U load + s_Db write\n\
         \x20   add.u64 %rd21, %rd20, %rd18;\n\
         \x20   cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group;\n\
         \x20   shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;\n\
         \x20   cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 49152;\n\
         \x20   ld.global.nc.b32 %pk0, [%rd23 +    0]; ld.global.nc.b32 %pk1, [%rd23 + 2048];\n\
         \x20   ld.global.nc.b32 %pk2, [%rd23 +   16]; ld.global.nc.b32 %pk3, [%rd23 + 2064];\n\
         \x20   shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa0, %f0, %fa0;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa1, %f1, %fa1;\n\
         \x20   shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa2, %f2, %fa2;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa3, %f3, %fa3;\n\
         \x20   shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa4, %f4, %fa4;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa5, %f5, %fa5;\n\
         \x20   shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa6, %f6, %fa6;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa7, %f7, %fa7;\n\
         \x20   cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;\n\
         \x20   cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4; cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +    0], %r32; shr.u32 %r32, %pk0, 16; st.shared.u16 [%rd17 +  144], %r32;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   16], %r32; shr.u32 %r32, %pk1, 16; st.shared.u16 [%rd17 +  160], %r32;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1152], %r32; shr.u32 %r32, %pk2, 16; st.shared.u16 [%rd17 + 1296], %r32;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1168], %r32; shr.u32 %r32, %pk3, 16; st.shared.u16 [%rd17 + 1312], %r32;\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2d. O_inter = Q_hat @ S\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V32_QS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V32_QS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2e. Load M_intra[64, 64] -> s_A\n\
         \x20   add.u64 %rd21, %rd20, 65536; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global [%rd33 +    0], [%rd21 +    0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd33 + 4608], [%rd21 + 4096], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2f. O += M_intra @ Delta (strictly lower-triangular: r30 <= warp_m)\n\
         \x20   mov.u64 %rd21, %rd13; mov.u64 %rd22, %rd14;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V32_MD:\n\
         \x20   setp.gt.u32 %p1, %r30, %r16; @%p1 bra L_V32_MD_DONE;\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 1152]; ld.shared.b32 %mb3, [%rd22 + 1168];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; bra L_V32_MD;\n\
         L_V32_MD_DONE:\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2g. Overlap K_hat^T[128, 64] -> s_A behind O global stores\n\
         \x20   add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global [%rd35 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 +  4096], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 +  8192], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global [%rd35 + 12288], [%rd21 + 12288], 16;\n\
         \x20   cp.async.commit_group;\n\
         \n\
         \x20   shl.b32 %r32, %r28, 6; add.u32 %r32, %r32, %r24;\n\
         \x20   shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;\n\
         \x20   add.u32 %r36, %r32, 0; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V32_O0;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa0, %fa1}; st.global.v2.f32 [%rd24 + 32], {%fa4, %fa5};\n\
         L_V32_O0:\n\
         \x20   add.u32 %r36, %r32, 8; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V32_O1;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa2, %fa3}; st.global.v2.f32 [%rd24 + 32], {%fa6, %fa7};\n\
         L_V32_O1:\n\
         \n\
         \x20   // 2h. Register-resident S[128, 32] = dec * S + K_hat^T[128, 64] @ Delta[64, 32]!\n\
         \x20   cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
         \x20   ld.global.nc.f32 %f9, [%rd25];\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f9;");
    }
    for kt in 0..4usize {
        let m0 = kt * 32;
        let m1 = m0 + 16;
        let _ = writeln!(
            out,
            "    xor.b32 %r40, %r33, {m0}; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;\n\
             \x20   xor.b32 %r41, %r33, {m1}; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;\n\
             \x20   ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];\n\
             \x20   ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];\n\
             \x20   ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];\n\
             \x20   ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];"
        );
        for nt in 0..2usize {
            let b = nt * 8;
            let v_add = nt * 8;
            let kb0 = kt * 32;
            let kb1 = kb0 + 16;
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r49, {v_add}; add.u32 %r36, %r36, %r7; mul.lo.u32 %r35, %r36, 144; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;\n\
                 \x20   cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;\n\
                 \x20   ld.shared.b32 %mb0, [%rd28 + {kb0}]; ld.shared.b32 %mb1, [%rd28 + {kb1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};",
                b, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 3,
                b + 4, b + 5, b + 6, b + 7, b + 4, b + 5, b + 6, b + 7
            );
        }
    }
    for nt in 0..2usize {
        let b = nt * 8;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk0, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk0, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk1, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk1, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk2, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk2, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk3, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk3, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   add.u32 %r35, %r50, {v_add}; mul.lo.u32 %r35, %r35, 272; shl.b32 %r36, %r48, 1; add.u32 %r35, %r35, %r36;\n\
             \x20   cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;\n\
             \x20   and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;\n\
             \x20   and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;\n\
             \x20   and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;",
            b + 1, b, b + 3, b + 2, b + 5, b + 4, b + 7, b + 6,
            b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   bra L_V32_CHUNK;\n\
         \n\
         L_V32_STORE_S:\n",
    );
    for nt in 0..2usize {
        let b = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V32_STS_B16_{nt};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   bra L_V32_STS_DONE_{nt};\n\
             L_V32_STS_B16_{nt}:\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk0;\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk1;\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk2;\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk3;\n\
             L_V32_STS_DONE_{nt}:",
            g_f32_off, b, b + 1,
            g_f32_off + 4096, b + 2, b + 3,
            g_f32_off + 8192, b + 4, b + 5,
            g_f32_off + 12288, b + 6, b + 7,
            b + 1, b, g_b16_off,
            b + 3, b + 2, g_b16_off + 2048,
            b + 5, b + 4, g_b16_off + 4096,
            b + 7, b + 6, g_b16_off + 6144
        );
    }
    out.push_str("    ret;\n}\n");
}

/// Deterministic 16-warp binary-tree reduction (`16 -> 8 -> 4 -> 2 -> 1`, 512-byte stride per warp),
/// bit-identical to `ptx_sm120_fast23::emit_sk16_tree_reduce`.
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

/// Wave 2 (`w2-r13`, R13.3): ILP-batched-load `SK=8` SwiGLU (`bm` in `{8, 16}`, `BN=16`).
/// Issues ALL `X + XS + Gate_row0/1 + Gate_SFA + Up_row0/1 + Up_SFA` loads back-to-back
/// (`ld.global.cs` on streaming weights) before any `emit_quad_transpose_4x4`, eliminating 6 serialized
/// HBM/L2 load stalls per K-iteration while remaining strict `0-ULP` bit-identical to `fast22 sk8_swiglu`.
fn emit_sk8_swiglu_ilp_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 8 { 3 } else { 4 };
    let tile_red_bytes = 8 * 512;
    let half_red = tiles * tile_red_bytes;
    let s_red_bytes = half_red * 2;
    let tile_red_shift = 12;
    let acc_count = tiles * 4;
    let vx_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_wgs,\n\
         \x20   .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_wus,\n\
         \x20   .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_out_xq,\n\
         \x20   .param .u64 p_out_xs,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_oxq, %p_r30, %p_nz, %pq, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %sfag0, %sfag1, %sfau0, %sfau1;\n\
         \x20   .reg .b32  %xba<{tiles}>, %xbb<{tiles}>, %xbc<{tiles}>, %xbd<{tiles}>, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %vx<{vx_count}>, %vg<8>, %vu<8>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_oxq, %rd_oxs;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg];\n\
         \x20   ld.param.u64 %rd3, [p_wgs];\n\
         \x20   ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu];\n\
         \x20   ld.param.u64 %rd21, [p_wus];\n\
         \x20   ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u64 %rd_oxq, [p_out_xq];\n\
         \x20   ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r11, [p_I];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4;\n\
         \x20   shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd12, %r16, %r13;\n\
         \x20   add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15;\n\
         \x20   @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   // Issue ALL X + Gate + Up global loads back-to-back before any transpose!\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;"
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let vb = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %vx{v0}, 0; mov.b32 %vx{v1}, 0; mov.b32 %vx{v2}, 0; mov.b32 %vx{v3}, 0;\n\
             \x20   mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%vx{v0}, %vx{v1}, %vx{v2}, %vx{v3}}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];",
            v0 = vb, v1 = vb + 1, v2 = vb + 2, v3 = vb + 3
        );
    }
    out.push_str(
        "    mov.b32 %vg0, 0; mov.b32 %vg1, 0; mov.b32 %vg2, 0; mov.b32 %vg3, 0;\n\
         \x20   mov.b32 %vg4, 0; mov.b32 %vg5, 0; mov.b32 %vg6, 0; mov.b32 %vg7, 0;\n\
         \x20   mov.b32 %sfag0, 0; mov.b32 %sfag1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.cs.v4.u32 {%vg0, %vg1, %vg2, %vg3}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.cs.v4.u32 {%vg4, %vg5, %vg6, %vg7}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.cs.v2.u32 {%sfag0, %sfag1}, [%rd14];\n\
         \x20   mov.b32 %vu0, 0; mov.b32 %vu1, 0; mov.b32 %vu2, 0; mov.b32 %vu3, 0;\n\
         \x20   mov.b32 %vu4, 0; mov.b32 %vu5, 0; mov.b32 %vu6, 0; mov.b32 %vu7, 0;\n\
         \x20   mov.b32 %sfau0, 0; mov.b32 %sfau1, 0;\n\
         \x20   add.u64 %rd12, %rd22, %rd10;\n\
         \x20   @%p9  ld.global.cs.v4.u32 {%vu0, %vu1, %vu2, %vu3}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.cs.v4.u32 {%vu4, %vu5, %vu6, %vu7}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd23, %rd11;\n\
         \x20   @%p11 ld.global.cs.v2.u32 {%sfau0, %sfau1}, [%rd14];\n",
    );
    for t in 0..tiles {
        let vb = t * 4;
        emit_quad_transpose_4x4(
            out,
            &format!("%vx{}", vb), &format!("%vx{}", vb + 1), &format!("%vx{}", vb + 2), &format!("%vx{}", vb + 3),
            &format!("%xba{t}"), &format!("%xbb{t}"), &format!("%xbc{t}"), &format!("%xbd{t}"),
        );
    }
    emit_quad_transpose_4x4(out, "%vg0", "%vg1", "%vg2", "%vg3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vg4", "%vg5", "%vg6", "%vg7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfag0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfag1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    emit_quad_transpose_4x4(out, "%vu0", "%vu1", "%vu2", "%vu3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vu4", "%vu5", "%vu6", "%vu7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfau0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfau1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off_g = t * tile_red_bytes;
        let off_u = half_red + off_g;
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
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, {half_red};"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   @%p_oxq bra L_{lbl}_QOUT;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg3;\n\
         \x20   bra L_{lbl}_EXIT;\n\
         L_{lbl}_QOUT:\n\
         \x20   setp.lt.u32 %p3, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p_r30, %p3;\n\
         \x20   setp.eq.u32 %p13, %r3, 0;"
    );
    emit_swiglu_row_quant_g16(out, "%cg0", "%cg2", "%r25");
    let _ = writeln!(
        out,
        "    add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p13, %p4;"
    );
    emit_swiglu_row_quant_g16(out, "%cg1", "%cg3", "%r25");
    let _ = writeln!(
        out,
        "L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave 2 (`w2-r13`, R13.3): ILP-batched-load `SK=16` single-matrix MXF4 decode (`bm` in `{8, 16}`, `BN=16`).
/// Issues `W_row0 + W_row1 + SFA + X + SFB` back-to-back before any `emit_quad_transpose_4x4`.
/// Strict `0-ULP` bit-identical to `fast23 sk16_dec`.
fn emit_sk16_dec_ilp_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 8 { 3 } else { 4 };
    let tile_red_bytes = 16 * 512;
    let tile_red_shift = 13;
    let smem_floats = tiles * 16 * 128;
    let acc_count = tiles * 4;
    let vx_count = tiles * 4;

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
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %vw<8>, %vx<{vx_count}>, %qt<2>, %qa<4>;\n\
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
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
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
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.cs.v4.u32 {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.cs.v4.u32 {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.cs.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;"
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let vb = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %vx{v0}, 0; mov.b32 %vx{v1}, 0; mov.b32 %vx{v2}, 0; mov.b32 %vx{v3}, 0;\n\
             \x20   mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%vx{v0}, %vx{v1}, %vx{v2}, %vx{v3}}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];",
            v0 = vb, v1 = vb + 1, v2 = vb + 2, v3 = vb + 3
        );
    }
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    for t in 0..tiles {
        let vb = t * 4;
        let b = t * 4;
        emit_quad_transpose_4x4(
            out,
            &format!("%vx{}", vb), &format!("%vx{}", vb + 1), &format!("%vx{}", vb + 2), &format!("%vx{}", vb + 3),
            "%b0_0", "%b1_0", "%b0_1", "%b1_1",
        );
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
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

/// Wave 2 (`w2-r13`, R13.3): ILP-batched-load `SK=8` multi3 MXF4 decode (`bm` in `{8, 16}`, `BN=16`).
/// Issues `W_row0 + W_row1 + SFA + X + SFB` back-to-back before any `emit_quad_transpose_4x4`.
/// Strict `0-ULP` bit-identical to `fast22 sk8_multi3`.
fn emit_sk8_multi3_ilp_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 8 { 3 } else { 4 };
    let tile_red_bytes = 8 * 512;
    let s_red_bytes = tiles * tile_red_bytes;
    let tile_red_shift = 12;
    let acc_count = tiles * 4;
    let vx_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb,\n\
         \x20   .param .u64 p_xs,\n\
         \x20   .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
         \x20   .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
         \x20   .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %sfa0, %sfa1, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %vw<8>, %vx<{vx_count}>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb];\n\
         \x20   ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u32 %r10, [p_M];\n\
         \x20   ld.param.u32 %r12, [p_K];\n\
         \x20   ld.param.u32 %r30, [p_t0];\n\
         \x20   ld.param.u32 %r31, [p_t1];\n\
         \x20   mov.u32 %r32, %ctaid.x;\n\
         \x20   setp.lt.u32 %p0, %r32, %r30;\n\
         \x20   @%p0 bra L_{lbl}_SEL0;\n\
         \x20   sub.u32 %r32, %r32, %r30;\n\
         \x20   setp.lt.u32 %p0, %r32, %r31;\n\
         \x20   @%p0 bra L_{lbl}_SEL1;\n\
         \x20   sub.u32 %r32, %r32, %r31;\n\
         \x20   ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.f32 %fsc2, [p_sc2];\n\
         \x20   ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
         \x20   bra L_{lbl}_SELD;\n\
         L_{lbl}_SEL0:\n\
         \x20   ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.f32 %fsc2, [p_sc0];\n\
         \x20   ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
         \x20   bra L_{lbl}_SELD;\n\
         L_{lbl}_SEL1:\n\
         \x20   ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.f32 %fsc2, [p_sc1];\n\
         \x20   ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_{lbl}_SELD:\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   shl.b32 %r5, %r32, 4;\n\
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
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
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
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.cs.v4.u32 {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.cs.v4.u32 {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.cs.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;"
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let vb = t * 4;
        let _ = writeln!(
            out,
            "    mov.b32 %vx{v0}, 0; mov.b32 %vx{v1}, 0; mov.b32 %vx{v2}, 0; mov.b32 %vx{v3}, 0;\n\
             \x20   mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%vx{v0}, %vx{v1}, %vx{v2}, %vx{v3}}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];",
            v0 = vb, v1 = vb + 1, v2 = vb + 2, v3 = vb + 3
        );
    }
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    for t in 0..tiles {
        let vb = t * 4;
        let b = t * 4;
        emit_quad_transpose_4x4(
            out,
            &format!("%vx{}", vb), &format!("%vx{}", vb + 1), &format!("%vx{}", vb + 2), &format!("%vx{}", vb + 3),
            "%b0_0", "%b1_0", "%b0_1", "%b1_1",
        );
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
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
    emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2; mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %c1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %c3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave 2 (`w2-r18`, R18.3): Low-register streaming (`ld.global.cs`) ping-pong `SK=8` SwiGLU MXF4 decode.
/// Uses ONE `%vw<8>` weight register bank (half the weight registers of `R13.3` `ilp`!) and overlaps `Up`
/// `ld.global.cs` HBM loads with `Gate` Tensor Core MMAs -> zero L2 thrash, full occupancy at `M=1..16`,
/// strict `0-ULP` bit-identical to `fast22 sk8_swiglu`.
fn emit_sk8_swiglu_cs_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 8 { 3 } else { 4 };
    let tile_red_bytes = 8 * 512;
    let half_red = tiles * tile_red_bytes;
    let s_red_bytes = half_red * 2;
    let tile_red_shift = 12;
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb, .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out, .param .u64 p_out_xq, .param .u64 p_out_xs,\n\
         \x20   .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_oxq, %p_r30, %p_nz, %pq, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1;\n\
         \x20   .reg .b32  %sfa0, %sfa1, %sfau0, %sfau1;\n\
         \x20   .reg .b32  %xba<{tiles}>, %xbb<{tiles}>, %xbc<{tiles}>, %xbd<{tiles}>, %xsfa<{tiles}>, %xsfb<{tiles}>;\n\
         \x20   .reg .b32  %vx<4>, %vw<8>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_oxq, %rd_oxs;\n\
         \x20   .reg .f32  %cg<{acc_count}>, %cu<{acc_count}>, %fx<8>, %ft<4>, %fs2g, %fs2u;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu]; ld.param.u64 %rd21, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd_oxq, [p_out_xq]; ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   and.pred %p4, %p6, %p9; and.pred %p5, %p7, %p10; or.pred %p11, %p4, %p5;\n\
         \x20   selp.u32 %r16, %r7, %r8, %p6;\n\
         \x20   mul.wide.u32 %rd12, %r16, %r13; add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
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
         \x20   // Issue Gate W+S streaming loads FIRST (hide HBM latency behind X load+transpose!)\n\
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.cs.v4.u32 {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 ld.global.cs.v4.u32 {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.cs.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;"
    );
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n");
        }
        let _ = writeln!(
            out,
            "    mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
             \x20   mov.b32 %xsfa{t}, 0; mov.b32 %xsfb{t}, 0;\n\
             \x20   @%pr{t} ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa{t}, %xsfb{t}}}, [%rd15];"
        );
        emit_quad_transpose_4x4(
            out, "%vx0", "%vx1", "%vx2", "%vx3",
            &format!("%xba{t}"), &format!("%xbb{t}"), &format!("%xbc{t}"), &format!("%xbd{t}"),
        );
    }
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    // Immediately issue Up W+S into the NOW-DEAD %vw<8> bank BEFORE Gate MMAs!
    out.push_str(
        "    mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
             mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
             mov.b32 %sfau0, 0; mov.b32 %sfau1, 0;\n\
             add.u64 %rd12, %rd22, %rd10;\n\
             @%p9  ld.global.cs.v4.u32 {%vw0, %vw1, %vw2, %vw3}, [%rd12];\n\
             add.u64 %rd12, %rd12, %rd16;\n\
             @%p10 ld.global.cs.v4.u32 {%vw4, %vw5, %vw6, %vw7}, [%rd12];\n\
             add.u64 %rd14, %rd23, %rd11;\n\
             @%p11 ld.global.cs.v2.u32 {%sfau0, %sfau1}, [%rd14];\n",
    );
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfa0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cg{b0}, %cg{b1}, %cg{b2}, %cg{b3}}}, %sfa1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    for t in 0..tiles {
        let b = t * 4;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%xba{t}, %xbb{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfau0, {{0, 0}}, %xsfa{t}, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%xbc{t}, %xbd{t}}}, {{%cu{b0}, %cu{b1}, %cu{b2}, %cu{b3}}}, %sfau1, {{0, 0}}, %xsfb{t}, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   shl.b32 %r22, %r1, 9; shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    for t in 0..tiles {
        let off_g = t * tile_red_bytes;
        let off_u = half_red + off_g;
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
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r22, %r1, {tile_red_shift}; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cg0", "%cg1", "%cg2", "%cg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cg0, %cg0, %fs2g; mul.rn.f32 %cg1, %cg1, %fs2g; mul.rn.f32 %cg2, %cg2, %fs2g; mul.rn.f32 %cg3, %cg3, %fs2g;\n\
         \x20   add.u64 %rd18, %rd18, {half_red};"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%cu0", "%cu1", "%cu2", "%cu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %cu0, %cu0, %fs2u; mul.rn.f32 %cu1, %cu1, %fs2u; mul.rn.f32 %cu2, %cu2, %fs2u; mul.rn.f32 %cu3, %cu3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %cg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %cg0, %cg0, %ft0; mul.rn.f32 %cg0, %cg0, %cu0;\n\
         \x20   mul.rn.f32 %ft1, %cg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %cg1, %cg1, %ft1; mul.rn.f32 %cg1, %cg1, %cu1;\n\
         \x20   mul.rn.f32 %ft2, %cg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %cg2, %cg2, %ft2; mul.rn.f32 %cg2, %cg2, %cu2;\n\
         \x20   mul.rn.f32 %ft3, %cg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %cg3, %cg3, %ft3; mul.rn.f32 %cg3, %cg3, %cu3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   @%p_oxq bra L_{lbl}_QOUT;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg0;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg2;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9  st.global.f32 [%rd19 +  0], %cg1;\n\
         \x20   @%p10 st.global.f32 [%rd19 + 32], %cg3;\n\
         \x20   bra L_{lbl}_EXIT;\n\
         L_{lbl}_QOUT:\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p_r30, %p3; setp.eq.u32 %p13, %r3, 0;"
    );
    emit_swiglu_row_quant_g16(out, "%cg0", "%cg2", "%r25");
    let _ = writeln!(
        out,
        "    add.u32 %r24, %r24, 1; setp.lt.u32 %p4, %r24, %r19; add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p13, %p4;"
    );
    emit_swiglu_row_quant_g16(out, "%cg1", "%cg3", "%r25");
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// Wave 2 (`w2-r20`, R20.3): Blackwell-only (`sm_120a`/`sm_121a`) `BN=8` Packed Gate+Up `SK=8` SwiGLU (`bm` in `{8, 16}`).
/// Packs `Gate[col..col+8]` into rows `0..7` (`%a0, %a2`) and `Up[col..col+8]` into rows `8..15` (`%a1, %a3`)
/// of a SINGLE `m16n8k64` MMA (`selp.u64` selects Gate vs Up `SFA` scales for `r4==0` vs `r4==1`):
/// doubles grid (`2,176` CTAs on `Qwen3.8` = `98.5%` wave fill on `170` SMs), halves accumulators (`4`/`8`),
/// halves `s_red` SMEM (`4`/`8 KiB`), halves tree-reduces, and matches `lm_head`'s exact `1,688 GB/s` profile
/// while remaining strict `0-ULP` bit-identical to `fast22 sk8_swiglu`.
fn emit_sk8_swiglu_bn8_packed(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 8 { 3 } else { 4 };
    let tile_red_bytes = 8 * 512;
    let tile_red_shift = 12;
    let s_red_bytes = tiles * tile_red_bytes;
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb, .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<14>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %xsfa, %xsfb;\n\
         \x20   .reg .b32  %vw<8>, %vx<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<32>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %ft0, %ft1, %fs2g, %fs2u;\n\
         \x20   ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu]; ld.param.u64 %rd21, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd_x8, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   or.pred %p11, %p6, %p7; and.pred %p11, %p11, %p9;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r13;\n\
         \x20   add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
         \x20   selp.u64 %rd6, %rd6, %rd23, %p6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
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
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.L2::256B.v4.u32 {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd22, %rd10;\n\
         \x20   @%p9  ld.global.nc.L2::256B.v4.u32 {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;\n\
         \x20   mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
         \x20   mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n\
         \x20   @%pr0 ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
         \x20   @%psb0 ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
    );
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
    out.push_str(
        "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%b0_0, %b1_0}, {%c0, %c1, %c2, %c3}, %sfa0, {0, 0}, %xsfa, {0, 0};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%b0_1, %b1_1}, {%c0, %c1, %c2, %c3}, %sfa1, {0, 0}, %xsfb, {0, 0};\n",
    );
    for t in 1..tiles {
        let b = t * 4;
        out.push_str(
            "    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                 mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
                 mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n",
        );
        let _ = writeln!(
            out,
            "    @%pr{t} ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsfa, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsfb, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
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
    emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fs2g; mul.rn.f32 %c1, %c1, %fs2g;\n\
         \x20   mul.rn.f32 %c2, %c2, %fs2u; mul.rn.f32 %c3, %c3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %c0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %c0, %c0, %ft0; mul.rn.f32 %c0, %c0, %c2;\n\
         \x20   mul.rn.f32 %ft1, %c1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %c1, %c1, %ft1; mul.rn.f32 %c1, %c1, %c3;\n\
         \x20   shl.b32 %r24, %r1, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9 st.global.f32 [%rd19], %c0;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9 st.global.f32 [%rd19], %c1;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n\
         }}\n"
    );
}

/// Wave 2 (`w2-r21`, R21.2): Blackwell-only (`sm_120a`/`sm_121a`) `BN=16` 2-Warp-Group Packed Gate+Up
/// `SK=8` SwiGLU with Fused `NVFP4-g16` `qout` (`bm` in `{8, 16}`, `Grid = (I/16, ceil(M/BM), 1)`, `Block = 512`).
/// Two 8-warp groups (`wg=0` for `col..col+7`, `wg=1` for `col+8..col+15`) each run the lean packed
/// `Gate+Up` `m16n8k64` MMA (`4`/`8` accs, `ld.global.nc`), exchange `wg=1`'s `8` SwiGLU values through
/// `256`/`512` B `s_q` across `bar.sync 0`, and fuse `emit_swiglu_row_quant_g16` directly in `wg=0` —
/// eliminating all `64` separate `f_qb` launches and all `d_out` DRAM writes while remaining strict `0-ULP`
/// bit-identical to `fast22 sk8_swiglu` on BOTH `d_out` and fused `(d_out_xq, d_out_xs)`.
fn emit_sk8_swiglu_bn16_2wg_packed(out: &mut String, sym: &str, lbl: &str, bm: usize) {
    let tiles = bm / 8;
    let m_shift = bm.trailing_zeros() as usize;
    let tile_red_bytes = 8 * 512;
    let wg_red_bytes = tiles * tile_red_bytes;
    let s_red_bytes = 2 * wg_red_bytes;
    let s_q_bytes = tiles * 256;
    let acc_count = tiles * 4;

    let _ = writeln!(
        out,
        ".visible .entry {sym}(\n\
         \x20   .param .u64 p_xb, .param .u64 p_xs,\n\
         \x20   .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out, .param .u64 p_out_xq, .param .u64 p_out_xs,\n\
         \x20   .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .shared .align 16 .b8 s_q[{s_q_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %p_oxq, %p_r30, %p_nz, %pq, %p_wg1, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b16  %he0, %hs0, %hs1;\n\
         \x20   .reg .b32  %hf0;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %xsfa, %xsfb;\n\
         \x20   .reg .b32  %vw<8>, %vx<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>, %rw, %rwg, %qn0, %qn1, %qnt, %rsb;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8, %rd_oxq, %rd_oxs;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fx<8>, %ft0, %ft1, %fs2g, %fs2u;\n\
         \x20   .reg .f32  %fmax, %ftq, %fa, %fsc, %fsq, %finv, %fzero;\n\
         \x20   ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_wgs]; ld.param.f32 %fs2g, [p_s2g];\n\
         \x20   ld.param.u64 %rd20, [p_wu]; ld.param.u64 %rd21, [p_wus]; ld.param.f32 %fs2u, [p_s2u];\n\
         \x20   ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd_oxq, [p_out_xq]; ld.param.u64 %rd_oxs, [p_out_xs];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
         \x20   setp.ne.u64 %p_oxq, %rd_oxq, 0;\n\
         \x20   mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %rwg, %r1, 3; and.b32 %rw, %r1, 7;\n\
         \x20   setp.ne.u32 %p_wg1, %rwg, 0;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   setp.eq.u32 %p_r30, %r3, 0;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   shl.b32 %r28, %rwg, 3; add.u32 %r7, %r5, %r28; add.u32 %r7, %r7, %r3;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r14; cvt.u64.u32 %rd13, %r9; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   add.u64 %rd5, %rd2, %rd12; add.u64 %rd22, %rd20, %rd12;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd_x8, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
         \x20   setp.eq.u32 %p6, %r4, 0; setp.eq.u32 %p7, %r4, 1;\n\
         \x20   or.pred %p11, %p6, %p7; and.pred %p11, %p11, %p9;\n\
         \x20   mul.wide.u32 %rd12, %r7, %r13;\n\
         \x20   add.u64 %rd6, %rd3, %rd12; add.u64 %rd23, %rd21, %rd12;\n\
         \x20   selp.u64 %rd6, %rd6, %rd23, %p6;\n\
         \x20   add.u32 %r17, %r6, %r3;\n\
         \x20   mul.wide.u32 %rd7, %r17, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
         \x20   mul.wide.u32 %rd9, %r17, %r13; add.u64 %rd9, %rd1, %rd9;"
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %pr0, %r3, %r19; and.pred %psb0, %p6, %pr0;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %rw;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  ld.global.nc.L2::256B.v4.u32 {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd22, %rd10;\n\
         \x20   @%p9  ld.global.nc.L2::256B.v4.u32 {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;\n\
         \x20   mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
         \x20   mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n\
         \x20   @%pr0 ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
         \x20   @%psb0 ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
    );
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
    out.push_str(
        "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%b0_0, %b1_0}, {%c0, %c1, %c2, %c3}, %sfa0, {0, 0}, %xsfa, {0, 0};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%b0_1, %b1_1}, {%c0, %c1, %c2, %c3}, %sfa1, {0, 0}, %xsfb, {0, 0};\n",
    );
    for t in 1..tiles {
        let b = t * 4;
        out.push_str(
            "    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                 mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
                 mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n",
        );
        let _ = writeln!(
            out,
            "    @%pr{t} ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsfa, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsfb, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, 8;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd17, s_red;\n\
         \x20   mul.lo.u32 %r22, %rwg, {wg_red_bytes};\n\
         \x20   shl.b32 %r29, %rw, 9; add.u32 %r22, %r22, %r29;\n\
         \x20   shl.b32 %r23, %r2, 4; add.u32 %r22, %r22, %r23;\n\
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
         \x20   setp.ge.u32 %p2, %rw, {tiles}; @%p2 bra L_{lbl}_SYNCQ;\n\
         \x20   mul.lo.u32 %r22, %rwg, {wg_red_bytes};\n\
         \x20   shl.b32 %r29, %rw, 12; add.u32 %r22, %r22, %r29; add.u32 %r22, %r22, %r23;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;"
    );
    emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %c0, %c0, %fs2g; mul.rn.f32 %c1, %c1, %fs2g;\n\
         \x20   mul.rn.f32 %c2, %c2, %fs2u; mul.rn.f32 %c3, %c3, %fs2u;\n\
         \x20   mul.rn.f32 %ft0, %c0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %c0, %c0, %ft0; mul.rn.f32 %c0, %c0, %c2;\n\
         \x20   mul.rn.f32 %ft1, %c1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %c1, %c1, %ft1; mul.rn.f32 %c1, %c1, %c3;\n\
         \x20   @%p_oxq bra L_{lbl}_STAGE_Q;\n\
         \x20   shl.b32 %r24, %rw, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; @!%p3 bra L_{lbl}_SYNCQ;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9 st.global.f32 [%rd19], %c0;\n\
         \x20   add.u32 %r24, %r24, 1;\n\
         \x20   setp.lt.u32 %p4, %r24, %r19; @!%p4 bra L_{lbl}_SYNCQ;\n\
         \x20   add.u32 %r25, %r6, %r24;\n\
         \x20   mul.wide.u32 %rd19, %r25, %r11; cvt.u64.u32 %rd18, %r7; add.u64 %rd19, %rd19, %rd18;\n\
         \x20   shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;\n\
         \x20   @%p9 st.global.f32 [%rd19], %c1;\n\
         \x20   bra L_{lbl}_SYNCQ;\n\
         L_{lbl}_STAGE_Q:\n\
         \x20   @!%p_wg1 bra L_{lbl}_SYNCQ;\n\
         \x20   mov.u64 %rd17, s_q;\n\
         \x20   shl.b32 %r22, %rw, 8; shl.b32 %r29, %r2, 3; add.u32 %r22, %r22, %r29;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;\n\
         \x20   st.shared.v2.f32 [%rd18], {{%c0, %c1}};\n\
         L_{lbl}_SYNCQ:\n\
         \x20   bar.sync 0;\n\
         \x20   @!%p_oxq bra L_{lbl}_EXIT;\n\
         \x20   @%p_wg1 bra L_{lbl}_EXIT;\n\
         \x20   @%p2 bra L_{lbl}_EXIT;\n\
         \x20   mov.u64 %rd17, s_q;\n\
         \x20   shl.b32 %r22, %rw, 8; shl.b32 %r29, %r2, 3; add.u32 %r22, %r22, %r29;\n\
         \x20   cvt.u64.u32 %rd18, %r22; add.u64 %rd18, %rd17, %rd18;\n\
         \x20   ld.shared.v2.f32 {{%c2, %c3}}, [%rd18];\n\
         \x20   shl.b32 %r24, %rw, 3; shl.b32 %r25, %r4, 1; add.u32 %r24, %r24, %r25;\n\
         \x20   setp.lt.u32 %p3, %r24, %r19; add.u32 %r25, %r6, %r24;\n\
         \x20   setp.eq.u32 %p13, %r3, 0; and.pred %p_r30, %p13, %p3;"
    );
    emit_swiglu_row_quant_g16(out, "%c0", "%c2", "%r25");
    let _ = writeln!(
        out,
        "    add.u32 %r24, %r24, 1; setp.lt.u32 %p4, %r24, %r19; add.u32 %r25, %r6, %r24;\n\
         \x20   and.pred %p_r30, %p13, %p4;"
    );
    emit_swiglu_row_quant_g16(out, "%c1", "%c3", "%r25");
    let _ = writeln!(out, "L_{lbl}_EXIT:\n    ret;\n}}\n");
}

/// Wave 2 (`w2-r18`, R18.3): Low-register streaming (`ld.global.cs`) `SK={8,16}` single-matrix / multi3 MXF4 decode.
/// Uses single `%vx<4>` X register bank across `BM=16` tiles (eliminates `BM=16` spills!) + batched `ld.global.cs` W loads.
/// Strict `0-ULP` bit-identical to `fast22 sk8_dec` / `fast23 sk16_dec` / `fast22 sk8_multi3`.
fn emit_sk_dec_or_multi3_cs_bn16(out: &mut String, sym: &str, lbl: &str, bm: usize, sk: usize, is_multi3: bool) {
    let tiles = bm / 8;
    let m_shift = bm.trailing_zeros() as usize;
    let tile_red_bytes = sk * 512;
    let tile_red_shift = match sk {
        16 => 13,
        8 => 12,
        _ => 11,
    };
    let s_red_bytes = tiles * tile_red_bytes;
    let acc_count = tiles * 4;

    let _ = writeln!(out, ".visible .entry {sym}(");
    if is_multi3 {
        out.push_str(
            "    .param .u64 p_xb, .param .u64 p_xs,\n\
                 .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
                 .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
                 .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
                 .param .u32 p_M, .param .u32 p_K\n",
        );
    } else {
        out.push_str(
            "    .param .u64 p_xb, .param .u64 p_xs,\n\
                 .param .u64 p_w, .param .u64 p_ws, .param .f32 p_scale2,\n\
                 .param .u64 p_out, .param .u64 p_accum_scale,\n\
                 .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n",
        );
    }
    let _ = writeln!(
        out,
        ")\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_red[{s_red_bytes}];\n\
         \x20   .reg .pred %p<16>, %p_odd, %p_hi, %pr<{tiles}>, %psb<{tiles}>;\n\
         \x20   .reg .b32  %a0_0, %a1_0, %a2_0, %a3_0, %a0_1, %a1_1, %a2_1, %a3_1, %sfa0, %sfa1;\n\
         \x20   .reg .b32  %b0_0, %b1_0, %b0_1, %b1_1, %xsfa, %xsfb;\n\
         \x20   .reg .b32  %vw<8>, %vx<4>, %qt<2>, %qa<4>;\n\
         \x20   .reg .u32  %r<36>;\n\
         \x20   .reg .u64  %rd<28>, %rd_x8, %rd_xs8;\n\
         \x20   .reg .f32  %c<{acc_count}>, %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];"
    );
    if is_multi3 {
        let _ = writeln!(
            out,
            "    mov.u64 %rd20, 0;\n\
             \x20   ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             \x20   mov.u32 %r32, %ctaid.x;\n\
             \x20   setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_{lbl}_SEL0;\n\
             \x20   sub.u32 %r32, %r32, %r30;\n\
             \x20   setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_{lbl}_SEL1;\n\
             \x20   sub.u32 %r32, %r32, %r31;\n\
             \x20   ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.f32 %fsc2, [p_sc2];\n\
             \x20   ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2]; bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL0:\n\
             \x20   ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.f32 %fsc2, [p_sc0];\n\
             \x20   ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0]; bra L_{lbl}_SELD;\n\
             L_{lbl}_SEL1:\n\
             \x20   ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.f32 %fsc2, [p_sc1];\n\
             \x20   ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             L_{lbl}_SELD:\n\
             \x20   shl.b32 %r5, %r32, 4;"
        );
    } else {
        out.push_str(
            "    ld.param.u64 %rd2, [p_w]; ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
                 ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd20, [p_accum_scale]; ld.param.u32 %r11, [p_N];\n\
                 mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n",
        );
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   and.b32 %r26, %r4, 1; setp.ne.u32 %p_odd, %r26, 0;\n\
         \x20   and.b32 %r26, %r4, 2; setp.ne.u32 %p_hi, %r26, 0;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r19, %r10, %r6; min.u32 %r19, %r19, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; mov.u64 %rd_x8, %rd16;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r27, %r13, 3; cvt.u64.u32 %rd_xs8, %r27;\n\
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
            let _ = writeln!(out, "    add.u32 %r26, %r3, {off}; setp.lt.u32 %pr{t}, %r26, %r19; and.pred %psb{t}, %p6, %pr{t};");
        }
    }
    out.push_str("    shr.u32 %r15, %r12, 7;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    let w_ld = if bm <= 16 || bm == 64 {
        "ld.global.cs.L2::256B.v4.u32"
    } else {
        "ld.global.nc.L2::256B.v4.u32"
    };
    let _ = writeln!(
        out,
        "    mov.u32 %r18, %r1;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r18, %r15; @%p1 bra L_{lbl}_RED;\n\
         \x20   shl.b32 %r20, %r18, 6; cvt.u64.u32 %rd10, %r20;\n\
         \x20   shl.b32 %r21, %r18, 3; cvt.u64.u32 %rd11, %r21;\n\
         \x20   mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;\n\
         \x20   mov.b32 %vw4, 0; mov.b32 %vw5, 0; mov.b32 %vw6, 0; mov.b32 %vw7, 0;\n\
         \x20   mov.b32 %sfa0, 0; mov.b32 %sfa1, 0;\n\
         \x20   add.u64 %rd12, %rd5, %rd10;\n\
         \x20   @%p9  {w_ld} {{%vw0, %vw1, %vw2, %vw3}}, [%rd12];\n\
         \x20   add.u64 %rd12, %rd12, %rd16;\n\
         \x20   @%p10 {w_ld} {{%vw4, %vw5, %vw6, %vw7}}, [%rd12];\n\
         \x20   add.u64 %rd14, %rd6, %rd11;\n\
         \x20   @%p11 ld.global.nc.v2.u32 {{%sfa0, %sfa1}}, [%rd14];\n\
         \x20   add.u64 %rd13, %rd7, %rd10; add.u64 %rd15, %rd9, %rd11;\n\
         \x20   mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
         \x20   mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n\
         \x20   @%pr0 ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
         \x20   @%psb0 ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
    );
    emit_quad_transpose_4x4(out, "%vw0", "%vw1", "%vw2", "%vw3", "%a0_0", "%a2_0", "%a0_1", "%a2_1");
    emit_quad_transpose_4x4(out, "%vw4", "%vw5", "%vw6", "%vw7", "%a1_0", "%a3_0", "%a1_1", "%a3_1");
    emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
    out.push_str(
        "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_0, %a1_0, %a2_0, %a3_0}, {%b0_0, %b1_0}, {%c0, %c1, %c2, %c3}, %sfa0, {0, 0}, %xsfa, {0, 0};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {%c0, %c1, %c2, %c3}, {%a0_1, %a1_1, %a2_1, %a3_1}, {%b0_1, %b1_1}, {%c0, %c1, %c2, %c3}, %sfa1, {0, 0}, %xsfb, {0, 0};\n",
    );
    for t in 1..tiles {
        let b = t * 4;
        out.push_str(
            "    add.u64 %rd13, %rd13, %rd_x8; add.u64 %rd15, %rd15, %rd_xs8;\n\
                 mov.b32 %vx0, 0; mov.b32 %vx1, 0; mov.b32 %vx2, 0; mov.b32 %vx3, 0;\n\
                 mov.b32 %xsfa, 0; mov.b32 %xsfb, 0;\n",
        );
        let _ = writeln!(
            out,
            "    @%pr{t} ld.global.nc.v4.u32 {{%vx0, %vx1, %vx2, %vx3}}, [%rd13];\n\
             \x20   @%psb{t} ld.global.nc.v2.u32 {{%xsfa, %xsfb}}, [%rd15];"
        );
        emit_quad_transpose_4x4(out, "%vx0", "%vx1", "%vx2", "%vx3", "%b0_0", "%b1_0", "%b0_1", "%b1_1");
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_0, %a1_0, %a2_0, %a3_0}}, {{%b0_0, %b1_0}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa0, {{0, 0}}, %xsfa, {{0, 0}};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, {{%a0_1, %a1_1, %a2_1, %a3_1}}, {{%b0_1, %b1_1}}, {{%c{b0}, %c{b1}, %c{b2}, %c{b3}}}, %sfa1, {{0, 0}}, %xsfb, {{0, 0}};",
            b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
        );
    }
    let _ = writeln!(
        out,
        "    add.u32 %r18, %r18, {sk};\n\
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
    if sk == 16 {
        emit_sk16_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    } else if sk == 8 {
        emit_sk8_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    } else {
        emit_sk4_tree_reduce(out, "%rd18", "%c0", "%c1", "%c2", "%c3");
    }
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

fn emit_w2_inc_mod3(out: &mut String, reg: &str, tmp: &str, pred: &str) {
    let _ = writeln!(
        out,
        "    add.u32 {tmp}, {reg}, 1; setp.eq.u32 {pred}, {tmp}, 3; selp.u32 {reg}, 0, {tmp}, {pred};"
    );
}

fn emit_w2_quant_e2m1_nib(out: &mut String, f_in: &str, q_out: &str) {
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

fn emit_w2_prefill_swiglu_row_qout(out: &mut String, v_lo: &str, v_hi: &str, row_reg: &str, p_valid: &str, lbl: &str) {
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
    emit_w2_quant_e2m1_nib(out, v_lo, "%q0");
    emit_w2_quant_e2m1_nib(out, v_hi, "%q2");
    let _ = writeln!(
        out,
        "    shfl.sync.down.b32 %qt0, %q0,  4, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0,  4; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2,  4, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2,  4; or.b32 %q2, %q2, %qt2;\n\
         \x20   shfl.sync.down.b32 %qt0, %q0,  8, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0,  8; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2,  8, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2,  8; or.b32 %q2, %q2, %qt2;\n\
         \x20   shfl.sync.down.b32 %qt0, %q0, 16, 0x1f, 0xffffffff; shl.b32 %qt0, %qt0, 16; or.b32 %q0, %q0, %qt0;\n\
         \x20   shfl.sync.down.b32 %qt2, %q2, 16, 0x1f, 0xffffffff; shl.b32 %qt2, %qt2, 16; or.b32 %q2, %q2, %qt2;\n\
         \x20   and.pred %p_wrow, %p_r30, {p_valid};\n\
         \x20   @!%p_wrow bra L_W2QO_{lbl};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_ihalf;\n\
         \x20   cvt.u64.u32 %rd15, %r_nghalf; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxq, %rd14;\n\
         \x20   st.global.v2.u32 [%rd14], {{%q0, %q2}};\n\
         \x20   mul.wide.u32 %rd14, {row_reg}, %r_is;\n\
         \x20   cvt.u64.u32 %rd15, %r_ngs; add.u64 %rd14, %rd14, %rd15; add.u64 %rd14, %rd_oxs, %rd14;\n\
         \x20   cvt.u32.u16 %qt0, %he0;\n\
         \x20   st.global.u8 [%rd14], %qt0;\n\
         L_W2QO_{lbl}:"
    );
}

fn emit_w2_dense64n64m_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 12;\n\
         \x20   add.u64 %rd14, %rd6, %rd12; add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36], [%rd14], 16, %r_szw;\n\
         \x20   add.u64 %rd14, %rd7, %rd12; add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36], [%rd14], 16, %r_szx;\n\
         \x20   shl.b32 %r35, {stg_reg}, 9;\n\
         \x20   add.u64 %rd14, %rd8, %rd13; add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   add.u64 %rd14, %rd9, %rd13; add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// `sm120_w2_mxf4_prefill_64n64m_k128_3s_ldm_u32_f32` (w2-r24 R24.3, 0-ULP == fast27 128x128/128n64m)
/// 64N x 64M x 128K 3-stage static-SMEM (27,648 B), 4x CTAs for narrow N=256/512 on 170-SM RTX 5090!
fn emit_prefill_dense64n64m_3s_ldm_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_mxf4_prefill_64n64m_k128_3s_ldm_u32_f32 (w2-r24 R24.3, 27 KiB SMEM)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_prefill_64n64m_k128_3s_ldm_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8  s_w[12288];\n\
             .shared .align 64 .b8  s_x[12288];\n\
             .shared .align 16 .u32 s_ws[384];\n\
             .shared .align 16 .u32 s_xs[384];\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<4>, %b<2>, %sfa0, %sfb;\n\
             .reg .u32  %r<46>, %r_szw, %r_szx, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_lw0, %r_lw1, %r_lx0, %r_lx1, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<16>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 6;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p_tws, %r0, 64;\n\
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
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2MP64_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_dense64n64m_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2MP64_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_w2_dense64n64m_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_W2MP64_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2MP64_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_W2MP64_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_W2MP64_COMP;\n",
    );
    emit_w2_dense64n64m_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_W2MP64_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 12;\n\
         \x20   shl.b32 %r35, %r_sc,  9; add.u32 %r_sws_cur, %r_sws_rd, %r35; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 { ("%r_lw0", "%r_lx0") } else { ("%r_lw1", "%r_lx1") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r43; add.u32 %r_b0, {lx}, %r43;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];"
        );
        for bm in 0..4usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c0 = bm * 4;
            let _ = writeln!(
                out,
                "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0 + {off_b}];\n\
                 \x20   ld.shared.b32 %sfb, [%r_sxs_cur + {off_s}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};",
                c0, c0 + 1, c0 + 2, c0 + 3, c0, c0 + 1, c0 + 2, c0 + 3
            );
        }
    }
    emit_w2_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_w2_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_W2MP64_LOOP;\n\
         L_W2MP64_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
         \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let lbl = format!("W2MP64E_{bm}");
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
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_w2_dense32n16m_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 11;\n\
         \x20   add.u64 %rd14, %rd6, %rd12; add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36], [%rd14], 16, %r_szw;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd14, %rd7, %rd12; add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   @%p_tx cp.async.cg.shared.global.L2::256B [%r36], [%rd14], 16, %r_szx;\n\
         \x20   shl.b32 %r35, {stg_reg}, 8;\n\
         \x20   add.u64 %rd14, %rd8, %rd13; add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   shl.b32 %r35, {stg_reg}, 7;\n\
         \x20   add.u64 %rd14, %rd9, %rd13; add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_txs cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// `sm120_w2_mxf4_prefill_32n16m_k128_3s_ldm_u32_f32` (w2-r29 R29.3a, Lean-verified strict 0-ULP == 64n64m)
/// 32N x 16M x 128K, 128 threads (4 warps), 10,368 B static SMEM (8 CTAs/SM).
/// Saturates all 170 SMs on RTX 5090 at narrow N=256, M=512 (256 CTAs >= 170) enabling L2-resident HC MSUB=512!
fn emit_prefill_dense32n16m_3s_ldm_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_mxf4_prefill_32n16m_k128_3s_ldm_u32_f32 (w2-r29 R29.3a, 10.1 KiB SMEM)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_prefill_32n16m_k128_3s_ldm_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 64 .b8  s_w[6144];\n\
             .shared .align 64 .b8  s_x[3072];\n\
             .shared .align 16 .u32 s_ws[192];\n\
             .shared .align 16 .u32 s_xs[96];\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tx, %p_tws, %p_txs;\n\
             .reg .b32  %a<4>, %b<2>, %sfa0, %sfb;\n\
             .reg .u32  %r<46>, %r_szw, %r_szx, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_lw0, %r_lw1, %r_lx0, %r_lx1, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<4>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 5;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 3;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             setp.lt.u32 %p_tx,  %r0, 64;\n\
             setp.lt.u32 %p_tws, %r0, 32;\n\
             setp.lt.u32 %p_txs, %r0, 16;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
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
             add.u32 %r_sws_rd, %r26, %r31;\n\
             mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;\n\
             setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2MP32_EPI;\n\
             mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_dense32n16m_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2MP32_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_w2_dense32n16m_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_W2MP32_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2MP32_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_W2MP32_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_W2MP32_COMP;\n",
    );
    emit_w2_dense32n16m_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_W2MP32_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 11;\n\
         \x20   shl.b32 %r44, %r_sc, 10;\n\
         \x20   shl.b32 %r35, %r_sc, 8; add.u32 %r_sws_cur, %r_sws_rd, %r35;\n\
         \x20   shl.b32 %r35, %r_sc, 7; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 { ("%r_lw0", "%r_lx0") } else { ("%r_lw1", "%r_lx1") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r43; add.u32 %r_b0, {lx}, %r44;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ld.shared.b32 %sfa0, [%r_sws_cur + {kb_s}];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%b0, %b1}}, [%r_b0];\n\
             \x20   ld.shared.b32 %sfb, [%r_sxs_cur + {kb_s}];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%c0, %c1, %c2, %c3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%c0, %c1, %c2, %c3}}, %sfa0, {{0, 0}}, %sfb, {{0, 0}};"
        );
    }
    emit_w2_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_w2_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_W2MP32_LOOP;\n\
         L_W2MP32_EPI:\n\
         \x20   add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
         \x20   add.u32 %r29, %r28, 8; setp.lt.u32 %p4, %r28, %r11; setp.lt.u32 %p5, %r29, %r11;\n\
         \x20   mul.rn.f32 %c0, %c0, %fsc2; mul.rn.f32 %c1, %c1, %fsc2;\n\
         \x20   mul.rn.f32 %c2, %c2, %fsc2; mul.rn.f32 %c3, %c3, %fsc2;\n\
         \x20   shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r6; add.u32 %r30, %r30, %r8;\n\
         \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_W2MP32E_R1;\n\
         \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
         \x20   @!%p_acc bra L_W2MP32E_S0;\n\
         \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
         \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c0, %c0, %fa_sc, %f_old;\n\
         \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c2, %c2, %fa_sc, %f_old;\n\
         L_W2MP32E_S0:\n\
         \x20   @%p4 st.global.f32 [%rd12 +  0], %c0; @%p5 st.global.f32 [%rd12 + 32], %c2;\n\
         L_W2MP32E_R1:\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_W2MP32E_DN;\n\
         \x20   mul.wide.u32 %rd12, %r30, %r11; cvt.u64.u32 %rd13, %r28; add.u64 %rd12, %rd12, %rd13;\n\
         \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;\n\
         \x20   @!%p_acc bra L_W2MP32E_S1;\n\
         \x20   cvt.u64.u32 %rd14, %r30; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd5, %rd14; ld.global.nc.f32 %fa_sc, [%rd14];\n\
         \x20   @%p4 ld.global.f32 %f_old, [%rd12 +  0]; @%p4 fma.rn.f32 %c1, %c1, %fa_sc, %f_old;\n\
         \x20   @%p5 ld.global.f32 %f_old, [%rd12 + 32]; @%p5 fma.rn.f32 %c3, %c3, %fa_sc, %f_old;\n\
         L_W2MP32E_S1:\n\
         \x20   @%p4 st.global.f32 [%rd12 +  0], %c1; @%p5 st.global.f32 [%rd12 + 32], %c3;\n\
         L_W2MP32E_DN:\n\
         \x20   ret;\n}\n\n",
    );
}

fn emit_w2_dense128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r33, {kb_reg}, 6; cvt.u64.u32 %rd12, %r33;\n\
         \x20   shl.b32 %r34, {kb_reg}, 3; cvt.u64.u32 %rd13, %r34;\n\
         \x20   shl.b32 %r35, {stg_reg}, 13;\n\
         \x20   add.u64 %rd14, %rd6, %rd12;  add.u32 %r36, %r_sw_st, %r35;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36 +    0], [%rd14], 16, %r_szw0;\n\
         \x20   add.u64 %rd14, %rd10, %rd12;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36 + 4096], [%rd14], 16, %r_szw1;\n\
         \x20   add.u64 %rd14, %rd7, %rd12;  add.u32 %r36, %r_sx_st, %r35;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36 +    0], [%rd14], 16, %r_szx0;\n\
         \x20   add.u64 %rd14, %rd11, %rd12;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%r36 + 4096], [%rd14], 16, %r_szx1;\n\
         \x20   shl.b32 %r35, {stg_reg}, 10;\n\
         \x20   add.u64 %rd14, %rd8, %rd13;  add.u32 %r36, %r_sws_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szws;\n\
         \x20   add.u64 %rd14, %rd9, %rd13;  add.u32 %r36, %r_sxs_st, %r35;\n\
         \x20   @%p_tws cp.async.ca.shared.global [%r36], [%rd14], 8, %r_szxs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// `sm120_w2_mxf4_prefill_128x128_k128_3s_ldm_u32_f32` (w2-r24 R24.3, 0-ULP == fast27 + L2::256B, 54 KiB dyn SMEM)
fn emit_prefill_dense128x128_3s_ldm_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_mxf4_prefill_128x128_k128_3s_ldm_u32_f32 (w2-r24 R24.3, L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_prefill_128x128_k128_3s_ldm_u32_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .f32 p_scale2,\n\
             .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<10>, %p_acc, %p_t0, %p_tws;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb;\n\
             .reg .u32  %r<46>, %r_szw0, %r_szw1, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_sw_st, %r_sx_st, %r_sws_st, %r_sxs_st, %r_sws_rd, %r_sxs_rd;\n\
             .reg .u32  %r_lw0, %r_lw1, %r_lx0, %r_lx1, %r_a0, %r_b0, %r_sws_cur, %r_sxs_cur;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %c<64>, %fsc2, %fa_sc, %f_old;\n\
             ld.param.u64 %rd0, [p_xb]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0; setp.ne.u64 %p_acc, %rd5, 0;\n\
             mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 6;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             sub.u32 %r37, %r11, 1; sub.u32 %r38, %r10, 1;\n\
             shr.u32 %r16, %r0, 2; and.b32 %r17, %r0, 3; shl.b32 %r39, %r17, 4;\n\
             cvt.u64.u32 %rd15, %r39;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw0, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd6, %r18, %r13; add.u64 %rd6, %rd6, %rd15; add.u64 %rd6, %rd2, %rd6;\n\
             add.u32 %r18, %r5, %r16; add.u32 %r18, %r18, 64; setp.lt.u32 %p0, %r18, %r11; selp.u32 %r_szw1, 16, 0, %p0; min.u32 %r18, %r18, %r37;\n\
             mul.wide.u32 %rd10, %r18, %r13; add.u64 %rd10, %rd10, %rd15; add.u64 %rd10, %rd2, %rd10;\n\
             add.u32 %r19, %r6, %r16; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx0, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd7, %r19, %r13; add.u64 %rd7, %rd7, %rd15; add.u64 %rd7, %rd0, %rd7;\n\
             add.u32 %r19, %r6, %r16; add.u32 %r19, %r19, 64; setp.lt.u32 %p0, %r19, %r10; selp.u32 %r_szx1, 16, 0, %p0; min.u32 %r19, %r19, %r38;\n\
             mul.wide.u32 %rd11, %r19, %r13; add.u64 %rd11, %rd11, %rd15; add.u64 %rd11, %rd0, %rd11;\n\
             setp.lt.u32 %p_tws, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p0, %r20, %r11; selp.u32 %r_szws, 8, 0, %p0; min.u32 %r20, %r20, %r37;\n\
             mul.wide.u32 %rd8, %r20, %r14; add.u64 %rd8, %rd3, %rd8;\n\
             add.u32 %r21, %r6, %r0; setp.lt.u32 %p0, %r21, %r10; selp.u32 %r_szxs, 8, 0, %p0; min.u32 %r21, %r21, %r38;\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n\
             shr.u32 %r39, %r16, 1; and.b32 %r39, %r39, 3; xor.b32 %r39, %r17, %r39;\n\
             shl.b32 %r22, %r16, 6; shl.b32 %r39, %r39, 4; add.u32 %r22, %r22, %r39;\n\
             mov.u32 %r23, s_dyn; add.u32 %r_sw_st, %r23, %r22;\n\
             add.u32 %r24, %r23, 24576; add.u32 %r_sx_st, %r24, %r22;\n\
             shl.b32 %r25, %r0, 3;\n\
             add.u32 %r26, %r23, 49152; add.u32 %r_sws_st, %r26, %r25;\n\
             add.u32 %r27, %r23, 52224; add.u32 %r_sxs_st, %r27, %r25;\n\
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
    for i in 0..64 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2MP128_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_dense128_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2MP128_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_w2_dense128_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_W2MP128_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2MP128_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_W2MP128_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_W2MP128_COMP;\n",
    );
    emit_w2_dense128_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_W2MP128_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 13;\n\
         \x20   shl.b32 %r35, %r_sc, 10; add.u32 %r_sws_cur, %r_sws_rd, %r35; add.u32 %r_sxs_cur, %r_sxs_rd, %r35;\n",
    );
    for ksub in 0..2usize {
        let (lw, lx) = if ksub == 0 { ("%r_lw0", "%r_lx0") } else { ("%r_lw1", "%r_lx1") };
        let kb_s = ksub * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r_a0, {lw}, %r43; add.u32 %r_b0, {lx}, %r43;\n\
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
    }
    emit_w2_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_w2_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_W2MP128_LOOP;\n\
         L_W2MP128_EPI:\n",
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
            let lbl = format!("W2MP128E_{an}_{bm}");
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
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_w2_swiglu128_cp_async(out: &mut String, kt_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %r35, {kt_reg}, 6; cvt.u64.u32 %rd14, %r35;\n\
         \x20   shl.b32 %r36, {kt_reg}, 3; cvt.u64.u32 %rd15, %r36;\n\
         \x20   shl.b32 %r33, {stg_reg}, 13;\n\
         \x20   add.u32 %r34, %r_sx_st, %r33;\n\
         \x20   add.u64 %rd16, %rd7,  %rd14; cp.async.cg.shared.global.L2::256B [%r34 +    0], [%rd16], 16, %r_szx0;\n\
         \x20   add.u64 %rd16, %rd13, %rd14; cp.async.cg.shared.global.L2::256B [%r34 + 4096], [%rd16], 16, %r_szx1;\n\
         \x20   shl.b32 %r33, {stg_reg}, 12;\n\
         \x20   add.u32 %r34, %r_swg_st, %r33; add.u64 %rd16, %rd8, %rd14; cp.async.cg.shared.global.L2::256B [%r34], [%rd16], 16, %r_szw;\n\
         \x20   add.u32 %r34, %r_swu_st, %r33; add.u64 %rd16, %rd9, %rd14; cp.async.cg.shared.global.L2::256B [%r34], [%rd16], 16, %r_szw;\n\
         \x20   shl.b32 %r33, {stg_reg}, 10;\n\
         \x20   add.u32 %r34, %r_sxs_st, %r33; add.u64 %rd16, %rd10, %rd15; @%p_txs cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szxs;\n\
         \x20   shl.b32 %r33, {stg_reg}, 9;\n\
         \x20   add.u32 %r34, %r_swgs_st, %r33; add.u64 %rd16, %rd11, %rd15; @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   add.u32 %r34, %r_swus_st, %r33; add.u64 %rd16, %rd12, %rd15; @%p_tws cp.async.ca.shared.global [%r34], [%rd16], 8, %r_szws;\n\
         \x20   cp.async.commit_group;"
    );
}

/// `sm120_w2_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32` (w2-r24 R24.3, 0-ULP == fast27 + L2::256B, 54 KiB dyn SMEM)
fn emit_prefill_swiglu128_3s_ldm_qout_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32 (w2-r24 R24.3, L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_mxf4_swiglu_gu_64x128_k128_3s_ldm_qout_f32(\n\
             .param .u64 p_xb, .param .u64 p_xs,\n\
             .param .u64 p_wg, .param .u64 p_wgs, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_wus, .param .f32 p_s2u,\n\
             .param .u64 p_oxq, .param .u64 p_oxs, .param .f32 p_boost,\n\
             .param .u32 p_M, .param .u32 p_I, .param .u32 p_K\n\
         )\n\
         {\n\
             .reg .pred %p<10>, %p_t0, %p_tws, %p_txs, %p_r30, %p_wrow, %p_nz, %pq;\n\
             .reg .b16  %he0, %hs0, %hs1;\n\
             .reg .b32  %a<8>, %b<2>, %sfa<2>, %sfb, %hf0;\n\
             .reg .u32  %r<46>, %r_szw, %r_szx0, %r_szx1, %r_szws, %r_szxs, %r_sc, %r_sn;\n\
             .reg .u32  %r_swg_st, %r_swu_st, %r_sx_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32  %r_lwg0, %r_lwg1, %r_lwu0, %r_lwu1, %r_lx0, %r_lx1;\n\
             .reg .u32  %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32  %r_a0, %r_a1, %r_b0, %r_cur_xs, %r_cur_wgs, %r_cur_wus;\n\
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
             setp.lt.u32 %p_tws, %r0, 64; setp.lt.u32 %p_txs, %r0, 128;\n\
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
             mov.u32 %r25, s_dyn; add.u32 %r_sx_st,  %r25, %r22;\n\
             add.u32 %r23, %r25, 24576; add.u32 %r_swg_st, %r23, %r22;\n\
             add.u32 %r24, %r25, 36864; add.u32 %r_swu_st, %r24, %r22;\n\
             shl.b32 %r26, %r0, 3;\n\
             add.u32 %r27, %r25, 49152; add.u32 %r_sxs_st,  %r27, %r26;\n\
             add.u32 %r28, %r25, 52224; add.u32 %r_swgs_st, %r28, %r26;\n\
             add.u32 %r29, %r25, 53760; add.u32 %r_swus_st, %r29, %r26;\n\
             shr.u32 %r30, %r2, 3; and.b32 %r31, %r2, 7;\n\
             and.b32 %r33, %r30, 1; shl.b32 %r33, %r33, 3; or.b32 %r33, %r33, %r31;\n\
             add.u32 %r33, %r7, %r33;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3;\n\
             shr.u32 %r35, %r30, 1; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lwg0, %r23, %r33; add.u32 %r_lwg1, %r23, %r34;\n\
             add.u32 %r_lwu0, %r24, %r33; add.u32 %r_lwu1, %r24, %r34;\n\
             and.b32 %r35, %r30, 1; add.u32 %r33, %r8, %r31;\n\
             shr.u32 %r34, %r33, 1; and.b32 %r34, %r34, 3; xor.b32 %r34, %r35, %r34;\n\
             shl.b32 %r33, %r33, 6; shl.b32 %r34, %r34, 4; add.u32 %r33, %r33, %r34;\n\
             xor.b32 %r34, %r33, 32;\n\
             add.u32 %r_lx0, %r25, %r33; add.u32 %r_lx1, %r25, %r34;\n\
             add.u32 %r30, %r8, %r3; shl.b32 %r31, %r30, 3; add.u32 %r_sxs_rd, %r27, %r31;\n\
             add.u32 %r30, %r7, %r3; add.u32 %r26, %r30, 8; selp.u32 %r31, %r30, %r26, %p_t0; shl.b32 %r31, %r31, 3;\n\
             add.u32 %r_swgs_rd, %r28, %r31; add.u32 %r_swus_rd, %r29, %r31;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    setp.eq.u32 %p0, %r15, 0; @%p0 bra L_W2MSW128_EPI;\n\
         \x20   mov.u32 %r32, 0; mov.u32 %r_sc, 0;\n",
    );
    emit_w2_swiglu128_cp_async(out, "%r32", "%r_sc");
    out.push_str(
        "    setp.le.u32 %p0, %r15, 1; @%p0 bra L_W2MSW128_INIT;\n\
         \x20   mov.u32 %r41, 1; mov.u32 %r42, 1;\n",
    );
    emit_w2_swiglu128_cp_async(out, "%r41", "%r42");
    out.push_str(
        "L_W2MSW128_INIT:\n\
         \x20   mov.u32 %r_sn, 2;\n\
         L_W2MSW128_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r32, %r15; @%p0 bra L_W2MSW128_EPI;\n\
         \x20   add.u32 %r41, %r32, 1; setp.lt.u32 %p0, %r41, %r15;\n\
         \x20   @%p0 cp.async.wait_group 1; @!%p0 cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r41, %r32, 2; setp.ge.u32 %p0, %r41, %r15; @%p0 bra L_W2MSW128_COMP;\n",
    );
    emit_w2_swiglu128_cp_async(out, "%r41", "%r_sn");
    out.push_str(
        "L_W2MSW128_COMP:\n\
         \x20   shl.b32 %r43, %r_sc, 12;\n\
         \x20   shl.b32 %r44, %r_sc, 13;\n\
         \x20   shl.b32 %r35, %r_sc, 10; add.u32 %r_cur_xs, %r_sxs_rd, %r35;\n\
         \x20   shl.b32 %r35, %r_sc,  9; add.u32 %r_cur_wgs, %r_swgs_rd, %r35; add.u32 %r_cur_wus, %r_swus_rd, %r35;\n",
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
            "    add.u32 %r_a0, {lwg}, %r43; add.u32 %r_a1, {lwu}, %r43; add.u32 %r_b0, {lx}, %r44;\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a0, %a1, %a2, %a3}}, [%r_a0];\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%a4, %a5, %a6, %a7}}, [%r_a1];\n\
             \x20   ld.shared.b32 %sfa0, [%r_cur_wgs + {kb_s}];\n\
             \x20   ld.shared.b32 %sfa1, [%r_cur_wus + {kb_s}];"
        );
        for bm in 0..8usize {
            let off_b = bm * 512;
            let off_s = bm * 64 + kb_s;
            let c = bm * 4;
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
    }
    emit_w2_inc_mod3(out, "%r_sc", "%r45", "%p0");
    emit_w2_inc_mod3(out, "%r_sn", "%r45", "%p0");
    out.push_str(
        "    add.u32 %r32, %r32, 1; bra L_W2MSW128_LOOP;\n\
         L_W2MSW128_EPI:\n\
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
        emit_w2_prefill_swiglu_row_qout(out, &format!("%cg{}", c), &format!("%cg{}", c + 2), "%r30", "%p6", &format!("M128_R0_{bm}"));
        let _ = writeln!(
            out,
            "    add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10;"
        );
        emit_w2_prefill_swiglu_row_qout(out, &format!("%cg{}", c + 1), &format!("%cg{}", c + 3), "%r30", "%p7", &format!("M128_R1_{bm}"));
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_w2_fp8_decode_fast_ktree_body(out: &mut String, pfx: &str) {
    out.push_str(
        "    mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r26, %r4, 1;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;\n\
             add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;\n",
    );
    for t in 0..8usize {
        let off = t * 8;
        let _ = writeln!(out, "    add.u32 %r7, %r3, {off}; setp.lt.u32 %pr{t}, %r7, %r34;");
    }
    out.push_str(
        "    shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
             mov.u64 %rd8, s_dyn;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 2;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd0, %rd7;\n\
             cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 3;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r22, %r5, 7;\n\
             mul.wide.u32 %rd6, %r22, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             mul.lo.u32 %r25, %r1, %r14;\n\
             add.u32 %r27, %r25, %r14;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    setp.ge.u32 %p1, %r25, %r27; @%p1 bra L_{pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
         \x20   ld.global.nc.f32 %fws, [%rd10];\n\
         \x20   shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20   mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd20 +  0];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd20 + 16];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd20 + 32];\n\
         \x20   @%p9 ld.global.nc.L2::256B.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd20 + 48];\n\
         \x20   st.shared.v4.u32 [%rd_swl +  0], {{%rw0,  %rw1,  %rw2,  %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 16], {{%rw4,  %rw5,  %rw6,  %rw7}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 32], {{%rw8,  %rw9,  %rw10, %rw11}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 48], {{%rw12, %rw13, %rw14, %rw15}};\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         L_{pfx}_KB:\n\
         \x20   add.u32 %r32, %r25, 1;\n\
         \x20   setp.lt.u32 %p10, %r32, %r27;\n\
         \x20   and.pred %p11, %p10, %p9;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20   mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20   cvt.u64.u32 %rd10, %r32; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
         \x20   @%p10 ld.global.nc.f32 %fws_nxt, [%rd10];\n\
         \x20   shl.b32 %r33, %r32, 7; cvt.u64.u32 %rd20, %r33; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   @%p11 ld.global.nc.L2::256B.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd20 +  0];\n\
         \x20   @%p11 ld.global.nc.L2::256B.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd20 + 16];\n\
         \x20   @%p11 ld.global.nc.L2::256B.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd20 + 32];\n\
         \x20   @%p11 ld.global.nc.L2::256B.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd20 + 48];\n\
         \x20   shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   setp.le.u32 %p7, %r34, 8;  @%p7 bra L_{pfx}_M1;\n\
         \x20   setp.le.u32 %p7, %r34, 16; @%p7 bra L_{pfx}_M2;\n\
         \x20   setp.le.u32 %p7, %r34, 32; @%p7 bra L_{pfx}_M4;"
    );
    for (tag, n_mt) in [("M8", 8usize), ("M4", 4), ("M2", 2), ("M1", 1)] {
        if tag != "M8" {
            let _ = writeln!(out, "L_{pfx}_{tag}:");
        }
        for i in 0..(n_mt * 4) {
            let _ = writeln!(out, "    mov.f32 %fb{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    mov.u64 %rd21, %rd_swr;\n\
             \x20   mov.u64 %rd22, %rd24;\n\
             \x20   mov.u32 %r29, 0;\n\
             L_{pfx}_{tag}_SUB:\n\
             \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            if mt == 0 {
                let _ = writeln!(out, "    mov.u64 %rd23, %rd22;");
            } else {
                let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd_x8;");
            }
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr{mt} ld.global.nc.b32 %mb0, [%rd23 +  0];\n\
                 \x20   @%pr{mt} ld.global.nc.b32 %mb1, [%rd23 + 16];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
             \x20   add.u32 %r29, %r29, 1; setp.lt.u32 %p2, %r29, 4; @%p2 bra L_{pfx}_{tag}_SUB;"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            let m_off = mt * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r30, %r6, %r26; add.u32 %r30, %r30, {m_off};\n\
                 \x20   mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0;\n\
                 \x20   setp.lt.u32 %p3, %r30, %r10;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r15; cvt.u64.u32 %rd26, %r25; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
                 \x20   @%p3 ld.global.nc.f32 %fx0, [%rd25];\n\
                 \x20   add.u32 %r31, %r30, 1; setp.lt.u32 %p4, %r31, %r10;\n\
                 \x20   cvt.u64.u32 %rd26, %r15; shl.b64 %rd26, %rd26, 2; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   @%p4 ld.global.nc.f32 %fx1, [%rd25];\n\
                 \x20   mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;\n\
                 \x20   fma.rn.f32 %fa{c0}, %fb{c0}, %fx0, %fa{c0}; fma.rn.f32 %fa{c1}, %fb{c1}, %fx1, %fa{c1};\n\
                 \x20   fma.rn.f32 %fa{c2}, %fb{c2}, %fx0, %fa{c2}; fma.rn.f32 %fa{c3}, %fb{c3}, %fx1, %fa{c3};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(out, "    bra L_{pfx}_NEXT;");
    }
    let _ = writeln!(
        out,
        "L_{pfx}_NEXT:\n\
         \x20   @!%p10 bra L_{pfx}_RED;\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   st.shared.v4.u32 [%rd_swl +  0], {{%rw0,  %rw1,  %rw2,  %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 16], {{%rw4,  %rw5,  %rw6,  %rw7}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 32], {{%rw8,  %rw9,  %rw10, %rw11}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 48], {{%rw12, %rw13, %rw14, %rw15}};\n\
         \x20   mov.f32 %fws, %fws_nxt;\n\
         \x20   mov.u32 %r25, %r32;\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   bra L_{pfx}_KB;\n\
         L_{pfx}_RED:\n\
         \x20   setp.eq.u32 %p1, %r13, 1; @%p1 bra L_{pfx}_STORE;\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
         \x20   cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;\n\
         \x20   shl.b32 %r28, %r13, 9; cvt.u64.u32 %rd_mstr, %r28;\n\
         \x20   mov.u64 %rd20, %rd_sred;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        if mt > 0 {
            let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd_mstr;");
        }
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {mt}, %r35;\n\
             \x20   @%p2 st.shared.v4.f32 [%rd20], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ne.u32 %p1, %r1, 0; @%p1 bra L_{pfx}_EXIT;\n\
         \x20   mov.u64 %rd20, %rd_sred;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let lbl = format!("{pfx}_TR{mt}");
        if mt > 0 {
            let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd_mstr;");
        }
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p2, {mt}, %r35; @%p2 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  512];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 2; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 4; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 2048];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 2560];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd20 + 3072];\n\
             \x20   ld.shared.v4.f32 {{%fb4, %fb5, %fb6, %fb7}}, [%rd20 + 3584];\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb4; add.rn.f32 %fb1, %fb1, %fb5;\n\
             \x20   add.rn.f32 %fb2, %fb2, %fb6; add.rn.f32 %fb3, %fb3, %fb7;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fb0; add.rn.f32 %fx1, %fx1, %fb1;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fb2; add.rn.f32 %fx3, %fx3, %fb3;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             L_{lbl}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(
        out,
        "L_{pfx}_STORE:\n\
         \x20   add.u32 %r7, %r5, %r3;\n\
         \x20   add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p2, %r7, %r11;\n\
         \x20   setp.lt.u32 %p3, %r8, %r11;\n\
         \x20   add.u32 %r29, %r6, %r26;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let m_off = mt * 8;
        let lbl = format!("{pfx}_ST{mt}");
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p4, {mt}, %r35; @%p4 bra L_{pfx}_EXIT;\n\
             \x20   add.u32 %r30, %r29, {m_off};\n\
             \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             L_{lbl}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             L_{lbl}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(out, "L_{pfx}_EXIT:\n    ret;\n}}\n");
}

fn emit_fp8_decode_fast_ktree_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_fp8_decode_fast[_multi3]_bm64_bn16_ktree_f32 (w2-r24 R24.3, L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_fp8_decode_fast_bm64_bn16_ktree_f32(\n\
             .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u64 p_w,  .param .u64 p_ws, .param .u64 p_out,\n\
             .param .u32 p_M,  .param .u32 p_N,  .param .u32 p_K,\n\
             .param .u32 p_n_chunks, .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<14>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<38>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred, %rd_mstr;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws, %fws_nxt;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];  ld.param.u64 %rd3, [p_ws]; ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];  ld.param.u32 %r11, [p_N];  ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_n_chunks]; ld.param.u32 %r14, [p_kb_per_chunk];\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n",
    );
    emit_w2_fp8_decode_fast_ktree_body(out, "W2DF1");
    out.push_str(
        ".visible .entry sm120_w2_fp8_decode_fast_multi3_bm64_bn16_ktree_f32(\n\
             .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K, .param .u32 p_n_chunks, .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<16>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<42>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred, %rd_mstr;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws, %fws_nxt;\n\
             ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u32 %r10, [p_M];  ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_n_chunks]; ld.param.u32 %r14, [p_kb_per_chunk];\n\
             ld.param.u32 %r36, [p_nb0]; ld.param.u32 %r37, [p_nb1];\n\
             mov.u32 %r38, %ctaid.x; add.u32 %r39, %r36, %r37;\n\
             setp.lt.u32 %p12, %r38, %r36; @!%p12 bra L_W2DF3_CHK1;\n\
             ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r38, 4; bra L_W2DF3_SEL_OK;\n\
         L_W2DF3_CHK1:\n\
             setp.lt.u32 %p13, %r38, %r39; @!%p13 bra L_W2DF3_SEL2;\n\
             ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r38, %r36; shl.b32 %r5, %r5, 4; bra L_W2DF3_SEL_OK;\n\
         L_W2DF3_SEL2:\n\
             ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r38, %r39; shl.b32 %r5, %r5, 4;\n\
         L_W2DF3_SEL_OK:\n",
    );
    emit_w2_fp8_decode_fast_ktree_body(out, "W2DF3");
}

/// `sm120_w2_q38_gdn_step_batched_pdl_f32` (w2-r24 R24.3, 0-ULP == q38_gdn_step_batched_pdl_f32)
/// Uses `ld.global.cs.L2::256B.f32` + `st.global.cs.f32` on F32 GDN state so B=32 (9.66 GB) avoids L2 pollution.
fn emit_q38_gdn_step_batched_pdl_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_q38_gdn_step_batched_pdl_f32 (w2-r24 R24.3, streaming .cs + L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_q38_gdn_step_batched_pdl_f32(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_w0, .param .u64 p_w1, .param .u64 p_states_base,\n\
             .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride_bytes\n\
         )\n\
         {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[32];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .shared .align 16 .f32 s_red2[128];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[4];\n\
             .reg .pred %p<6>; .reg .u32 %r<28>; .reg .u64 %rd<22>; .reg .f32 %f<18>; .reg .f32 %fs<32>;\n\
             ld.param.u64 %rd0, [p_qkv]; ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_b];\n\
             ld.param.u64 %rd3, [p_w0];  ld.param.u64 %rd4, [p_w1]; ld.param.u64 %rd5, [p_states_base];\n\
             ld.param.u64 %rd6, [p_out]; ld.param.u64 %rd18, [p_slot_ids];\n\
             ld.param.u32 %r19, [p_nk];  ld.param.u32 %r20, [p_nv]; ld.param.u64 %rd19, [p_slot_stride_bytes];\n\
             mov.u32 %r1, %ctaid.x;\n\
             div.u32 %r21, %r20, %r19; div.u32 %r2, %r1, %r21;\n\
             shl.b32 %r22, %r19, 8; shl.b32 %r23, %r20, 7; add.u32 %r24, %r22, %r23;\n\
             shl.b32 %r25, %r19, 9; cvt.u64.u32 %rd16, %r25;\n\
             mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6; shl.b32 %r8, %r5, 5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;\n\
             add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             griddepcontrol.wait;\n\
             mov.u32 %r13, %ctaid.z;\n\
             cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.u32 %r26, [%rd20];\n\
             cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19; add.u64 %rd5, %rd5, %rd21;\n\
             shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;\n\
             cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    ld.global.cs.L2::256B.f32 %fs{i}, [%rd9 + {}];", i * 512);
    }
    out.push_str(
        "    mul.lo.u32 %r14, %r13, %r24;\n\
             shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.f32 %f0, [%rd10]; add.u64 %rd17, %rd10, %rd16; ld.global.f32 %f1, [%rd17];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             setp.eq.u32 %p1, %r6, 0;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11 +  0], %f2; @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.eq.u32 %p2, %r5, 0; @!%p2 bra L_W2GBP_META_DONE;\n\
             add.u32 %r16, %r14, %r22; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.f32 %f6, [%rd13];\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
             setp.ne.u32 %p3, %r6, 0; @%p3 bra L_W2GBP_META_DONE;\n\
             mad.lo.u32 %r18, %r13, %r20, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_W2GBP_SP_DONE;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_W2GBP_SP_DONE:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_W2GBP_META_DONE:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f2, [s_wsum +  0]; ld.shared.f32 %f3, [s_wsum +  4];\n\
             ld.shared.f32 %f4, [s_wsum +  8]; ld.shared.f32 %f5, [s_wsum + 12];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;\n\
             mul.rn.f32 %f0, %f0, %f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];\n\
             ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f14; ld.shared.f32 %f1, [%rd11 + {}]; fma.rn.f32 %f0, %fs{i}, %f1, %f0;", i * 4);
    }
    out.push_str(
        "    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;\n\
             mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let off = i * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; fma.rn.f32 %fs{i}, %f1, %f6, %fs{i}; ld.shared.f32 %f2, [%rd14 + {off}]; fma.rn.f32 %f0, %fs{i}, %f2, %f0;");
    }
    out.push_str(
        "    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             @!%p2 bra L_W2GBP_STORE;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mul.lo.u32 %r16, %r13, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.f32 [%rd15], %f2;\n\
         L_W2GBP_STORE:\n\
             griddepcontrol.launch_dependents;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    st.global.cs.f32 [%rd9 + {}], %fs{i};", i * 512);
    }
    out.push_str("    ret;\n}\n\n");
}

/// `sm120_w2_dflash2_gdn_verify_k_s0_f32` (w2-r24 R24.3, 0-ULP == fast14)
/// Streaming `.cs` + `L2::256B` on GDN state & `s=0` snapshot stores (`288 MB` L2-pollution eliminated!).
fn emit_dflash2_gdn_verify_k_s0_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_dflash2_gdn_verify_k_s0_f32 (w2-r24 R24.3, streaming .cs + L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_dflash2_gdn_verify_k_s0_f32(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_w0, .param .u64 p_w1, .param .u64 p_states_base,\n\
             .param .u64 p_snap_ring, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride_bytes,\n\
             .param .u32 p_batch_b, .param .u32 p_max_b, .param .u32 p_k\n\
         ) {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[32];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .shared .align 16 .f32 s_red2[128];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[4];\n\
             .reg .pred %p<8>; .reg .u32 %r<34>; .reg .u64 %rd<28>; .reg .f32 %f<18>; .reg .f32 %fs<32>;\n\
             ld.param.u64 %rd0, [p_qkv]; ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_b];\n\
             ld.param.u64 %rd3, [p_w0];  ld.param.u64 %rd4, [p_w1]; ld.param.u64 %rd5, [p_states_base];\n\
             ld.param.u64 %rd22, [p_snap_ring]; ld.param.u64 %rd6, [p_out]; ld.param.u64 %rd18, [p_slot_ids];\n\
             ld.param.u32 %r19, [p_nk];  ld.param.u32 %r20, [p_nv]; ld.param.u64 %rd19, [p_slot_stride_bytes];\n\
             ld.param.u32 %r28, [p_batch_b]; ld.param.u32 %r29, [p_max_b]; ld.param.u32 %r30, [p_k];\n\
             mov.u32 %r1, %ctaid.x; div.u32 %r21, %r20, %r19; div.u32 %r2, %r1, %r21;\n\
             shl.b32 %r22, %r19, 8; shl.b32 %r23, %r20, 7; add.u32 %r24, %r22, %r23;\n\
             shl.b32 %r25, %r19, 9; cvt.u64.u32 %rd16, %r25;\n\
             mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6; shl.b32 %r8, %r5, 5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;\n\
             add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             mov.u32 %r13, %ctaid.z;\n\
             cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.u32 %r26, [%rd20];\n\
             cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19; add.u64 %rd5, %rd5, %rd21;\n\
             shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;\n\
             cvt.u64.u32 %rd25, %r11; shl.b64 %rd25, %rd25, 2; add.u64 %rd9, %rd5, %rd25;\n\
             setp.ne.u64 %p6, %rd22, 0;\n\
             cvt.u64.u32 %rd23, %r29; mul.lo.u64 %rd23, %rd23, %rd19;\n\
             cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;\n\
             add.u64 %rd24, %rd24, %rd25; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    ld.global.cs.L2::256B.f32 %fs{i}, [%rd9 + {}];", i * 512);
    }
    out.push_str(
        "    mov.u32 %r31, 0;\n\
         L_W2VK_LOOP:\n\
             mad.lo.u32 %r32, %r31, %r28, %r13;\n\
             mul.lo.u32 %r14, %r32, %r24;\n\
             shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.f32 %f0, [%rd10]; add.u64 %rd17, %rd10, %rd16; ld.global.f32 %f1, [%rd17];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             setp.eq.u32 %p1, %r6, 0;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11 +  0], %f2; @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.eq.u32 %p2, %r5, 0; @!%p2 bra L_W2VK_META_DONE;\n\
             add.u32 %r16, %r14, %r22; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.f32 %f6, [%rd13];\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
             setp.ne.u32 %p3, %r6, 0; @%p3 bra L_W2VK_META_DONE;\n\
             mad.lo.u32 %r18, %r32, %r20, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_W2VK_SP_DONE;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_W2VK_SP_DONE:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_W2VK_META_DONE:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f2, [s_wsum +  0]; ld.shared.f32 %f3, [s_wsum +  4];\n\
             ld.shared.f32 %f4, [s_wsum +  8]; ld.shared.f32 %f5, [s_wsum + 12];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;\n\
             mul.rn.f32 %f0, %f0, %f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];\n\
             ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f14; ld.shared.f32 %f1, [%rd11 + {}]; fma.rn.f32 %f0, %fs{i}, %f1, %f0;", i * 4);
    }
    out.push_str(
        "    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;\n\
             mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let off = i * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; fma.rn.f32 %fs{i}, %f1, %f6, %fs{i}; ld.shared.f32 %f2, [%rd14 + {off}]; fma.rn.f32 %f0, %fs{i}, %f2, %f0;");
    }
    out.push_str(
        "    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             @!%p2 bra L_W2VK_SNAP;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mul.lo.u32 %r16, %r32, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.f32 [%rd15], %f2;\n\
         L_W2VK_SNAP:\n\
             setp.eq.u32 %p5, %r31, 0; and.pred %p7, %p5, %p6; @!%p7 bra L_W2VK_NEXT;\n\
             cvt.u64.u32 %rd26, %r31; mad.lo.u64 %rd27, %rd26, %rd23, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    st.global.cs.f32 [%rd27 + {}], %fs{i};", i * 512);
    }
    out.push_str(
        "L_W2VK_NEXT:\n\
             bar.sync 0;\n\
             add.u32 %r31, %r31, 1; setp.le.u32 %p5, %r31, %r30; @%p5 bra L_W2VK_LOOP;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    st.global.cs.f32 [%rd9 + {}], %fs{i};", i * 512);
    }
    out.push_str("    ret;\n}\n\n");
}

/// `sm120_w2_dflash2_gdn_verify_k_s0_w1_f32` (w2-r30 R30.2, Lean-verified 0-ULP == w2/fast14)
/// 1-warp (32-thread), ZERO-CTA-barrier (`0` `bar.sync`), `1,024 B` SMEM, `grid = (nv, 16, B)`:
/// - Eliminates the `192 = 170 + 22` `2×` tail-wave imbalance on 170-SM RTX 5090 (`768` CTAs = `4.52` CTAs/SM).
/// - `k_grp = lane >> 3` (`0..3`), `v_loc = lane & 7` (`0..7`), `v_col = ctaid.y * 8 + v_loc`, `k_base = k_grp * 32`.
/// - Exact 4-chunk butterfly L2-norm + 2-shuffle `bfly 8 / bfly 16` `(w0+w1)+(w2+w3)` -> strict `0-ULP` bitwise parity!
fn emit_dflash2_gdn_verify_k_s0_w1_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_dflash2_gdn_verify_k_s0_w1_f32 (w2-r30 R30.2, 1-warp 0-barrier 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_dflash2_gdn_verify_k_s0_w1_f32(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_w0, .param .u64 p_w1, .param .u64 p_states_base,\n\
             .param .u64 p_snap_ring, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride_bytes,\n\
             .param .u32 p_batch_b, .param .u32 p_max_b, .param .u32 p_k\n\
         ) {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .reg .pred %p<8>; .reg .u32 %r<34>; .reg .u64 %rd<28>;\n\
             .reg .f32 %f<20>, %fq<4>, %fk<4>, %fqs<4>, %fks<4>, %fv, %fs<32>;\n\
             ld.param.u64 %rd0, [p_qkv]; ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_b];\n\
             ld.param.u64 %rd3, [p_w0];  ld.param.u64 %rd4, [p_w1]; ld.param.u64 %rd5, [p_states_base];\n\
             ld.param.u64 %rd22, [p_snap_ring]; ld.param.u64 %rd6, [p_out]; ld.param.u64 %rd18, [p_slot_ids];\n\
             ld.param.u32 %r19, [p_nk];  ld.param.u32 %r20, [p_nv]; ld.param.u64 %rd19, [p_slot_stride_bytes];\n\
             ld.param.u32 %r28, [p_batch_b]; ld.param.u32 %r29, [p_max_b]; ld.param.u32 %r30, [p_k];\n\
             mov.u32 %r1, %ctaid.x; div.u32 %r21, %r20, %r19; div.u32 %r2, %r1, %r21;\n\
             shl.b32 %r22, %r19, 8; shl.b32 %r23, %r20, 7; add.u32 %r24, %r22, %r23;\n\
             shl.b32 %r25, %r19, 9; cvt.u64.u32 %rd16, %r25;\n\
             mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 3; and.b32 %r6, %r4, 7;\n\
             shl.b32 %r7, %r3, 3; add.u32 %r7, %r7, %r6; shl.b32 %r8, %r5, 5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;\n\
             add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             mov.u32 %r13, %ctaid.z;\n\
             cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.u32 %r26, [%rd20];\n\
             cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19; add.u64 %rd5, %rd5, %rd21;\n\
             shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;\n\
             cvt.u64.u32 %rd25, %r11; shl.b64 %rd25, %rd25, 2; add.u64 %rd9, %rd5, %rd25;\n\
             setp.ne.u64 %p6, %rd22, 0;\n\
             cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;\n\
             add.u64 %rd24, %rd24, %rd25; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    ld.global.cs.L2::256B.f32 %fs{i}, [%rd9 + {}];", i * 512);
    }
    out.push_str(
        "    mov.u32 %r31, 0;\n\
         L_W2VKW1_LOOP:\n\
             mad.lo.u32 %r32, %r31, %r28, %r13;\n\
             mul.lo.u32 %r14, %r32, %r24;\n\
             shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             add.u64 %rd17, %rd10, %rd16;\n",
    );
    for w in 0..4usize {
        let off = w * 128;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %fq{w}, [%rd10 + {off}]; mul.rn.f32 %fqs{w}, %fq{w}, %fq{w};\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w}, 16, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  8, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  4, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  2, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  1, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 ld.global.nc.f32 %fk{w}, [%rd17 + {off}]; mul.rn.f32 %fks{w}, %fk{w}, %fk{w};\n\
                 shfl.sync.bfly.b32 %f3, %fks{w}, 16, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  8, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  4, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  2, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  1, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n"
        );
    }
    out.push_str(
        "    add.rn.f32 %fqs0, %fqs0, %fqs1; add.rn.f32 %fqs2, %fqs2, %fqs3; add.rn.f32 %fqs0, %fqs0, %fqs2;\n\
             add.rn.f32 %fqs0, %fqs0, 0f358637BD; rsqrt.approx.f32 %fqs0, %fqs0; mul.rn.f32 %fqs0, %fqs0, 0f3DB504F3;\n\
             add.rn.f32 %fks0, %fks0, %fks1; add.rn.f32 %fks2, %fks2, %fks3; add.rn.f32 %fks0, %fks0, %fks2;\n\
             add.rn.f32 %fks0, %fks0, 0f358637BD; rsqrt.approx.f32 %fks0, %fks0;\n\
             cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;\n\
             mov.u64 %rd11, s_q; add.u64 %rd11, %rd11, %rd12;\n\
             mov.u64 %rd14, s_k; add.u64 %rd14, %rd14, %rd12;\n",
    );
    for w in 0..4usize {
        let off = w * 128;
        let _ = writeln!(
            out,
            "    mul.rn.f32 %f0, %fq{w}, %fqs0; st.shared.f32 [%rd11 + {off}], %f0; \
                 mul.rn.f32 %f1, %fk{w}, %fks0; st.shared.f32 [%rd14 + {off}], %f1;"
        );
    }
    out.push_str(
        "    add.u32 %r16, %r14, %r22; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %fv, [%rd13];\n\
             mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_W2VKW1_META_DONE;\n\
             mad.lo.u32 %r18, %r32, %r20, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f15, %f7, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.rn.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_W2VKW1_SP_DONE;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_W2VKW1_SP_DONE:\n\
             mul.rn.f32 %f14, %f12, %f9; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;\n\
         L_W2VKW1_META_DONE:\n\
             shfl.sync.idx.b32 %f14, %f14, 0, 0x1f, 0xffffffff;\n\
             shfl.sync.idx.b32 %f15, %f15, 0, 0x1f, 0xffffffff;\n\
             bar.warp.sync 0xffffffff;\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f14; ld.shared.f32 %f1, [%rd11 + {}]; fma.rn.f32 %f0, %fs{i}, %f1, %f0;", i * 4);
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             sub.rn.f32 %f6, %fv, %f0; mul.rn.f32 %f6, %f6, %f15;\n\
             mov.u64 %rd14, s_q; add.u64 %rd14, %rd14, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let off = i * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; fma.rn.f32 %fs{i}, %f1, %f6, %fs{i}; ld.shared.f32 %f2, [%rd14 + {off}]; fma.rn.f32 %f0, %fs{i}, %f2, %f0;");
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p2, %r5, 0; @!%p2 bra L_W2VKW1_SNAP;\n\
             mul.lo.u32 %r16, %r32, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.f32 [%rd15], %f0;\n\
         L_W2VKW1_SNAP:\n\
             setp.eq.u32 %p5, %r31, 0; and.pred %p7, %p5, %p6; @!%p7 bra L_W2VKW1_NEXT;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    st.global.cs.f32 [%rd24 + {}], %fs{i};", i * 512);
    }
    out.push_str(
        "L_W2VKW1_NEXT:\n\
             bar.warp.sync 0xffffffff;\n\
             add.u32 %r31, %r31, 1; setp.le.u32 %p5, %r31, %r30; @%p5 bra L_W2VKW1_LOOP;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    st.global.cs.f32 [%rd9 + {}], %fs{i};", i * 512);
    }
    out.push_str("    ret;\n}\n\n");
}

/// `sm120_w2_dflash2_gdn_verify_k_bf16s_v32` (w2-r29 R29.4a, Lean-verified strict 0-ULP == dflash2_gdn_verify_k_bf16s)
/// Grid: `(nv, 4, B)`, Block: `(128, 1, 1)`. 32 V-cols/CTA (2x CTAs vs v64: 128 on Q4 / 192 on Q38 at B=1),
/// half state registers (`%fs<32>` vs 64), streaming `.cs.L2::256B` loads + `.cs` snapshot stores eliminating L2 thrash.
fn emit_dflash2_gdn_verify_k_bf16s_v32_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_dflash2_gdn_verify_k_bf16s_v32 (w2-r29 R29.4a, 2x CTAs, .cs + L2::256B)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_dflash2_gdn_verify_k_bf16s_v32(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_w0, .param .u64 p_w1, .param .u64 p_states_base,\n\
             .param .u64 p_snap_ring, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride_bytes,\n\
             .param .u32 p_batch_b, .param .u32 p_max_b, .param .u32 p_k\n\
         ) {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .shared .align 16 .f32 s_v[32];\n\
             .shared .align 16 .f32 s_red[128];\n\
             .shared .align 16 .f32 s_red2[128];\n\
             .shared .align 16 .f32 s_wsum[8];\n\
             .shared .align 16 .f32 s_meta[4];\n\
             .reg .pred %p<8>; .reg .b16 %hb0; .reg .u16 %hu0; .reg .u32 %r<35>; .reg .u64 %rd<28>; .reg .f32 %f<18>; .reg .f32 %fs<32>;\n\
             ld.param.u64 %rd0, [p_qkv]; ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_b];\n\
             ld.param.u64 %rd3, [p_w0];  ld.param.u64 %rd4, [p_w1]; ld.param.u64 %rd5, [p_states_base];\n\
             ld.param.u64 %rd22, [p_snap_ring]; ld.param.u64 %rd6, [p_out]; ld.param.u64 %rd18, [p_slot_ids];\n\
             ld.param.u32 %r19, [p_nk];  ld.param.u32 %r20, [p_nv]; ld.param.u64 %rd19, [p_slot_stride_bytes];\n\
             ld.param.u32 %r28, [p_batch_b]; ld.param.u32 %r29, [p_max_b]; ld.param.u32 %r30, [p_k];\n\
             mov.u32 %r1, %ctaid.x; div.u32 %r21, %r20, %r19; div.u32 %r2, %r1, %r21;\n\
             shl.b32 %r22, %r19, 8; shl.b32 %r23, %r20, 7; add.u32 %r24, %r22, %r23;\n\
             shl.b32 %r25, %r19, 9; cvt.u64.u32 %rd16, %r25;\n\
             mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;\n\
             shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6; shl.b32 %r8, %r5, 5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;\n\
             add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             mov.u32 %r13, %ctaid.z;\n\
             cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.u32 %r26, [%rd20];\n\
             cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19; add.u64 %rd5, %rd5, %rd21;\n\
             shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;\n\
             cvt.u64.u32 %rd25, %r11; shl.b64 %rd25, %rd25, 1; add.u64 %rd9, %rd5, %rd25;\n\
             setp.ne.u64 %p6, %rd22, 0;\n\
             cvt.u64.u32 %rd23, %r29; mul.lo.u64 %rd23, %rd23, %rd19;\n\
             cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;\n\
             add.u64 %rd24, %rd24, %rd25; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    ld.global.cs.L2::256B.u16 %r34, [%rd9 + {}]; shl.b32 %r34, %r34, 16; mov.b32 %fs{i}, %r34;",
            i * 256
        );
    }
    out.push_str(
        "    mov.u32 %r31, 0;\n\
         L_W2VKB_LOOP:\n\
             mad.lo.u32 %r32, %r31, %r28, %r13;\n\
             mul.lo.u32 %r14, %r32, %r24;\n\
             shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             ld.global.f32 %f0, [%rd10]; add.u64 %rd17, %rd10, %rd16; ld.global.f32 %f1, [%rd17];\n\
             mul.rn.f32 %f2, %f0, %f0;\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             mul.rn.f32 %f16, %f1, %f1;\n\
             shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;\n\
             setp.eq.u32 %p1, %r6, 0;\n\
             mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             @%p1 st.shared.f32 [%rd11 +  0], %f2; @%p1 st.shared.f32 [%rd11 + 16], %f16;\n\
             setp.eq.u32 %p2, %r5, 0; @!%p2 bra L_W2VKB_META_DONE;\n\
             add.u32 %r16, %r14, %r22; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.f32 %f6, [%rd13];\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             st.shared.f32 [%rd14], %f6;\n\
             setp.ne.u32 %p3, %r6, 0; @%p3 bra L_W2VKB_META_DONE;\n\
             mad.lo.u32 %r18, %r32, %r20, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_W2VKB_SP_DONE;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_W2VKB_SP_DONE:\n\
             mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;\n\
             st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;\n\
         L_W2VKB_META_DONE:\n\
             bar.sync 0;\n\
             ld.shared.f32 %f2, [s_wsum +  0]; ld.shared.f32 %f3, [s_wsum +  4];\n\
             ld.shared.f32 %f4, [s_wsum +  8]; ld.shared.f32 %f5, [s_wsum + 12];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;\n\
             mul.rn.f32 %f0, %f0, %f2;\n\
             mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             st.shared.f32 [%rd11], %f0;\n\
             ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];\n\
             ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;\n\
             mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;\n\
             bar.sync 0;\n\
             ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f14; ld.shared.f32 %f1, [%rd11 + {}]; fma.rn.f32 %f0, %fs{i}, %f1, %f0;", i * 4);
    }
    out.push_str(
        "    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;\n\
             mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let off = i * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; fma.rn.f32 %fs{i}, %f1, %f6, %fs{i}; ld.shared.f32 %f2, [%rd14 + {off}]; fma.rn.f32 %f0, %fs{i}, %f2, %f0;");
    }
    out.push_str(
        "    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             st.shared.f32 [%rd13], %f0;\n\
             bar.sync 0;\n\
             @!%p2 bra L_W2VKB_SNAP;\n\
             mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;\n\
             ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];\n\
             ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];\n\
             add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;\n\
             mul.lo.u32 %r16, %r32, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.f32 [%rd15], %f2;\n\
         L_W2VKB_SNAP:\n\
             setp.lt.u32 %p5, %r31, %r30; @!%p5 bra L_W2VKB_FINAL;\n\
             cvt.u64.u32 %rd26, %r31; mad.lo.u64 %rd27, %rd26, %rd23, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16.f32 %hb0, %fs{i}; mov.b16 %hu0, %hb0; @%p6 st.global.cs.u16 [%rd27 + {}], %hu0; cvt.u32.u16 %r34, %hu0; shl.b32 %r34, %r34, 16; mov.b32 %fs{i}, %r34;",
            i * 256
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r31, %r31, 1; bra L_W2VKB_LOOP;\n\
         L_W2VKB_FINAL:\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16.f32 %hb0, %fs{i}; mov.b16 %hu0, %hb0; st.global.cs.u16 [%rd9 + {}], %hu0;",
            i * 256
        );
    }
    out.push_str("    ret;\n}\n\n");
}

/// `sm120_w2_dflash2_gdn_verify_k_bf16s_w1_f32` (w2-r37, Lean-verified strict 0-ULP == bf16s_v32):
/// 1-warp (32T) 0-barrier BF16-state GDN verify (`grid=(nv, 16, B)`, `block=32`, 8 V-cols/CTA, 1 KiB SMEM).
/// Eliminates all 5 CTA `bar.sync 0` per token step (`1,200` barriers/verify at k=7) and saturates all 170 SMs at B=1 (`512` CTAs vs `128`).
fn emit_dflash2_gdn_verify_k_bf16s_w1_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_dflash2_gdn_verify_k_bf16s_w1_f32 (w2-r37, 1-warp 0-barrier 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_dflash2_gdn_verify_k_bf16s_w1_f32(\n\
             .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,\n\
             .param .u64 p_w0, .param .u64 p_w1, .param .u64 p_states_base,\n\
             .param .u64 p_snap_ring, .param .u64 p_out, .param .u64 p_slot_ids,\n\
             .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride_bytes,\n\
             .param .u32 p_batch_b, .param .u32 p_max_b, .param .u32 p_k\n\
         ) {\n\
             .shared .align 16 .f32 s_q[128];\n\
             .shared .align 16 .f32 s_k[128];\n\
             .reg .pred %p<8>; .reg .b16 %hb0; .reg .u16 %hu0; .reg .u32 %r<35>; .reg .u64 %rd<28>;\n\
             .reg .f32 %f<20>, %fq<4>, %fk<4>, %fqs<4>, %fks<4>, %fv, %fs<32>;\n\
             ld.param.u64 %rd0, [p_qkv]; ld.param.u64 %rd1, [p_a]; ld.param.u64 %rd2, [p_b];\n\
             ld.param.u64 %rd3, [p_w0];  ld.param.u64 %rd4, [p_w1]; ld.param.u64 %rd5, [p_states_base];\n\
             ld.param.u64 %rd22, [p_snap_ring]; ld.param.u64 %rd6, [p_out]; ld.param.u64 %rd18, [p_slot_ids];\n\
             ld.param.u32 %r19, [p_nk];  ld.param.u32 %r20, [p_nv]; ld.param.u64 %rd19, [p_slot_stride_bytes];\n\
             ld.param.u32 %r28, [p_batch_b]; ld.param.u32 %r29, [p_max_b]; ld.param.u32 %r30, [p_k];\n\
             mov.u32 %r1, %ctaid.x; div.u32 %r21, %r20, %r19; div.u32 %r2, %r1, %r21;\n\
             shl.b32 %r22, %r19, 8; shl.b32 %r23, %r20, 7; add.u32 %r24, %r22, %r23;\n\
             shl.b32 %r25, %r19, 9; cvt.u64.u32 %rd16, %r25;\n\
             mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 3; and.b32 %r6, %r4, 7;\n\
             shl.b32 %r7, %r3, 3; add.u32 %r7, %r7, %r6; shl.b32 %r8, %r5, 5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;\n\
             add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;\n\
             add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;\n\
             mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;\n\
             mov.u32 %r13, %ctaid.z;\n\
             cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;\n\
             ld.global.u32 %r26, [%rd20];\n\
             cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19; add.u64 %rd5, %rd5, %rd21;\n\
             shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;\n\
             cvt.u64.u32 %rd25, %r11; shl.b64 %rd25, %rd25, 1; add.u64 %rd9, %rd5, %rd25;\n\
             setp.ne.u64 %p6, %rd22, 0;\n\
             cvt.u64.u32 %rd23, %r29; mul.lo.u64 %rd23, %rd23, %rd19;\n\
             cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;\n\
             add.u64 %rd24, %rd24, %rd25; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    ld.global.cs.L2::256B.u16 %r34, [%rd9 + {}]; shl.b32 %r34, %r34, 16; mov.b32 %fs{i}, %r34;",
            i * 256
        );
    }
    out.push_str(
        "    mov.u32 %r31, 0;\n\
         L_W2VKBW1_LOOP:\n\
             mad.lo.u32 %r32, %r31, %r28, %r13;\n\
             mul.lo.u32 %r14, %r32, %r24;\n\
             shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;\n\
             add.u64 %rd17, %rd10, %rd16;\n",
    );
    for w in 0..4usize {
        let off = w * 128;
        let _ = write!(
            out,
            "    ld.global.nc.f32 %fq{w}, [%rd10 + {off}]; mul.rn.f32 %fqs{w}, %fq{w}, %fq{w};\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w}, 16, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  8, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  4, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  2, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fqs{w},  1, 0x1f, 0xffffffff; add.rn.f32 %fqs{w}, %fqs{w}, %f3;\n\
                 ld.global.nc.f32 %fk{w}, [%rd17 + {off}]; mul.rn.f32 %fks{w}, %fk{w}, %fk{w};\n\
                 shfl.sync.bfly.b32 %f3, %fks{w}, 16, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  8, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  4, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  2, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n\
                 shfl.sync.bfly.b32 %f3, %fks{w},  1, 0x1f, 0xffffffff; add.rn.f32 %fks{w}, %fks{w}, %f3;\n"
        );
    }
    out.push_str(
        "    add.rn.f32 %fqs0, %fqs0, %fqs1; add.rn.f32 %fqs2, %fqs2, %fqs3; add.rn.f32 %fqs0, %fqs0, %fqs2;\n\
             add.rn.f32 %fqs0, %fqs0, 0f358637BD; rsqrt.approx.f32 %fqs0, %fqs0; mul.rn.f32 %fqs0, %fqs0, 0f3DB504F3;\n\
             add.rn.f32 %fks0, %fks0, %fks1; add.rn.f32 %fks2, %fks2, %fks3; add.rn.f32 %fks0, %fks0, %fks2;\n\
             add.rn.f32 %fks0, %fks0, 0f358637BD; rsqrt.approx.f32 %fks0, %fks0;\n\
             cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;\n\
             mov.u64 %rd11, s_q; add.u64 %rd11, %rd11, %rd12;\n\
             mov.u64 %rd14, s_k; add.u64 %rd14, %rd14, %rd12;\n",
    );
    for w in 0..4usize {
        let off = w * 128;
        let _ = writeln!(
            out,
            "    mul.rn.f32 %f0, %fq{w}, %fqs0; st.shared.f32 [%rd11 + {off}], %f0; \
                 mul.rn.f32 %f1, %fk{w}, %fks0; st.shared.f32 [%rd14 + {off}], %f1;"
        );
    }
    out.push_str(
        "    add.u32 %r16, %r14, %r22; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n\
             ld.global.nc.f32 %fv, [%rd13];\n\
             mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;\n\
             setp.ne.u32 %p3, %r4, 0; @%p3 bra L_W2VKBW1_META_DONE;\n\
             mad.lo.u32 %r18, %r32, %r20, %r1;\n\
             cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];\n\
             add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];\n\
             mul.rn.f32 %f15, %f7, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.rn.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;\n\
             add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_W2VKBW1_SP_DONE;\n\
             mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;\n\
             lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;\n\
         L_W2VKBW1_SP_DONE:\n\
             mul.rn.f32 %f14, %f12, %f9; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;\n\
         L_W2VKBW1_META_DONE:\n\
             shfl.sync.idx.b32 %f14, %f14, 0, 0x1f, 0xffffffff;\n\
             shfl.sync.idx.b32 %f15, %f15, 0, 0x1f, 0xffffffff;\n\
             bar.warp.sync 0xffffffff;\n\
             mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f14; ld.shared.f32 %f1, [%rd11 + {}]; fma.rn.f32 %f0, %fs{i}, %f1, %f0;", i * 4);
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             sub.rn.f32 %f6, %fv, %f0; mul.rn.f32 %f6, %f6, %f15;\n\
             mov.u64 %rd14, s_q; add.u64 %rd14, %rd14, %rd12;\n\
             mov.f32 %f0, 0.0;\n",
    );
    for i in 0..32usize {
        let off = i * 4;
        let _ = writeln!(out, "    ld.shared.f32 %f1, [%rd11 + {off}]; fma.rn.f32 %fs{i}, %f1, %f6, %fs{i}; ld.shared.f32 %f2, [%rd14 + {off}]; fma.rn.f32 %f0, %fs{i}, %f2, %f0;");
    }
    out.push_str(
        "    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;\n\
             setp.eq.u32 %p2, %r5, 0; @!%p2 bra L_W2VKBW1_SNAP;\n\
             mul.lo.u32 %r16, %r32, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;\n\
             cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;\n\
             st.global.f32 [%rd15], %f0;\n\
         L_W2VKBW1_SNAP:\n\
             setp.lt.u32 %p5, %r31, %r30; @!%p5 bra L_W2VKBW1_FINAL;\n\
             cvt.u64.u32 %rd26, %r31; mad.lo.u64 %rd27, %rd26, %rd23, %rd24;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16.f32 %hb0, %fs{i}; mov.b16 %hu0, %hb0; @%p6 st.global.cs.u16 [%rd27 + {}], %hu0; cvt.u32.u16 %r34, %hu0; shl.b32 %r34, %r34, 16; mov.b32 %fs{i}, %r34;",
            i * 256
        );
    }
    out.push_str(
        "    bar.warp.sync 0xffffffff;\n\
             add.u32 %r31, %r31, 1; bra L_W2VKBW1_LOOP;\n\
         L_W2VKBW1_FINAL:\n",
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16.f32 %hb0, %fs{i}; mov.b16 %hu0, %hb0; st.global.cs.u16 [%rd9 + {}], %hu0;",
            i * 256
        );
    }
    out.push_str("    ret;\n}\n\n");
}

/// `sm120_w2_dflash2_gen_sliding_gqa_gqa4_f32` (w2-r26 R26.2):
/// Blackwell-only 4-way GQA-grouped sliding-window attention (`grid=(q_rows, n_q/4, 1)`, `block=256`).
/// Reuses each `(K_ring, V_ring)` and `(K_qry, V_qry)` load across 4 Q-heads sharing the same `kvh`
/// (4x less KV traffic + 4-warp parallel reduction epilogue), strict 0-ULP bit-identical to
/// `dflash2_gen_sliding_gqa_f32`!
fn emit_dflash2_gen_sliding_gqa_gqa4_w2(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_dflash2_gen_sliding_gqa_gqa4_f32 (w2-r26 R26.2, 4x KV reuse, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_dflash2_gen_sliding_gqa_gqa4_f32(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k_ring,\n\
             .param .u64 p_v_ring,\n\
             .param .u64 p_k_qry,\n\
             .param .u64 p_v_qry,\n\
             .param .u64 p_sids,\n\
             .param .u64 p_ctx_lens,\n\
             .param .u64 p_out,\n\
             .param .u32 p_block_size,\n\
             .param .u32 p_sw,\n\
             .param .u32 p_ring_mask,\n\
             .param .u32 p_n_q,\n\
             .param .u32 p_n_kv,\n\
             .param .u32 p_is_causal\n\
         ) {\n\
             .shared .align 4  .f32 s_m[32];\n\
             .shared .align 4  .f32 s_l[32];\n\
             .shared .align 16 .f32 s_o[4096];\n\
             .reg .u64 %r_q, %r_kr, %r_vr, %r_kq, %r_vq, %r_sids, %r_cl, %r_out;\n\
             .reg .u64 %off, %addr, %ring_base, %r64, %sb_m, %sb_l, %sb_o, %saddr;\n\
             .reg .u32 %row, %qh0, %kvh, %r_tid, %lane, %warp, %d0, %bs, %sw, %rmask, %nq, %nkv, %isc, %gqa_r, %slot_bytes;\n\
             .reg .u32 %stream, %pib, %sid, %p_ctx, %q_abs, %p_start, %n_ctx, %n_tot, %t, %p, %rslot, %j, %qrow;\n\
             .reg .u32 %idx0, %idx_o, %u32v, %pk0, %pk1, %pv0, %pv1, %sa, %u, %h_ml_off, %h_o_off;\n\
             .reg .u16 %u16v;\n\
             .reg .b16 %bf;\n\
             .reg .f32 %q0_0, %q0_1, %q0_2, %q0_3, %q1_0, %q1_1, %q1_2, %q1_3;\n\
             .reg .f32 %q2_0, %q2_1, %q2_2, %q2_3, %q3_0, %q3_1, %q3_2, %q3_3;\n\
             .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;\n\
             .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;\n\
             .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3;\n\
             .reg .f32 %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;\n\
             .reg .f32 %go0, %go1, %go2, %go3, %uo0, %uo1, %uo2, %uo3;\n\
             .reg .f32 %dot, %tmp, %new_m, %diff, %alpha, %w, %gm, %gl, %mu, %lu, %sc;\n\
             .reg .pred %p_l0, %p_win, %p_done, %p_is_ctx, %p_w4, %p_has, %p_u_done, %p_causal;\n\
             ld.param.u64 %r_q, [p_q];\n\
             ld.param.u64 %r_kr, [p_k_ring];\n\
             ld.param.u64 %r_vr, [p_v_ring];\n\
             ld.param.u64 %r_kq, [p_k_qry];\n\
             ld.param.u64 %r_vq, [p_v_qry];\n\
             ld.param.u64 %r_sids, [p_sids];\n\
             ld.param.u64 %r_cl, [p_ctx_lens];\n\
             ld.param.u64 %r_out, [p_out];\n\
             ld.param.u32 %bs, [p_block_size];\n\
             ld.param.u32 %sw, [p_sw];\n\
             ld.param.u32 %rmask, [p_ring_mask];\n\
             ld.param.u32 %nq, [p_n_q];\n\
             ld.param.u32 %nkv, [p_n_kv];\n\
             ld.param.u32 %isc, [p_is_causal];\n\
             mov.u32 %row, %ctaid.x;\n\
             mov.u32 %qh0, %ctaid.y; shl.b32 %qh0, %qh0, 2;\n\
             mov.u32 %r_tid, %tid.x;\n\
             and.b32 %lane, %r_tid, 31;\n\
             shr.u32 %warp, %r_tid, 5;\n\
             shl.b32 %d0, %lane, 2;\n\
             div.u32 %gqa_r, %nq, %nkv;\n\
             div.u32 %kvh, %qh0, %gqa_r;\n\
             div.u32 %stream, %row, %bs;\n\
             rem.u32 %pib, %row, %bs;\n\
             mul.wide.u32 %off, %stream, 4;\n\
             add.u64 %addr, %r_sids, %off; ld.global.nc.u32 %sid, [%addr];\n\
             add.u64 %addr, %r_cl, %off;   ld.global.nc.u32 %p_ctx, [%addr];\n\
             mad.lo.u32 %idx0, %row, %nq, %qh0;\n\
             shl.b32 %idx0, %idx0, 7;\n\
             add.u32 %idx0, %idx0, %d0;\n\
             mul.wide.u32 %off, %idx0, 4;\n\
             add.u64 %addr, %r_q, %off;\n",
    );
    for h in 0..4usize {
        let bo = h * 512;
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%q{h}_0, %q{h}_1, %q{h}_2, %q{h}_3}}, [%addr + {bo}];\n\
             \x20   mul.rn.f32 %q{h}_0, %q{h}_0, 0f3db504f3; mul.rn.f32 %q{h}_1, %q{h}_1, 0f3db504f3;\n\
             \x20   mul.rn.f32 %q{h}_2, %q{h}_2, 0f3db504f3; mul.rn.f32 %q{h}_3, %q{h}_3, 0f3db504f3;"
        );
    }
    out.push_str(
        "    setp.ne.u32 %p_causal, %isc, 0;\n\
             sub.u32 %u32v, %bs, 1;\n\
             selp.u32 %q_abs, %pib, %u32v, %p_causal;\n\
             add.u32 %q_abs, %p_ctx, %q_abs;\n\
             add.u32 %u32v, %q_abs, 1;\n\
             setp.gt.u32 %p_win, %u32v, %sw;\n\
             mov.u32 %p_start, 0;\n\
             @%p_win sub.u32 %p_start, %u32v, %sw;\n\
             sub.u32 %n_ctx, %p_ctx, %p_start;\n\
             add.u32 %u32v, %pib, 1;\n\
             selp.u32 %u32v, %u32v, %bs, %p_causal;\n\
             add.u32 %n_tot, %n_ctx, %u32v;\n\
             mul.lo.u32 %u32v, %sid, %sw;\n\
             mul.wide.u32 %r64, %u32v, %nkv;\n\
             cvt.u64.u32 %off, %kvh; add.u64 %r64, %r64, %off;\n\
             shl.b64 %r64, %r64, 7;\n\
             cvt.u64.u32 %off, %d0; add.u64 %r64, %r64, %off;\n\
             shl.b64 %ring_base, %r64, 1;\n\
             shl.b32 %slot_bytes, %nkv, 8;\n",
    );
    for h in 0..4usize {
        let _ = writeln!(
            out,
            "    mov.f32 %m{h}, 0fFF800000; mov.f32 %l{h}, 0f00000000;\n\
             \x20   mov.f32 %o{h}_0, 0f00000000; mov.f32 %o{h}_1, 0f00000000; mov.f32 %o{h}_2, 0f00000000; mov.f32 %o{h}_3, 0f00000000;"
        );
    }
    out.push_str(
        "    mov.u32 %t, %warp;\n\
         L_W2DFG4_LOOP:\n\
             setp.ge.u32 %p_done, %t, %n_tot;\n\
             @%p_done bra L_W2DFG4_REDUCE;\n\
             setp.lt.u32 %p_is_ctx, %t, %n_ctx;\n\
             @!%p_is_ctx bra L_W2DFG4_QRY;\n\
             add.u32 %p, %p_start, %t;\n\
             and.b32 %rslot, %p, %rmask;\n\
             mul.wide.u32 %off, %rslot, %slot_bytes;\n\
             add.u64 %off, %ring_base, %off;\n\
             add.u64 %addr, %r_kr, %off;\n\
             ld.global.nc.v2.u32 {%pk0, %pk1}, [%addr];\n\
             shl.b32 %u32v, %pk0, 16;         mov.b32 %k0, %u32v;\n\
             and.b32 %u32v, %pk0, 0xFFFF0000; mov.b32 %k1, %u32v;\n\
             shl.b32 %u32v, %pk1, 16;         mov.b32 %k2, %u32v;\n\
             and.b32 %u32v, %pk1, 0xFFFF0000; mov.b32 %k3, %u32v;\n\
             add.u64 %addr, %r_vr, %off;\n\
             ld.global.nc.v2.u32 {%pv0, %pv1}, [%addr];\n\
             shl.b32 %u32v, %pv0, 16;         mov.b32 %v0, %u32v;\n\
             and.b32 %u32v, %pv0, 0xFFFF0000; mov.b32 %v1, %u32v;\n\
             shl.b32 %u32v, %pv1, 16;         mov.b32 %v2, %u32v;\n\
             and.b32 %u32v, %pv1, 0xFFFF0000; mov.b32 %v3, %u32v;\n\
             bra L_W2DFG4_ACCUM;\n\
         L_W2DFG4_QRY:\n\
             sub.u32 %j, %t, %n_ctx;\n\
             mad.lo.u32 %qrow, %stream, %bs, %j;\n\
             mad.lo.u32 %u32v, %qrow, %nkv, %kvh;\n\
             shl.b32 %u32v, %u32v, 7;\n\
             add.u32 %u32v, %u32v, %d0;\n\
             mul.wide.u32 %off, %u32v, 4;\n\
             add.u64 %addr, %r_kq, %off; ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];\n\
             add.u64 %addr, %r_vq, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];\n\
         L_W2DFG4_ACCUM:\n",
    );
    for h in 0..4usize {
        let _ = writeln!(
            out,
            "    mul.rn.f32 %dot, %q{h}_0, %k0;\n\
             \x20   fma.rn.f32 %dot, %q{h}_1, %k1, %dot;\n\
             \x20   fma.rn.f32 %dot, %q{h}_2, %k2, %dot;\n\
             \x20   fma.rn.f32 %dot, %q{h}_3, %k3, %dot;\n\
             \x20   shfl.sync.bfly.b32 %tmp, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;\n\
             \x20   shfl.sync.bfly.b32 %tmp, %dot,  8, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;\n\
             \x20   shfl.sync.bfly.b32 %tmp, %dot,  4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;\n\
             \x20   shfl.sync.bfly.b32 %tmp, %dot,  2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;\n\
             \x20   shfl.sync.bfly.b32 %tmp, %dot,  1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;\n\
             \x20   max.f32 %new_m, %m{h}, %dot;\n\
             \x20   sub.rn.f32 %diff, %m{h}, %new_m; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;\n\
             \x20   sub.rn.f32 %diff, %dot, %new_m;  mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w, %diff;\n\
             \x20   fma.rn.f32 %l{h}, %l{h}, %alpha, %w;\n\
             \x20   mul.rn.f32 %o{h}_0, %o{h}_0, %alpha; fma.rn.f32 %o{h}_0, %w, %v0, %o{h}_0;\n\
             \x20   mul.rn.f32 %o{h}_1, %o{h}_1, %alpha; fma.rn.f32 %o{h}_1, %w, %v1, %o{h}_1;\n\
             \x20   mul.rn.f32 %o{h}_2, %o{h}_2, %alpha; fma.rn.f32 %o{h}_2, %w, %v2, %o{h}_2;\n\
             \x20   mul.rn.f32 %o{h}_3, %o{h}_3, %alpha; fma.rn.f32 %o{h}_3, %w, %v3, %o{h}_3;\n\
             \x20   mov.f32 %m{h}, %new_m;"
        );
    }
    out.push_str(
        "    add.u32 %t, %t, 8;\n\
             bra L_W2DFG4_LOOP;\n\
         L_W2DFG4_REDUCE:\n\
             mov.u64 %sb_m, s_m; mov.u64 %sb_l, s_l; mov.u64 %sb_o, s_o;\n\
             setp.eq.u32 %p_l0, %lane, 0;\n\
             shl.b32 %sa, %warp, 2;\n\
             shl.b32 %u32v, %warp, 9; shl.b32 %idx_o, %lane, 4; add.u32 %u32v, %u32v, %idx_o;\n",
    );
    for h in 0..4usize {
        let ml_o = h * 32;
        let o_o = h * 4096;
        let _ = writeln!(
            out,
            "    cvt.u64.u32 %off, %sa; add.u64 %saddr, %sb_m, %off; @%p_l0 st.shared.f32 [%saddr + {ml_o}], %m{h};\n\
             \x20   add.u64 %saddr, %sb_l, %off; @%p_l0 st.shared.f32 [%saddr + {ml_o}], %l{h};\n\
             \x20   cvt.u64.u32 %off, %u32v; add.u64 %saddr, %sb_o, %off;\n\
             \x20   st.shared.v4.f32 [%saddr + {o_o}], {{%o{h}_0, %o{h}_1, %o{h}_2, %o{h}_3}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p_w4, %warp, 4;\n\
             @%p_w4 bra L_W2DFG4_EXIT;\n\
             shl.b32 %h_ml_off, %warp, 5;\n\
             shl.b32 %h_o_off, %warp, 12;\n\
             cvt.u64.u32 %off, %h_ml_off; add.u64 %sb_m, %sb_m, %off; add.u64 %sb_l, %sb_l, %off;\n\
             cvt.u64.u32 %off, %h_o_off;  add.u64 %sb_o, %sb_o, %off;\n\
             mov.f32 %gm, 0fFF800000;\n\
             mov.u32 %u, 0;\n\
         L_W2DFG4_MAX:\n\
             setp.ge.u32 %p_u_done, %u, 8; @%p_u_done bra L_W2DFG4_CINIT;\n\
             shl.b32 %sa, %u, 2; cvt.u64.u32 %off, %sa;\n\
             add.u64 %saddr, %sb_l, %off; ld.shared.f32 %lu, [%saddr];\n\
             setp.gt.f32 %p_has, %lu, 0f00000000;\n\
             add.u64 %saddr, %sb_m, %off; ld.shared.f32 %mu, [%saddr];\n\
             @%p_has max.f32 %gm, %gm, %mu;\n\
             add.u32 %u, %u, 1;\n\
             bra L_W2DFG4_MAX;\n\
         L_W2DFG4_CINIT:\n\
             mov.f32 %gl, 0f00000000;\n\
             mov.f32 %go0, 0f00000000; mov.f32 %go1, 0f00000000; mov.f32 %go2, 0f00000000; mov.f32 %go3, 0f00000000;\n\
             mov.u32 %u, 0;\n\
         L_W2DFG4_COMB:\n\
             setp.ge.u32 %p_u_done, %u, 8; @%p_u_done bra L_W2DFG4_STORE;\n\
             shl.b32 %sa, %u, 2; cvt.u64.u32 %off, %sa;\n\
             add.u64 %saddr, %sb_l, %off; ld.shared.f32 %lu, [%saddr];\n\
             setp.gt.f32 %p_has, %lu, 0f00000000;\n\
             @!%p_has bra L_W2DFG4_CNEXT;\n\
             add.u64 %saddr, %sb_m, %off; ld.shared.f32 %mu, [%saddr];\n\
             sub.rn.f32 %diff, %mu, %gm; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sc, %diff;\n\
             fma.rn.f32 %gl, %lu, %sc, %gl;\n\
             shl.b32 %sa, %u, 9; shl.b32 %u32v, %lane, 4; add.u32 %sa, %sa, %u32v;\n\
             cvt.u64.u32 %off, %sa; add.u64 %saddr, %sb_o, %off;\n\
             ld.shared.v4.f32 {%uo0, %uo1, %uo2, %uo3}, [%saddr];\n\
             fma.rn.f32 %go0, %uo0, %sc, %go0;\n\
             fma.rn.f32 %go1, %uo1, %sc, %go1;\n\
             fma.rn.f32 %go2, %uo2, %sc, %go2;\n\
             fma.rn.f32 %go3, %uo3, %sc, %go3;\n\
         L_W2DFG4_CNEXT:\n\
             add.u32 %u, %u, 1;\n\
             bra L_W2DFG4_COMB;\n\
         L_W2DFG4_STORE:\n\
             div.rn.f32 %go0, %go0, %gl; div.rn.f32 %go1, %go1, %gl; div.rn.f32 %go2, %go2, %gl; div.rn.f32 %go3, %go3, %gl;\n\
             cvt.rn.bf16.f32 %bf, %go0; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go0, %u32v;\n\
             cvt.rn.bf16.f32 %bf, %go1; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go1, %u32v;\n\
             cvt.rn.bf16.f32 %bf, %go2; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go2, %u32v;\n\
             cvt.rn.bf16.f32 %bf, %go3; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go3, %u32v;\n\
             shl.b32 %u32v, %warp, 7; add.u32 %idx_o, %idx0, %u32v;\n\
             mul.wide.u32 %off, %idx_o, 4;\n\
             add.u64 %addr, %r_out, %off;\n\
             st.global.v4.f32 [%addr], {%go0, %go1, %go2, %go3};\n\
         L_W2DFG4_EXIT:\n\
             ret;\n\
         }\n\n",
    );
}

/// Wave 2 (`w2-r28` R28.2): `sm120_w2_gdn_chunk64_wy_scan_v16_f32`:
/// 0-ULP identical to `sm120_w2_gdn_chunk64_wy_scan_v32_f32` & `gdn_chunk64_wy_scan_gen_f32`,
/// with 16 V-cols/CTA (`Grid=(nv, 8, 1)`, `Block=128`, `24,064 B` SMEM -> 4 CTAs/SM, `%fs<16>`, `%fa<8>`).
/// Saturates 170-SM RTX 5090 on BOTH Qwen4 (`256 >= 170` CTAs) and Qwen3.8 (`384 >= 170` CTAs) with `.L2::256B`.
fn emit_gdn_wy_scan_v16_kernel(out: &mut String) {
    out.push_str(
        "// ============================================================================\n\
         // sm120_w2_gdn_chunk64_wy_scan_v16_f32 (w2-r28 R28.2: 16 V-cols/CTA, 24 KiB SMEM, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_w2_gdn_chunk64_wy_scan_v16_f32(\n\
             .param .u64 p_scratch,\n\
             .param .u64 p_decay,\n\
             .param .u64 p_state,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_state_bf16,\n\
             .param .u32 p_nv\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_Sb[4352];\n\
             .shared .align 16 .b8 s_Db[2304];\n\
             .shared .align 16 .b8 s_A[17408];\n\
         \n\
             .reg .pred %p<8>, %p_bf16;\n\
             .reg .u32  %r<52>;\n\
             .reg .u64  %rd<40>;\n\
             .reg .f32  %f<10>, %fa<8>, %fs<16>;\n\
             .reg .b32  %ma<8>, %mb<4>, %pk<4>;\n\
         \n\
             ld.param.u64 %rd0, [p_scratch];\n\
             ld.param.u64 %rd1, [p_decay];\n\
             ld.param.u64 %rd2, [p_state];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r0,  [p_M];\n\
             ld.param.u32 %r1,  [p_n_chunks];\n\
             ld.param.u32 %r45, [p_state_bf16];\n\
             ld.param.u32 %r46, [p_nv];\n\
             shl.b32 %r47, %r46, 7;\n\
             setp.ne.u32 %p_bf16, %r45, 0;\n\
         \n\
             mov.u32 %r2, %ctaid.x;\n\
             mov.u32 %r3, %ctaid.y;\n\
             mov.u32 %r4, %tid.x;\n\
             shr.u32 %r5, %r4, 5;\n\
             and.b32 %r6, %r4, 31;\n\
             shr.u32 %r7, %r6, 2;\n\
             and.b32 %r8, %r6, 3;\n\
             shl.b32 %r9, %r3, 4; // v_base = ctaid.y * 16\n\
         \n\
             // State-update warp partition: warp_k = warp (0..3 -> 32 K rows), all 4 warps share 16 V cols\n\
             shl.b32 %r48, %r5, 5; add.u32 %r48, %r48, %r7;\n\
             shl.b32 %r50, %r8, 1;\n\
         \n\
             shl.b32 %r12, %r2, 14; shl.b32 %r13, %r48, 7; add.u32 %r12, %r12, %r13;\n\
             add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r50;\n\
             cvt.u64.u32 %rd4, %r12;\n\
             @!%p_bf16 shl.b64 %rd4, %rd4, 2;\n\
             @%p_bf16  shl.b64 %rd4, %rd4, 1;\n\
             add.u64 %rd4, %rd2, %rd4;\n\
             mov.u64 %rd12, s_Sb;\n",
    );
    for nt in 0..2usize {
        let base_fs = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V16_LDS_B16_{nt};\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   ld.global.v2.f32 {{%fs{}, %fs{}}}, [%rd4 + {}];\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   bra L_V16_LDS_SB_{nt};\n\
             L_V16_LDS_B16_{nt}:\n\
             \x20   ld.global.b32 %pk0, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk1, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk2, [%rd4 + {}];\n\
             \x20   ld.global.b32 %pk3, [%rd4 + {}];\n\
             \x20   shl.b32 %r20, %pk0, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk0, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk1, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk1, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk2, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk2, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             \x20   shl.b32 %r20, %pk3, 16; mov.b32 %fs{}, %r20; and.b32 %r20, %pk3, 0xFFFF0000; mov.b32 %fs{}, %r20;\n\
             L_V16_LDS_SB_{nt}:\n\
             \x20   add.u32 %r20, %r50, {v_add}; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r48, 1; add.u32 %r20, %r20, %r21;\n\
             \x20   cvt.u64.u32 %rd30, %r20; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20; shr.u32 %r20, %pk0, 16; st.shared.u16 [%rd30 + 272], %r20;\n\
             \x20   and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r20; shr.u32 %r20, %pk1, 16; st.shared.u16 [%rd30 + 288], %r20;\n\
             \x20   and.b32 %r20, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r20; shr.u32 %r20, %pk2, 16; st.shared.u16 [%rd30 + 304], %r20;\n\
             \x20   and.b32 %r20, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r20; shr.u32 %r20, %pk3, 16; st.shared.u16 [%rd30 + 320], %r20;",
            base_fs, base_fs + 1, g_f32_off,
            base_fs + 2, base_fs + 3, g_f32_off + 4096,
            base_fs + 4, base_fs + 5, g_f32_off + 8192,
            base_fs + 6, base_fs + 7, g_f32_off + 12288,
            base_fs + 1, base_fs,
            base_fs + 3, base_fs + 2,
            base_fs + 5, base_fs + 4,
            base_fs + 7, base_fs + 6,
            g_b16_off,
            g_b16_off + 2048,
            g_b16_off + 4096,
            g_b16_off + 6144,
            base_fs, base_fs + 1,
            base_fs + 2, base_fs + 3,
            base_fs + 4, base_fs + 5,
            base_fs + 6, base_fs + 7
        );
    }

    out.push_str(
        "    bar.sync 0;\n\
         \n\
         \x20   // Chunk-op warp partition: warp_m = warp (0..3 -> 16 M rows), all 16 V cols per warp\n\
         \x20   mov.u32 %r16, %r5;\n\
         \x20   shl.b32 %r18, %r16, 4;\n\
         \n\
         \x20   mov.u64 %rd10, s_A;\n\
         \x20   mov.u64 %rd15, s_Db;\n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd9, %r20; add.u64 %rd9, %rd10, %rd9;\n\
         \x20   mul.lo.u32 %r22, %r7, 272; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd11, %r22; add.u64 %rd11, %rd12, %rd11;\n\
         \n\
         \x20   add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 144; add.u32 %r20, %r20, %r21;\n\
         \x20   cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;\n\
         \x20   mul.lo.u32 %r22, %r7, 144; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd14, %r22; add.u64 %rd14, %rd15, %rd14;\n\
         \n\
         \x20   add.u32 %r24, %r18, %r7;\n\
         \x20   shl.b32 %r25, %r8, 1;\n\
         \x20   mul.lo.u32 %r26, %r25, 144; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;\n\
         \n\
         \x20   // 128-thread cp.async offsets for [64, 128] (8x 8-row stripes)\n\
         \x20   shr.u32 %r26, %r4, 4;\n\
         \x20   and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4;\n\
         \x20   shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29;\n\
         \x20   mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19;\n\
         \n\
         \x20   // 128-thread cp.async offsets for [64, 64] M_intra (4x 16-row) & [128, 64] K_hat^T (8x 16-row)\n\
         \x20   shr.u32 %r26, %r4, 3;\n\
         \x20   and.b32 %r27, %r4, 7; shl.b32 %r29, %r27, 4;\n\
         \x20   shl.b32 %r30, %r26, 7; add.u32 %r31, %r30, %r29; cvt.u64.u32 %rd32, %r31;\n\
         \x20   mul.lo.u32 %r31, %r26, 144; add.u32 %r31, %r31, %r29; cvt.u64.u32 %rd33, %r31; add.u64 %rd33, %rd10, %rd33;\n\
         \x20   and.b32 %r31, %r26, 7; xor.b32 %r31, %r27, %r31; shl.b32 %r31, %r31, 4; add.u32 %r31, %r30, %r31;\n\
         \x20   cvt.u64.u32 %rd35, %r31; add.u64 %rd35, %rd10, %rd35;\n\
         \n\
         \x20   // Precompute K_hat^T read base & XOR mask for S update\n\
         \x20   shl.b32 %r34, %r48, 7; cvt.u64.u32 %rd26, %r34; add.u64 %rd26, %rd10, %rd26;\n\
         \x20   shl.b32 %r33, %r7, 4; shl.b32 %r34, %r8, 2; xor.b32 %r33, %r33, %r34;\n\
         \n\
         \x20   mov.u32 %r28, 0;\n\
         L_V16_CHUNK:\n\
         \x20   setp.ge.u32 %p0, %r28, %r1; @%p0 bra L_V16_STORE_S;\n\
         \x20   mul.lo.u32 %r29, %r28, %r46; add.u32 %r29, %r29, %r2;\n\
         \x20   mul.wide.u32 %rd20, %r29, 73728; add.u64 %rd20, %rd0, %rd20;\n\
         \n\
         \x20   // 2a. Load W[64, 128] -> s_A\n\
         \x20   add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd18;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  2176], [%rd21 +  2048], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  6528], [%rd21 +  6144], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 10880], [%rd21 + 10240], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 15232], [%rd21 + 14336], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2b. Delta = U - W @ S (2 MMAs/k16 per warp!)\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V16_WS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V16_WS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2c. Overlap Q_hat[64, 128] -> s_A behind U load + s_Db write\n\
         \x20   add.u64 %rd21, %rd20, %rd18;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  2176], [%rd21 +  2048], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  4352], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  6528], [%rd21 +  6144], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 +  8704], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 10880], [%rd21 + 10240], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 13056], [%rd21 + 12288], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd19 + 15232], [%rd21 + 14336], 16;\n\
         \x20   cp.async.commit_group;\n\
         \x20   shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;\n\
         \x20   cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 49152;\n\
         \x20   ld.global.nc.b32 %pk0, [%rd23 +    0]; ld.global.nc.b32 %pk1, [%rd23 + 2048];\n\
         \x20   ld.global.nc.b32 %pk2, [%rd23 +   16]; ld.global.nc.b32 %pk3, [%rd23 + 2064];\n\
         \x20   shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa0, %f0, %fa0;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa1, %f1, %fa1;\n\
         \x20   shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa2, %f2, %fa2;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa3, %f3, %fa3;\n\
         \x20   shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa4, %f4, %fa4;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa5, %f5, %fa5;\n\
         \x20   shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa6, %f6, %fa6;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa7, %f7, %fa7;\n\
         \x20   cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;\n\
         \x20   cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4; cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;\n\
         \x20   and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +    0], %r32; shr.u32 %r32, %pk0, 16; st.shared.u16 [%rd17 +  144], %r32;\n\
         \x20   and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   16], %r32; shr.u32 %r32, %pk1, 16; st.shared.u16 [%rd17 +  160], %r32;\n\
         \x20   and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1152], %r32; shr.u32 %r32, %pk2, 16; st.shared.u16 [%rd17 + 1296], %r32;\n\
         \x20   and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1168], %r32; shr.u32 %r32, %pk3, 16; st.shared.u16 [%rd17 + 1312], %r32;\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2d. O_inter = Q_hat @ S\n\
         \x20   mov.u64 %rd21, %rd9; mov.u64 %rd22, %rd11;\n\
         \x20   mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
         \x20   mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V16_QS:\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_V16_QS;\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2e. Load M_intra[64, 64] -> s_A\n\
         \x20   add.u64 %rd21, %rd20, 65536; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd33 +    0], [%rd21 +    0], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd33 + 2304], [%rd21 + 2048], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd33 + 4608], [%rd21 + 4096], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd33 + 6912], [%rd21 + 6144], 16;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;\n\
         \n\
         \x20   // 2f. O += M_intra @ Delta (strictly lower-triangular: r30 <= warp_m)\n\
         \x20   mov.u64 %rd21, %rd13; mov.u64 %rd22, %rd14;\n\
         \x20   mov.u32 %r30, 0;\n\
         L_V16_MD:\n\
         \x20   setp.gt.u32 %p1, %r30, %r16; @%p1 bra L_V16_MD_DONE;\n\
         \x20   ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];\n\
         \x20   ld.shared.b32 %mb2, [%rd22 + 1152]; ld.shared.b32 %mb3, [%rd22 + 1168];\n\
         \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
         \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};\n\
         \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};\n\
         \x20   add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
         \x20   add.u32 %r30, %r30, 1; bra L_V16_MD;\n\
         L_V16_MD_DONE:\n\
         \x20   bar.sync 0;\n\
         \n\
         \x20   // 2g. Overlap K_hat^T[128, 64] -> s_A behind O global stores\n\
         \x20   add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd32;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 +     0], [%rd21 +     0], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 +  2048], [%rd21 +  2048], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 +  4096], [%rd21 +  4096], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 +  6144], [%rd21 +  6144], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 +  8192], [%rd21 +  8192], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 + 10240], [%rd21 + 10240], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 + 12288], [%rd21 + 12288], 16;\n\
         \x20   cp.async.cg.shared.global.L2::256B [%rd35 + 14336], [%rd21 + 14336], 16;\n\
         \x20   cp.async.commit_group;\n\
         \n\
         \x20   shl.b32 %r32, %r28, 6; add.u32 %r32, %r32, %r24;\n\
         \x20   shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;\n\
         \x20   add.u32 %r36, %r32, 0; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V16_O0;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa0, %fa1}; st.global.v2.f32 [%rd24 + 32], {%fa4, %fa5};\n\
         L_V16_O0:\n\
         \x20   add.u32 %r36, %r32, 8; setp.lt.u32 %p2, %r36, %r0; @!%p2 bra L_V16_O1;\n\
         \x20   mul.lo.u32 %r37, %r36, %r47; add.u32 %r37, %r37, %r35; cvt.u64.u32 %rd24, %r37; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;\n\
         \x20   st.global.v2.f32 [%rd24 +  0], {%fa2, %fa3}; st.global.v2.f32 [%rd24 + 32], {%fa6, %fa7};\n\
         L_V16_O1:\n\
         \n\
         \x20   // 2h. Register-resident S[128, 16] = dec * S + K_hat^T[128, 64] @ Delta[64, 16]!\n\
         \x20   cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
         \x20   ld.global.nc.f32 %f9, [%rd25];\n\
         \x20   cp.async.wait_group 0; bar.sync 0;\n",
    );
    for i in 0..16usize {
        let _ = writeln!(out, "    mul.rn.f32 %fs{i}, %fs{i}, %f9;");
    }
    for kt in 0..4usize {
        let m0 = kt * 32;
        let m1 = m0 + 16;
        let _ = writeln!(
            out,
            "    xor.b32 %r40, %r33, {m0}; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;\n\
             \x20   xor.b32 %r41, %r33, {m1}; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;\n\
             \x20   ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];\n\
             \x20   ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];\n\
             \x20   ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];\n\
             \x20   ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];"
        );
        for nt in 0..2usize {
            let b = nt * 8;
            let v_add = nt * 8;
            let kb0 = kt * 32;
            let kb1 = kb0 + 16;
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r7, {v_add}; mul.lo.u32 %r35, %r36, 144; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;\n\
                 \x20   cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;\n\
                 \x20   ld.shared.b32 %mb0, [%rd28 + {kb0}]; ld.shared.b32 %mb1, [%rd28 + {kb1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fs{}, %fs{}, %fs{}, %fs{}}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%fs{}, %fs{}, %fs{}, %fs{}}};",
                b, b + 1, b + 2, b + 3, b, b + 1, b + 2, b + 3,
                b + 4, b + 5, b + 6, b + 7, b + 4, b + 5, b + 6, b + 7
            );
        }
    }
    for nt in 0..2usize {
        let b = nt * 8;
        let v_add = nt * 8;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{};\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{};\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk0, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk0, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk1, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk1, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk2, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk2, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   @%p_bf16 shl.b32 %r40, %pk3, 16; @%p_bf16 mov.b32 %fs{}, %r40; @%p_bf16 and.b32 %r40, %pk3, 0xFFFF0000; @%p_bf16 mov.b32 %fs{}, %r40;\n\
             \x20   add.u32 %r35, %r50, {v_add}; mul.lo.u32 %r35, %r35, 272; shl.b32 %r36, %r48, 1; add.u32 %r35, %r35, %r36;\n\
             \x20   cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;\n\
             \x20   and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;\n\
             \x20   and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;\n\
             \x20   and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;\n\
             \x20   and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;",
            b + 1, b, b + 3, b + 2, b + 5, b + 4, b + 7, b + 6,
            b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   bra L_V16_CHUNK;\n\
         \n\
         L_V16_STORE_S:\n",
    );
    for nt in 0..2usize {
        let b = nt * 8;
        let g_f32_off = nt * 32;
        let g_b16_off = nt * 16;
        let _ = writeln!(
            out,
            "    @%p_bf16 bra L_V16_STS_B16_{nt};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   st.global.v2.f32 [%rd4 + {}], {{%fs{}, %fs{}}};\n\
             \x20   bra L_V16_STS_DONE_{nt};\n\
             L_V16_STS_B16_{nt}:\n\
             \x20   cvt.rn.bf16x2.f32 %pk0, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk0;\n\
             \x20   cvt.rn.bf16x2.f32 %pk1, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk1;\n\
             \x20   cvt.rn.bf16x2.f32 %pk2, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk2;\n\
             \x20   cvt.rn.bf16x2.f32 %pk3, %fs{}, %fs{}; st.global.b32 [%rd4 + {}], %pk3;\n\
             L_V16_STS_DONE_{nt}:",
            g_f32_off, b, b + 1,
            g_f32_off + 4096, b + 2, b + 3,
            g_f32_off + 8192, b + 4, b + 5,
            g_f32_off + 12288, b + 6, b + 7,
            b + 1, b, g_b16_off,
            b + 3, b + 2, g_b16_off + 2048,
            b + 5, b + 4, g_b16_off + 4096,
            b + 7, b + 6, g_b16_off + 6144
        );
    }
    out.push_str("    ret;\n}\n\n");
}

fn emit_flash_64q32k_lpt_w2(out: &mut String) {
    let base = crate::ptx_sm120_fast25::generate_ptx_sm120_fast25();
    let start_marker = ".visible .entry sm120_q38_gqa_flash_prefill_64q32k_tc_f32(";
    let start = base.find(start_marker).expect("fast25 flash64 start");
    let end_rel = base[start..].find("    ret;\n}\n").expect("fast25 flash64 end");
    let body = &base[start..start + end_rel + "    ret;\n}\n".len()];
    let old_mbase = "mov.u32 %r_mbase, %ctaid.y; shl.b32 %r_mbase, %r_mbase, 6;";
    let new_mbase = "mov.u32 %r0, %nctaid.y; sub.u32 %r0, %r0, 1; mov.u32 %r_mbase, %ctaid.y; sub.u32 %r_mbase, %r0, %r_mbase; shl.b32 %r_mbase, %r_mbase, 6;";
    assert!(body.contains(old_mbase), "fast25 flash64 mbase line changed");
    let patched = body
        .replacen(
            "sm120_q38_gqa_flash_prefill_64q32k_tc_f32",
            "sm120_w2_q38_gqa_flash_prefill_64q32k_lpt_tc_f32",
            1,
        )
        .replacen(old_mbase, new_mbase, 1)
        .replace("L_F64_", "L_W2F64_");
    out.push_str("\n// Wave 2 (w2-r27 R27.2): LPT-scheduled 64Q x 32KV FlashAttention-2 (0-ULP == fast25 flash64)\n");
    out.push_str(&patched);
    out.push('\n');
}

/// Build Blackwell-only (`sm_120a` / `sm_121a`) Wave 2 Qwen3.8 MXF4 decode + prefill + V32 WY-GDN PTX.
pub fn build_sm120_w2_q38_ptx(target_arch: &str) -> String {
    let mut out = String::with_capacity(400 * 1024);
    let _ = writeln!(out, ".version 8.7\n.target {target_arch}\n.address_size 64\n\n.extern .shared .align 64 .b8 s_dyn[];\n");
    emit_sk8_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_pipe2_bm8_bn16_f32", "W2D8_8", 8, false);
    emit_sk8_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_pipe2_bm16_bn16_f32", "W2D8_16", 16, false);
    emit_sk8_bm32_bn32_dec_or_multi3(&mut out, "sm120_w2_mxf4_sk8_dec_pipe2_bm32_bn32_f32", "W2D8_32", false);
    emit_sk8_swiglu_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_pipe2_bm8_bn16_f32", "W2S8_8", 8);
    emit_sk8_swiglu_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_pipe2_bm16_bn16_f32", "W2S8_16", 16);
    emit_sk8_swiglu_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_pipe2_bm32_bn16_f32", "W2S8_32", 32);
    emit_sk8_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_pipe2_bm8_bn16_f32", "W2M8_8", 8, true);
    emit_sk8_pipe2_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_pipe2_bm16_bn16_f32", "W2M8_16", 16, true);
    emit_sk8_bm32_bn32_dec_or_multi3(&mut out, "sm120_w2_mxf4_sk8_multi3_pipe2_bm32_bn32_f32", "W2M8_32", true);
    emit_sk8_swiglu_ilp_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_ilp_bm8_bn16_f32", "W2SI8_8", 8);
    emit_sk8_swiglu_ilp_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_ilp_bm16_bn16_f32", "W2SI8_16", 16);
    emit_sk16_dec_ilp_bn16(&mut out, "sm120_w2_mxf4_sk16_dec_ilp_bm8_bn16_f32", "W2DI16_8", 8);
    emit_sk16_dec_ilp_bn16(&mut out, "sm120_w2_mxf4_sk16_dec_ilp_bm16_bn16_f32", "W2DI16_16", 16);
    emit_sk8_multi3_ilp_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_ilp_bm8_bn16_f32", "W2MI8_8", 8);
    emit_sk8_multi3_ilp_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_ilp_bm16_bn16_f32", "W2MI8_16", 16);
    emit_sk8_swiglu_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_cs_bm8_bn16_f32", "W2SC8_8", 8);
    emit_sk8_swiglu_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_swiglu_cs_bm16_bn16_f32", "W2SC8_16", 16);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk16_dec_cs_bm8_bn16_f32", "W2DC16_8", 8, 16, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk16_dec_cs_bm16_bn16_f32", "W2DC16_16", 16, 16, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk16_dec_cs_bm32_bn16_f32", "W2DC16_32", 32, 16, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_cs_bm8_bn16_f32", "W2DC8_8", 8, 8, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_cs_bm16_bn16_f32", "W2DC8_16", 16, 8, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_cs_bm32_bn16_f32", "W2DC8_32", 32, 8, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_dec_cs_bm64_bn16_f32", "W2DC8_64", 64, 8, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_pipe2_dec_cs_bm8_bn16_sk4_f32", "W2DC4_8", 8, 4, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_pipe2_dec_cs_bm16_bn16_sk4_f32", "W2DC4_16", 16, 4, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_pipe2_dec_cs_bm32_bn16_sk4_f32", "W2DC4_32", 32, 4, false);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_cs_bm8_bn16_f32", "W2MC8_8", 8, 8, true);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_cs_bm16_bn16_f32", "W2MC8_16", 16, 8, true);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_cs_bm32_bn16_f32", "W2MC8_32", 32, 8, true);
    emit_sk_dec_or_multi3_cs_bn16(&mut out, "sm120_w2_mxf4_sk8_multi3_cs_bm64_bn16_f32", "W2MC8_64", 64, 8, true);
    emit_sk8_swiglu_bn8_packed(&mut out, "sm120_w2_mxf4_sk8_swiglu_bn8_packed_bm8_f32", "W2SB8_8", 8);
    emit_sk8_swiglu_bn8_packed(&mut out, "sm120_w2_mxf4_sk8_swiglu_bn8_packed_bm16_f32", "W2SB8_16", 16);
    emit_sk8_swiglu_bn16_2wg_packed(&mut out, "sm120_w2_mxf4_sk8_swiglu_bn16_2wg_packed_bm8_f32", "W2S2W_8", 8);
    emit_sk8_swiglu_bn16_2wg_packed(&mut out, "sm120_w2_mxf4_sk8_swiglu_bn16_2wg_packed_bm16_f32", "W2S2W_16", 16);
    emit_sk8_swiglu_bn16_2wg_packed(&mut out, "sm120_w2_mxf4_sk8_swiglu_bn16_2wg_packed_bm32_f32", "W2S2W_32", 32);
    emit_gdn_wy_scan_v32_kernel(&mut out);
    emit_gdn_wy_scan_v16_kernel(&mut out);
    emit_prefill_dense64n64m_3s_ldm_w2(&mut out);
    emit_prefill_dense32n16m_3s_ldm_w2(&mut out);
    emit_prefill_dense128x128_3s_ldm_w2(&mut out);
    emit_prefill_swiglu128_3s_ldm_qout_w2(&mut out);
    emit_fp8_decode_fast_ktree_w2(&mut out);
    emit_q38_gdn_step_batched_pdl_w2(&mut out);
    emit_dflash2_gdn_verify_k_s0_w2(&mut out);
    emit_dflash2_gdn_verify_k_s0_w1_w2(&mut out);
    emit_dflash2_gdn_verify_k_bf16s_v32_w2(&mut out);
    emit_dflash2_gdn_verify_k_bf16s_w1_w2(&mut out);
    emit_dflash2_gen_sliding_gqa_gqa4_w2(&mut out);
    emit_flash_64q32k_lpt_w2(&mut out);
    out
}
