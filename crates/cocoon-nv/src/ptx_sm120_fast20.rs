//! Arena B V20 Wide-Batch Speculative Verify & Multi-Stream Domination Suite (`ptx_sm120_fast20.rs`):
//!  1. `sm120_nvfp4_smem_zstc_dec_bm16_bn16_sk4_f32`    (`BM=16`, `16 KiB` SMEM, 2x fewer weight reads for `M=9..16`)
//!  2. `sm120_nvfp4_smem_zstc_swiglu_bm16_bn16_sk4_f32` (`BM=16`, `16 KiB` SMEM, fused Gate+Up+SwiGLU + optional scalar)
//!  3. `sm120_nvfp4_smem_zstc_multi3_bm16_bn16_sk4_f32` (`BM=16`, `16 KiB` SMEM, 1-launch fused 2/3-matrix decode)
//!  4. `sm120_nvfp4_smem_zstc_dec_bm32_bn16_sk4_f32`    (`BM=32`, `32 KiB` SMEM, 4x fewer weight reads for `M=17..64`)
//!  5. `sm120_nvfp4_smem_zstc_swiglu_bm32_bn16_sk4_f32` (`BM=32`, `32 KiB` SMEM, fused Gate+Up+SwiGLU + optional scalar)
//!  6. `sm120_nvfp4_smem_zstc_multi3_bm32_bn16_sk4_f32` (`BM=32`, `32 KiB` SMEM, 1-launch fused 2/3-matrix decode)
//!
//! All 6 kernels reuse the exact 0-bank-conflict `s_x` swizzle involution (`(row + 8*t) & 3 == row & 3`),
//! exact `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` instructions, and exact 4-warp binary-tree
//! reduction `((w0 + w1) + (w2 + w3))` of `ptx_sm120_fast12.rs` (`bm8`), guaranteeing 0-ULP bit-identity
//! across `M = 1..64` (`BI64` invariant) on Blackwell (`sm_120a`/`sm_121a`), Ada (`sm_89`), and Ampere
//! (`sm_86`/`sm_80`), while halving (`BM=16`) or quartering (`BM=32`) dense NVFP4 weight DRAM reads during
//! `block_size=16` single-stream DFlash2 verification and `B=8` multi-stream batched decoding/verification.
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior `ptx_sm120_fast1..19` PTX module hashes 0-ULP untouched).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast20.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` from `[ptr + w*512]` into `d0..d3`.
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

/// Precompute 0-bank-conflict `s_x` store pointers (`%rd_sxs0`, `%rd_sxs1`), global load base
/// (`%rd_xld`), 8-row byte stride (`%rd_x8 = 8 * K * 4`), per-tile predicates (`%p_ld0..%p_ld{tiles-1}`),
/// MMA SMEM read base (`%rd_sx0`), and 3-bit XOR swizzle mask (`%r_swz`).
/// Note: `(row + 8*t) & 3 == row & 3`, so all M-tiles share the exact same swizzle mask and pointers
/// with a constant `+ t * 8192` byte offset.
fn emit_smem_sx_setup_bm(out: &mut String, tiles: usize) {
    out.push_str(
        "    shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
         \x20   cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5;\n",
    );
    for t in 0..tiles {
        if t == 0 {
            out.push_str("    setp.lt.u32 %p_ld0, %r34, %r24;\n");
        } else {
            let off = t * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r34, {off}; setp.lt.u32 %p_ld{t}, %r36, %r24;"
            );
        }
    }
    out.push_str(
        "    add.u32 %r36, %r6, %r34;\n\
         \x20   mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
         \x20   add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
         \x20   and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
         \x20   shl.b32 %r34, %r34, 10;\n\
         \x20   mov.u64 %rd26, s_x;\n\
         \x20   shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
         \x20   xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
         \x20   shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
         \x20   shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
         \x20   cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
         \x20   and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n",
    );
}

/// Emit cooperative coalesced load of `(tiles*8) x 512` f32 activations into `s_x` (f16x2) for K-block `%r25`.
fn emit_smem_sx_load_bm(out: &mut String, tiles: usize) {
    out.push_str("    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n");
    for t in 0..tiles {
        if t > 0 {
            out.push_str("    add.u64 %rd24, %rd24, %rd_x8;\n");
        }
        let tile_smem = t * 8192;
        for s in 0..8usize {
            let g_off = s * 256;
            let s_off = tile_smem + s * 128;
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
    out.push_str("    bar.sync 0;\n");
}

/// Emit 8 zero-bank-conflict SMEM-fed `m16n8k16.f32.f16.f16.f32` substeps sharing each unpacked
/// NVFP4 weight fragment `%ma0..%ma3` across all `tiles` M-tiles (`0-ULP` == `fast12` `bm8`).
fn emit_smem_zstc_substeps_bm(out: &mut String, acc_prefix: &str, tiles: usize) {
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
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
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
        for t in 0..tiles {
            let off = t * 8192;
            let b = t * 4;
            let tuple = format!(
                "{{{p}{b0}, {p}{b1}, {p}{b2}, {p}{b3}}}",
                p = acc_prefix,
                b0 = b,
                b1 = b + 1,
                b2 = b + 2,
                b3 = b + 3
            );
            let _ = writeln!(
                out,
                "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26 + {off}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {tuple};"
            );
        }
    }
}

/// Emit `sm120_nvfp4_smem_zstc_dec_bm{bm}_bn16_sk4_f32` (`bm` in `{16, 32}`).
fn emit_dec_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 16 { 4 } else { 5 };
    let sx_bytes = tiles * 8192;
    let acc_count = tiles * 4;
    let lbl = format!("SD20_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_nvfp4_smem_zstc_dec_bm{bm}_bn16_sk4_f32(\n\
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
         \x20   .shared .align 16 .b8 s_x[{sx_bytes}];\n\
         \x20   .reg .pred %p<12>, %p_ld<{tiles}>;\n\
         \x20   .reg .b16  %hsa, %hsb;\n\
         \x20   .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
         \x20   .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
         \x20   .reg .u64  %rd<28>, %rd_xld, %rd_x8, %rd_sxs<2>, %rd_sx0;\n\
         \x20   .reg .f32  %fa<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_w];\n\
         \x20   ld.param.u64 %rd2, [p_s];\n\
         \x20   ld.param.f32 %fsc2, [p_scale2];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u64 %rd4, [p_accum_scale];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
         \x20   shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
         \x20   shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
         \x20   shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;"
    );
    emit_smem_sx_setup_bm(out, tiles);
    out.push_str("    shr.u32 %r15, %r12, 9;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r25, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RED;"
    );
    emit_smem_sx_load_bm(out, tiles);
    out.push_str(
        "    shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
         \x20   add.u64 %rd20, %rd20, %rd16;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
         \x20   add.u64 %rd19, %rd19, %rd17;\n\
         \x20   @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps_bm(out, "%fa", tiles);
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   add.u32 %r25, %r25, 1;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd8, s_x;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    for t in 0..tiles {
        let off = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd9 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   setp.ne.u64 %p5, %rd4, 0;\n\
         \x20   shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce(out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20   mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
         \x20   shl.b32 %r26, %r1, 3; shl.b32 %r28, %r4, 1; add.u32 %r28, %r26, %r28;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_{lbl}_S0;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_{lbl}_S0:\n\
         \x20   @%p9  st.global.f32 [%rd11], %fa0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @!%p5 bra L_{lbl}_S1;\n\
         \x20   cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
         \x20   @%p9  ld.global.f32 %fx1, [%rd11];      @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         \x20   @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_{lbl}_S1:\n\
         \x20   @%p9  st.global.f32 [%rd11], %fa1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// Emit `sm120_nvfp4_smem_zstc_swiglu_bm{bm}_bn16_sk4_f32` (`bm` in `{16, 32}`).
fn emit_swiglu_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 16 { 4 } else { 5 };
    let sx_bytes = tiles * 8192;
    let acc_count = tiles * 4;
    let up_off = tiles * 2048;
    let lbl = format!("SS20_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_nvfp4_smem_zstc_swiglu_bm{bm}_bn16_sk4_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_wg,\n\
         \x20   .param .u64 p_sg,\n\
         \x20   .param .f32 p_s2g,\n\
         \x20   .param .u64 p_wu,\n\
         \x20   .param .u64 p_su,\n\
         \x20   .param .f32 p_s2u,\n\
         \x20   .param .u64 p_out,\n\
         \x20   .param .u64 p_w_scalar_bf16,\n\
         \x20   .param .u64 p_out_scalar,\n\
         \x20   .param .u32 p_M,\n\
         \x20   .param .u32 p_I,\n\
         \x20   .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_x[{sx_bytes}];\n\
         \x20   .reg .pred %p<12>, %p_ld<{tiles}>, %p_sc;\n\
         \x20   .reg .b16  %hsa, %hsb;\n\
         \x20   .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
         \x20   .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
         \x20   .reg .u64  %rd<28>, %rd_xld, %rd_x8, %rd_sxs<2>, %rd_sx0;\n\
         \x20   .reg .f32  %fg<{acc_count}>, %fu<{acc_count}>, %fs<8>, %fw<8>, %fx<8>, %ft<4>, %fsg, %fsu;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
         \x20   ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
         \x20   ld.param.u64 %rd3, [p_out];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
         \x20   setp.ge.u32 %p_sc, %r5, %r11;\n\
         \x20   @%p_sc bra L_{lbl}_SCALAR;\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd14, %rd14, %rd8;\n\
         \x20   add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd15, %rd15, %rd8;\n\
         \x20   add.u64 %rd6, %rd2, %rd15; add.u64 %rd18, %rd22, %rd15;\n\
         \x20   shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;"
    );
    emit_smem_sx_setup_bm(out, tiles);
    out.push_str("    shr.u32 %r15, %r12, 9;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0; mov.f32 %fu{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r25, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RED;"
    );
    emit_smem_sx_load_bm(out, tiles);
    out.push_str(
        "    // Gate\n\
         \x20   shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
         \x20   add.u64 %rd20, %rd20, %rd16;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
         \x20   add.u64 %rd19, %rd19, %rd17;\n\
         \x20   @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps_bm(out, "%fg", tiles);
    out.push_str(
        "    // Up (reuses s_x in SMEM -- zero extra global X traffic!)\n\
         \x20   shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
         \x20   add.u64 %rd20, %rd20, %rd16;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd18, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
         \x20   add.u64 %rd19, %rd19, %rd17;\n\
         \x20   @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps_bm(out, "%fu", tiles);
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   add.u32 %r25, %r25, 1;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd8, s_x;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    for t in 0..tiles {
        let goff = t * 2048;
        let uoff = up_off + t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd9 + {goff}], {{%fg{}, %fg{}, %fg{}, %fg{}}};\n\
             \x20   st.shared.v4.f32 [%rd9 + {uoff}], {{%fu{}, %fu{}, %fu{}, %fu{}}};",
            b,
            b + 1,
            b + 2,
            b + 3,
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce(out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
         \x20   mul.rn.f32 %fg2, %fg2, %fsg; mul.rn.f32 %fg3, %fg3, %fsg;\n\
         \x20   add.u64 %rd10, %rd10, {up_off};"
    );
    emit_sk4_tree_reduce(out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
         \x20   mul.rn.f32 %fu2, %fu2, %fsu; mul.rn.f32 %fu3, %fu3, %fsu;\n\
         \x20   mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
         \x20   mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
         \x20   mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;\n\
         \x20   mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;\n\
         \x20   shl.b32 %r26, %r1, 3; shl.b32 %r28, %r4, 1; add.u32 %r28, %r26, %r28;\n\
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
         L_{lbl}_SCALAR:\n\
         \x20   ld.param.u64 %rd4, [p_w_scalar_bf16];\n\
         \x20   ld.param.u64 %rd5, [p_out_scalar];\n\
         \x20   setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
         \x20   mov.u32 %r27, 0;\n\
         L_{lbl}_CH:\n\
         \x20   setp.ge.u32 %p0, %r27, %r24; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r28, %r24, %r27; min.u32 %r28, %r28, 8;\n\
         \x20   add.u32 %r29, %r6, %r27;"
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    shl.b32 %r18, %r0, 3;\n\
         \x20   mul.wide.u32 %rd7, %r29, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_{lbl}_SCL:\n\
         \x20   setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_{lbl}_SCRED;\n\
         \x20   cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
         \x20   ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd15];\n\
         \x20   shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
         \x20   shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
         \x20   shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
         \x20   shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
         \x20   shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r28; @!%p2 bra L_{lbl}_SCN;");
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
         \x20   mov.u64 %rd8, s_x; setp.eq.u32 %p3, %r2, 0;"
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r28; @!%p2 bra L_{lbl}_SCSYNC;");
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
         \x20   setp.ge.u32 %p4, %r0, %r28; @%p4 bra L_{lbl}_SCNEXT;\n\
         \x20   shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
         \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd9];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
         \x20   mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
         \x20   add.u32 %r26, %r29, %r0; cvt.u64.u32 %rd11, %r26; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
         \x20   st.global.f32 [%rd11], %ft0;\n\
         L_{lbl}_SCNEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r27, %r27, 8; bra L_{lbl}_CH;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

/// Emit `sm120_nvfp4_smem_zstc_multi3_bm{bm}_bn16_sk4_f32` (`bm` in `{16, 32}`).
fn emit_multi3_kernel(out: &mut String, bm: usize) {
    let tiles = bm / 8;
    let m_shift = if bm == 16 { 4 } else { 5 };
    let sx_bytes = tiles * 8192;
    let acc_count = tiles * 4;
    let lbl = format!("SM20_{bm}");

    let _ = writeln!(
        out,
        ".visible .entry sm120_nvfp4_smem_zstc_multi3_bm{bm}_bn16_sk4_f32(\n\
         \x20   .param .u64 p_x,\n\
         \x20   .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
         \x20   .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
         \x20   .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
         \x20   .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {{\n\
         \x20   .shared .align 16 .b8 s_x[{sx_bytes}];\n\
         \x20   .reg .pred %p<12>, %p_ld<{tiles}>;\n\
         \x20   .reg .b16  %hsa, %hsb;\n\
         \x20   .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
         \x20   .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
         \x20   .reg .u64  %rd<28>, %rd_xld, %rd_x8, %rd_sxs<2>, %rd_sx0;\n\
         \x20   .reg .f32  %fa<{acc_count}>, %fx<8>, %fsc2;\n\
         \x20   ld.param.u64 %rd0, [p_x];\n\
         \x20   ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
         \x20   ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
         \x20   mov.u32 %r32, %ctaid.x;\n\
         \x20   setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_{lbl}_M0;\n\
         \x20   sub.u32 %r32, %r32, %r30;\n\
         \x20   setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_{lbl}_M1;\n\
         \x20   sub.u32 %r32, %r32, %r31;\n\
         \x20   ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
         \x20   bra L_{lbl}_SEL;\n\
         L_{lbl}_M0:\n\
         \x20   ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
         \x20   bra L_{lbl}_SEL;\n\
         L_{lbl}_M1:\n\
         \x20   ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_{lbl}_SEL:\n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
         \x20   shl.b32 %r5, %r32, 4;\n\
         \x20   mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, {m_shift};\n\
         \x20   setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_{lbl}_EXIT;\n\
         \x20   sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, {bm};\n\
         \x20   add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
         \x20   shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
         \x20   mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
         \x20   shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
         \x20   shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
         \x20   mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
         \x20   shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
         \x20   shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
         \x20   shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;"
    );
    emit_smem_sx_setup_bm(out, tiles);
    out.push_str("    shr.u32 %r15, %r12, 9;\n");
    for i in 0..acc_count {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "    mov.u32 %r25, 0;\n\
         L_{lbl}_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_{lbl}_RED;"
    );
    emit_smem_sx_load_bm(out, tiles);
    out.push_str(
        "    shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
         \x20   add.u64 %rd20, %rd20, %rd16;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
         \x20   shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
         \x20   mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
         \x20   @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
         \x20   add.u64 %rd19, %rd19, %rd17;\n\
         \x20   @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
         \x20   // @E4M3X2_F16X2 %hsa %sca\n\
         \x20   // @E4M3X2_F16X2 %hsb %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_smem_zstc_substeps_bm(out, "%fa", tiles);
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   add.u32 %r25, %r25, 1;\n\
         \x20   bra L_{lbl}_KB;\n\
         L_{lbl}_RED:\n\
         \x20   mov.u64 %rd8, s_x;\n\
         \x20   shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;"
    );
    for t in 0..tiles {
        let off = t * 2048;
        let b = t * 4;
        let _ = writeln!(
            out,
            "    st.shared.v4.f32 [%rd9 + {off}], {{%fa{}, %fa{}, %fa{}, %fa{}}};",
            b,
            b + 1,
            b + 2,
            b + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ge.u32 %p2, %r1, {tiles}; @%p2 bra L_{lbl}_EXIT;\n\
         \x20   shl.b32 %r26, %r1, 11; add.u32 %r26, %r26, %r27;\n\
         \x20   cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;"
    );
    emit_sk4_tree_reduce(out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    let _ = writeln!(
        out,
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
         \x20   mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
         \x20   shl.b32 %r26, %r1, 3; shl.b32 %r28, %r4, 1; add.u32 %r28, %r26, %r28;\n\
         \x20   setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11], %fa0;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
         \x20   add.u32 %r28, %r28, 1;\n\
         \x20   setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_{lbl}_EXIT;\n\
         \x20   add.u32 %r29, %r6, %r28;\n\
         \x20   mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
         \x20   shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
         \x20   @%p9  st.global.f32 [%rd11], %fa1;\n\
         \x20   @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_{lbl}_EXIT:\n\
         \x20   ret;\n}}\n"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(128 * 1024);
    emit_dec_kernel(&mut out, 16);
    emit_swiglu_kernel(&mut out, 16);
    emit_multi3_kernel(&mut out, 16);
    emit_dec_kernel(&mut out, 32);
    emit_swiglu_kernel(&mut out, 32);
    emit_multi3_kernel(&mut out, 32);
    out
}

/// Build native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) PTX using hardware `cvt.rn.f16x2.e2m1x2` & `e4m3x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_body();
    let mut out = String::with_capacity(raw.len() + 16384);
    let _ = writeln!(out, ".version 8.7\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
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

/// Build portable SM80+ (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`) PTX using fast bitwise `prmt` FP4/E4M3 unpack.
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_body();
    let mut pre = String::with_capacity(raw.len() + 16384);
    pre.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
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
