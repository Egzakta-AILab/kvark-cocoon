//! cycle3-r104 (Controller Note 4 #17): Ampere sm_86 fast29 (v4) kernels (100% 0-ULP == fast28/r103).
//! Immutable append-only PTX module so all committed cycle3-r103 evidence PTX hashes stay valid.
//! Never loaded on sm_89 / sm_90 / sm_120 / sm_121.
use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast29.rs")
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

/// 0-bank-conflict `s_x[8192]` setup for 128-thread CTA (8 rows x 512 f16/bf16).
fn emit_smem_sx128_setup(out: &mut String) {
    out.push_str(
        "    shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
         \x20   setp.lt.u32 %p_ld, %r34, %r24;\n\
         \x20   add.u32 %r36, %r6, %r34;\n\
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

/// Cooperative load of 8x512 f32 -> f16x2 (or bf16x2) into `s_x[8192]` for 128 threads at K-block `kb_reg`.
fn emit_smem_sx128_load(out: &mut String, kb_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;"
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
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
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_smem_bn8_substeps(out: &mut String, w_base: usize, hs: &str, acc_tuple: &str) {
    let _ = writeln!(
        out,
        "    // @E4M3X2_F16X2 {hs} %sca\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
    );
}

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

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1a. sm86_nvfp4_dec_1tile_bn16_gz_f32
    //     1-tile-per-CTA grid.z split-K NVFP4 decode (`K = gz * 512`, e.g. K=4096 -> gz=8 -> 1,024 CTAs!).
    //     ZERO K-loop, 8 KiB SMEM (s_x reused as s_red), hoisted W+S BEFORE s_x load!
    //     Writes coalesced `d_part[(bz * M + m) * N + n]`.
    //     Grid: (ceil(N/16), ceil(M/8), K/512), Block: (128, 1, 1).
    // ========================================================================

    // ========================================================================
    // 6. sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v4_f32 (v4: hoisted tile0 + 2-bank ping-pong prefetch!)
    //    4x fewer CTAs (grid=(H/64, grid_y, 1)), hoists tile0 W+S BEFORE X loads and software-pipelines
    //    tile t+1 W+S into alternate bank %rwn/%hsna BEFORE tile t MMAs! <= 64 regs (66.7% occ), 0-ULP == fast19!
    // ========================================================================
    let emit_moe_xb_substeps = |out: &mut String, w_pfx: &str, acc: &str| {
        for sub in 0..8usize {
            let wa = format!("{w_pfx}{}", sub >> 1);
            let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let (xb0, xb1) = (sub * 2, sub * 2 + 1);
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
                );
            }
        }
    };

    out.push_str(
        ".visible .entry sm86_nvfp4_moe_ptrtbl_zstc_down_bn64_v4_f32(\n\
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
             .reg .b16  %hsa0, %hsa1, %hsna0, %hsna1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rwn<8>, %rt<3>;\n\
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
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN28_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN28_EXIT;\n\
             setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_MDN28_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN28_BASE_OK;\n\
         L_MDN28_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN28_EXIT;\n\
         L_MDN28_BASE_OK:\n\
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
         L_MDN28_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN28_EXIT;\n\
             // Hoist tile 0 W+S DRAM loads BEFORE X loads so tile 0 arrives in parallel with X!\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +    0];\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 2048];\n\
             ld.global.nc.b16 %hsa0, [%rd6 +   0];\n\
             ld.global.nc.b16 %hsa1, [%rd6 + 256];\n\
             add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN28_XLD;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shl.b32 %r18, %r4, 5; shl.b32 %r19, %r1, 7; add.u32 %r18, %r18, %r19;\n\
             mul.wide.u32 %rd7, %r17, 512; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN28_XLD:\n\
             mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
             mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
             mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @!%pr0 bra L_MDN28_TILES;\n",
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
    out.push_str("L_MDN28_TILES:\n");
    for tile in 0..4usize {
        let sr = tile * 2048;
        let (cw, ch0, ch1, nw, nh0, nh1) = if (tile & 1) == 0 {
            ("%rw", "%hsa0", "%hsa1", "%rwn", "%hsna0", "%hsna1")
        } else {
            ("%rwn", "%hsna0", "%hsna1", "%rw", "%hsa0", "%hsa1")
        };
        // Issue next tile DRAM loads BEFORE computing current tile's 8 MMAs!
        if tile < 3 {
            let nw0 = (tile + 1) * 4096;
            let nw8 = nw0 + 2048;
            let ns0 = (tile + 1) * 512;
            let ns8 = ns0 + 256;
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.u32 {{{nw}0, {nw}1, {nw}2, {nw}3}}, [%rd5 + {nw0}];\n\
                 \x20   ld.global.nc.v4.u32 {{{nw}4, {nw}5, {nw}6, {nw}7}}, [%rd5 + {nw8}];\n\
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
        emit_moe_xb_substeps(&mut out, cw, "{%fa0, %fa1, %fa2, %fa3}");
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
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN28_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw; mul.rn.f32 %fa2, %fa2, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa0;\n\
             st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN28_NEXT;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw; mul.rn.f32 %fa3, %fa3, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11 +  0], %fa1;\n\
             st.global.f32 [%rd11 + 32], %fa3;\n\
         L_MDN28_NEXT:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN28_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN28_T0;\n\
         L_MDN28_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 7a & 7b. sm86_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_v4_f32 (m<4)
    //        & sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_v4_f32 (m>=4)
    //    v4: Hoists Gate0 W+S BEFORE s_x staging AND software-pipelines Up0 / Gate1 / Up1
    //    into alternate bank %rwn/%hsn BEFORE current MMAs (hides 100% DRAM latency, 0-ULP == fast19!).
    // ========================================================================
    let emit_moe_sx_substeps = |out: &mut String, w_pfx: &str, acc: &str| {
        for sub in 0..8usize {
            let wa = format!("{w_pfx}{}", sub >> 1);
            let wb = format!("{w_pfx}{}", 4 + (sub >> 1));
            let is_hi = (sub & 1) != 0;
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let scb = if sub < 4 { "%scb0" } else { "%scb1" };
            let sx_off = sub * 256;
            let _ = writeln!(
                out,
                "    ld.shared.v2.b32 {{%mb0, %mb1}}, [%r_sxp + {sx_off}];"
            );
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   shr.u32 %r36, {wb}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                     \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                     \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                     \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
                );
            }
        }
    };

    for (kname, tag, bn_shift, ntiles) in [
        ("sm86_nvfp4_moe_ptrtbl_zstc_gu_bn16_lowreg_v4_f32", "G16", 4usize, 1usize),
        ("sm86_nvfp4_moe_ptrtbl_zstc_gu_bn32_lowreg_v4_f32", "G32", 5usize, 2usize),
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
                 .reg .b16  %hs0, %hs1, %hsn0, %hsn1;\n\
                 .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
                 .reg .u32  %r<40>, %rw<8>, %rwn<8>, %rt<3>, %r_sxp;\n\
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
                 setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_M{tag}_EXIT;\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
                 ld.global.nc.u32 %r10, [%rd8];\n\
                 setp.eq.u32 %p0, %r10, 0; @%p0 bra L_M{tag}_EXIT;\n\
                 setp.ne.u64 %p0, %rd20, 0; @%p0 bra L_M{tag}_PTRS;\n\
                 cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
                 bra L_M{tag}_BASE_OK;\n\
             L_M{tag}_PTRS:\n\
                 cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd20, %rd8;\n\
                 ld.global.nc.u64 %rd8, [%rd8];\n\
                 setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_M{tag}_EXIT;\n\
             L_M{tag}_BASE_OK:\n\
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
             L_M{tag}_T0:\n\
                 setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M{tag}_EXIT;\n\
                 add.u32 %r17, %r6, %r3; setp.lt.u32 %pr0, %r17, %r10;\n\
                 mov.u64 %rd7, %rd0;\n\
                 @!%pr0 bra L_M{tag}_XP_OK;\n\
                 cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
                 ld.global.nc.u32 %r17, [%rd9]; shr.u32 %r17, %r17, 3;\n\
                 mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
                 shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             L_M{tag}_XP_OK:\n\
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
             L_M{tag}_KB:\n\
                 setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M{tag}_RED;\n\
                 // Hoist Gate0 W+S DRAM loads BEFORE 8x X staging into s_x!\n\
                 shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd21, %r28; add.u64 %rd19, %rd5, %rd21;\n\
                 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd19];\n\
                 add.u64 %rd19, %rd19, %rd_w8;\n\
                 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd19];\n\
                 shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd22, %r28; add.u64 %rd19, %rd6, %rd22;\n\
                 ld.global.nc.b16 %hs0, [%rd19];\n\
                 add.u64 %rd19, %rd19, %rd_s8;\n\
                 ld.global.nc.b16 %hs1, [%rd19];\n\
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
        // Pipelined Gate0 -> Up0 (-> Gate1 -> Up1): prefetch next tile before computing current MMAs!
        // Stage 0: prefetch Up0 into %rwn/%hsn, then compute Gate0 (%rw/%hs)
        out.push_str(
            "    add.u64 %rd19, %rd26, %rd21;\n\
                 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
                 add.u64 %rd19, %rd19, %rd_w8;\n\
                 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
                 add.u64 %rd19, %rd27, %rd22;\n\
                 ld.global.nc.b16 %hsn0, [%rd19];\n\
                 add.u64 %rd19, %rd19, %rd_s8;\n\
                 ld.global.nc.b16 %hsn1, [%rd19];\n\
                 // @E4M3X2_F16X2 %hs0 %sca\n\
                 // @E4M3X2_F16X2 %hs1 %scb\n\
                 prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                 prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
        );
        emit_moe_sx_substeps(&mut out, "%rw", "{%fg0, %fg1, %fg2, %fg3}");
        if ntiles == 2 {
            // Prefetch Gate1 into %rw/%hs before Up0 MMAs!
            out.push_str(
                "    add.u64 %rd19, %rd5, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
                     add.u64 %rd19, %rd6, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hs1, [%rd19];\n",
            );
        }
        out.push_str(
            "    // @E4M3X2_F16X2 %hsn0 %sca\n\
                 // @E4M3X2_F16X2 %hsn1 %scb\n\
                 prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
                 prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
        );
        emit_moe_sx_substeps(&mut out, "%rwn", "{%fu0, %fu1, %fu2, %fu3}");
        if ntiles == 2 {
            // Prefetch Up1 into %rwn/%hsn before Gate1 MMAs!
            out.push_str(
                "    add.u64 %rd19, %rd26, %rd21; add.u64 %rd19, %rd19, %rd_w8; add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_w8;\n\
                     ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd19];\n\
                     add.u64 %rd19, %rd27, %rd22; add.u64 %rd19, %rd19, %rd_s8; add.u64 %rd19, %rd19, %rd_s8;\n\
                     ld.global.nc.b16 %hsn0, [%rd19];\n\
                     add.u64 %rd19, %rd19, %rd_s8;\n\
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
        }
        let _ = writeln!(
            out,
            "    add.u32 %r25, %r25, 4;\n\
                 bra L_M{tag}_KB;\n\
             L_M{tag}_RED:\n\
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
                     setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M{tag}_NEXT;\n\
                     cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n\
                     mov.u32 %r8, %r7;"
            );
        } else {
            let _ = writeln!(
                out,
                "    bar.sync 0;\n\
                     setp.ge.u32 %p2, %r1, 2; @%p2 bra L_M{tag}_NEXT;\n\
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
                 setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_M{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg0;\n\
                 st.global.f32 [%rd11 + 32], %fg2;\n\
                 add.u32 %r28, %r28, 1;\n\
                 setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_M{tag}_NEXT;\n\
                 cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
                 ld.global.nc.u32 %r29, [%rd11];\n\
                 mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r8; add.u64 %rd11, %rd11, %rd12;\n\
                 shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
                 st.global.f32 [%rd11 +  0], %fg1;\n\
                 st.global.f32 [%rd11 + 32], %fg3;\n\
             L_M{tag}_NEXT:\n\
                 add.u32 %r6, %r6, 8;\n\
                 setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_M{tag}_EXIT;\n\
                 bar.sync 0;\n\
                 bra L_M{tag}_T0;\n\
             L_M{tag}_EXIT:\n\
                 ret;\n}}\n\n"
        );
    }

    // ========================================================================
    // 11a & 11b. sm86_conv1d_silu_par_v4_f32 + sm86_conv1d_update_state_f32 (v4)
    //     Pure sm_80 2D parallel 4-channel v4.f32 conv1d+SiLU (-7.3 ms prefill on RTX 3090!).
    //     0-ULP bit-exact with q4_conv1d_silu_f32. Grid: (C/512, ceil(M/32), 1), Block: 128.
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_conv1d_silu_par_v4_f32(\n\
             .param .u64 p_in, .param .u64 p_state, .param .u64 p_w_bf16, .param .u64 p_out,\n\
             .param .u32 p_M,  .param .u32 p_C\n\
         )\n\
         {\n\
             .reg .pred %p<5>;\n\
             .reg .u32  %r<20>;\n\
             .reg .u64  %rd<20>;\n\
             .reg .f32  %fw<16>, %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fe<4>, %fy<4>, %fz<4>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_in]; ld.param.u64 %rd1, [p_state];\n\
             ld.param.u64 %rd2, [p_w_bf16]; ld.param.u64 %rd3, [p_out];\n\
             ld.param.u32 %r0,  [p_M]; ld.param.u32 %r1, [p_C];\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3; shl.b32 %r2, %r2, 2;\n\
             setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_CV86_EXIT;\n\
             mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 5;\n\
             setp.ge.u32 %p0, %r8, %r0; @%p0 bra L_CV86_EXIT;\n\
             cvt.u64.u32 %rd4, %r2;\n\
             shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;\n\
             ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 0];\n\
             shl.b32 %r19, %r4,  16; mov.b32 %fw0,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw4,  %r19;\n\
             shl.b32 %r19, %r5,  16; mov.b32 %fw8,  %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw12, %r19;\n\
             shl.b32 %r19, %r6,  16; mov.b32 %fw1,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw5,  %r19;\n\
             shl.b32 %r19, %r18, 16; mov.b32 %fw9,  %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw13, %r19;\n\
             ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 16];\n\
             shl.b32 %r19, %r4,  16; mov.b32 %fw2,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw6,  %r19;\n\
             shl.b32 %r19, %r5,  16; mov.b32 %fw10, %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw14, %r19;\n\
             shl.b32 %r19, %r6,  16; mov.b32 %fw3,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw7,  %r19;\n\
             shl.b32 %r19, %r18, 16; mov.b32 %fw11, %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw15, %r19;\n\
             add.u32 %r9, %r8, 32; min.u32 %r9, %r9, %r0;\n\
             cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; shl.b64 %rd16, %rd6, 1; shl.b64 %rd7, %rd4, 2;\n\
             setp.eq.u32 %p1, %r8, 0; @!%p1 bra L_CV86_HALO;\n\
             add.u64 %rd8, %rd1, %rd7;\n\
             ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;\n\
             ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;\n\
             ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];\n\
             bra L_CV86_RUN;\n\
         L_CV86_HALO:\n\
             sub.u32 %r10, %r8, 3;\n\
             mul.wide.u32 %rd8, %r10, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd7;\n\
             ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;\n\
             ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;\n\
             ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];\n\
         L_CV86_RUN:\n\
             mul.wide.u32 %rd10, %r8, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd7;\n\
             add.u64 %rd11, %rd0, %rd10; add.u64 %rd12, %rd3, %rd10; mov.u32 %r7, %r8;\n\
         L_CV86_LOOP2:\n\
             add.u32 %r17, %r7, 1; setp.ge.u32 %p2, %r17, %r9; @%p2 bra L_CV86_TAIL;\n\
             add.u64 %rd17, %rd11, %rd6;\n\
             ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];\n\
             ld.global.v4.f32 {%fe0, %fe1, %fe2, %fe3}, [%rd17];\n\
             mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;\n\
             mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;\n\
             mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;\n\
             mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;\n\
             mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;\n\
             mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;\n\
             mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;\n\
             mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;\n\
             st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};\n\
             mul.rn.f32 %fz0, %fb0, %fw0; fma.rn.f32 %fz0, %fc0, %fw4, %fz0; fma.rn.f32 %fz0, %fd0, %fw8,  %fz0; fma.rn.f32 %fz0, %fe0, %fw12, %fz0;\n\
             mul.rn.f32 %fz1, %fb1, %fw1; fma.rn.f32 %fz1, %fc1, %fw5, %fz1; fma.rn.f32 %fz1, %fd1, %fw9,  %fz1; fma.rn.f32 %fz1, %fe1, %fw13, %fz1;\n\
             mul.rn.f32 %fz2, %fb2, %fw2; fma.rn.f32 %fz2, %fc2, %fw6, %fz2; fma.rn.f32 %fz2, %fd2, %fw10, %fz2; fma.rn.f32 %fz2, %fe2, %fw14, %fz2;\n\
             mul.rn.f32 %fz3, %fb3, %fw3; fma.rn.f32 %fz3, %fc3, %fw7, %fz3; fma.rn.f32 %fz3, %fd3, %fw11, %fz3; fma.rn.f32 %fz3, %fe3, %fw15, %fz3;\n\
             mul.rn.f32 %ft0, %fz0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fz0, %fz0, %ft0;\n\
             mul.rn.f32 %ft1, %fz1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fz1, %fz1, %ft1;\n\
             mul.rn.f32 %ft2, %fz2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fz2, %fz2, %ft2;\n\
             mul.rn.f32 %ft3, %fz3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fz3, %fz3, %ft3;\n\
             add.u64 %rd18, %rd12, %rd6; st.global.v4.f32 [%rd18], {%fz0, %fz1, %fz2, %fz3};\n\
             mov.f32 %fa0, %fc0; mov.f32 %fa1, %fc1; mov.f32 %fa2, %fc2; mov.f32 %fa3, %fc3;\n\
             mov.f32 %fb0, %fd0; mov.f32 %fb1, %fd1; mov.f32 %fb2, %fd2; mov.f32 %fb3, %fd3;\n\
             mov.f32 %fc0, %fe0; mov.f32 %fc1, %fe1; mov.f32 %fc2, %fe2; mov.f32 %fc3, %fe3;\n\
             add.u64 %rd11, %rd11, %rd16; add.u64 %rd12, %rd12, %rd16; add.u32 %r7, %r7, 2;\n\
             bra L_CV86_LOOP2;\n\
         L_CV86_TAIL:\n\
             setp.ge.u32 %p2, %r7, %r9; @%p2 bra L_CV86_EXIT;\n\
             ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];\n\
             mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;\n\
             mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;\n\
             mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;\n\
             mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;\n\
             mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;\n\
             mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;\n\
             mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;\n\
             mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;\n\
             st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};\n\
         L_CV86_EXIT:\n\
             ret;\n}\n\n\
         .visible .entry sm86_conv1d_update_state_f32(\n\
             .param .u64 p_in, .param .u64 p_state, .param .u32 p_M, .param .u32 p_C\n\
         )\n\
         {\n\
             .reg .pred %p0; .reg .u32 %r<6>; .reg .u64 %rd<8>; .reg .f32 %f<4>;\n\
             ld.param.u64 %rd0, [p_in]; ld.param.u64 %rd1, [p_state];\n\
             ld.param.u32 %r0,  [p_M];  ld.param.u32 %r1,  [p_C];\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_CVU86_EXIT;\n\
             cvt.u64.u32 %rd2, %r1; shl.b64 %rd2, %rd2, 2;\n\
             cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2;\n\
             sub.u32 %r4, %r0, 3;\n\
             mul.wide.u32 %rd4, %r4, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; add.u64 %rd4, %rd4, %rd3;\n\
             add.u64 %rd5, %rd1, %rd3;\n\
             ld.global.nc.f32 %f0, [%rd4]; add.u64 %rd4, %rd4, %rd2;\n\
             ld.global.nc.f32 %f1, [%rd4]; add.u64 %rd4, %rd4, %rd2;\n\
             ld.global.nc.f32 %f2, [%rd4];\n\
             st.global.f32 [%rd5], %f0; add.u64 %rd5, %rd5, %rd2;\n\
             st.global.f32 [%rd5], %f1; add.u64 %rd5, %rd5, %rd2;\n\
             st.global.f32 [%rd5], %f2;\n\
         L_CVU86_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 12a, 12b, 12c. BM=128 Tiled S8-TC v3 MoE Prefill (v4, -40+ ms on RTX 3090!)
    //     Halves active expert tiles at M=2048 (523 -> ~260), halving weight DRAM reads
    //     and online FP4->S8 unpacks while staying 100% 0-ULP identical to s8tc_v2_moe!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_moe_bucket_p2_scan_tiles_m128_f32(\n\
             .param .u64 p_part, .param .u64 p_bucket_cnt, .param .u32 p_P\n\
         )\n\
         {\n\
             .shared .align 16 .u32 s_act[264];\n\
             .shared .align 16 .u32 s_ws[16];\n\
             .reg .pred %p<6>; .reg .u32 %r<26>; .reg .u64 %rd<12>;\n\
             ld.param.u64 %rd10, [p_part]; ld.param.u64 %rd0, [p_bucket_cnt]; ld.param.u32 %r23, [p_P];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r4, %r0, 5; and.b32 %r5, %r0, 31;\n\
             cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd2, %rd0, %rd1; add.u64 %rd11, %rd10, %rd1;\n\
             mov.u32 %r1, 0; mov.u32 %r24, 0;\n\
         L_P2M128_SCAN:\n\
             setp.ge.u32 %p0, %r24, %r23; @%p0 bra L_P2M128_SCAN_DN;\n\
             ld.global.u32 %r25, [%rd11]; st.global.u32 [%rd11], %r1; add.u32 %r1, %r1, %r25;\n\
             add.u64 %rd11, %rd11, 1024; add.u32 %r24, %r24, 1; bra L_P2M128_SCAN;\n\
         L_P2M128_SCAN_DN:\n\
             st.global.u32 [%rd2], %r1;\n\
             mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1; mov.u32 %r2, 0xffffffff; st.shared.u32 [%rd4], %r2;\n\
             setp.gt.u32 %p0, %r1, 0; vote.sync.ballot.b32 %r2, %p0, 0xffffffff; popc.b32 %r3, %r2;\n\
             mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1; and.b32 %r6, %r2, %r6; popc.b32 %r6, %r6;\n\
             setp.eq.u32 %p1, %r5, 0;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             @%p1 st.shared.u32 [%rd5], %r3; bar.sync 0;\n\
             mov.u32 %r7, 0; mov.u32 %r8, 0;\n\
         L_P2M128_WSUM:\n\
             setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_P2M128_SCAT;\n\
             add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;\n\
             ld.shared.u32 %r9, [%rd5]; add.u32 %r7, %r7, %r9; add.u32 %r8, %r8, 1; bra L_P2M128_WSUM;\n\
         L_P2M128_SCAT:\n\
             add.u32 %r7, %r7, %r6; @!%p0 bra L_P2M128_WR1;\n\
             cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6; st.shared.u32 [%rd6], %r0;\n\
         L_P2M128_WR1:\n\
             bar.sync 0; ld.shared.u32 %r9, [%rd4]; st.global.u32 [%rd2 + 1024], %r9;\n\
             mov.u32 %r10, %r1;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;\n\
             setp.eq.u32 %p4, %r5, 31;\n\
             mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r10; bar.sync 0;\n\
             mov.u32 %r12, 0; mov.u32 %r8, 0;\n\
         L_P2M128_CWS:\n\
             setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_P2M128_CWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8]; add.u32 %r12, %r12, %r9; add.u32 %r8, %r8, 1; bra L_P2M128_CWS;\n\
         L_P2M128_CWD:\n\
             sub.u32 %r13, %r10, %r1; add.u32 %r13, %r13, %r12; st.global.u32 [%rd2 + 2048], %r13;\n\
             add.u32 %r14, %r1, 127; shr.u32 %r14, %r14, 7;\n\
             mov.u32 %r15, %r14;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;\n\
             bar.sync 0; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             @%p4 st.shared.u32 [%rd8], %r15; bar.sync 0;\n\
             mov.u32 %r16, 0; mov.u32 %r8, 0;\n\
         L_P2M128_TWS:\n\
             setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_P2M128_TWD;\n\
             cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;\n\
             ld.shared.u32 %r9, [%rd8]; add.u32 %r16, %r16, %r9; add.u32 %r8, %r8, 1; bra L_P2M128_TWS;\n\
         L_P2M128_TWD:\n\
             sub.u32 %r17, %r15, %r14; add.u32 %r17, %r17, %r16;\n\
             setp.eq.u32 %p5, %r0, 255; add.u32 %r18, %r17, %r14;\n\
             @%p5 st.global.u32 [%rd0 + 3072], %r18;\n\
             shl.b32 %r19, %r0, 16; add.u64 %rd9, %rd0, 4096; mov.u32 %r20, 0;\n\
         L_P2M128_EMIT:\n\
             setp.ge.u32 %p2, %r20, %r14; @%p2 bra L_P2M128_EXIT;\n\
             add.u32 %r21, %r17, %r20; or.b32 %r22, %r19, %r20;\n\
             cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;\n\
             st.global.u32 [%rd8], %r22; add.u32 %r20, %r20, 1; bra L_P2M128_EMIT;\n\
         L_P2M128_EXIT:\n\
             ret;\n}\n\n",
    );

    // Helper closures for BM=128 S8-TC v3 MoE (exact same arithmetic as fast18 s8tc_v2 -> 0-ULP!)
    let emit_e2m1_s8 = |out: &mut String, w16: &str, q: &str, qnz: &str, qsgn: &str, dst: &str| {
        let _ = writeln!(
            out,
            "    xor.b32 %r_ei, {w16}, {qsgn}; and.b32 %r_em, %r_ei, 0x7777;\n\
             \x20   prmt.b32 %r_em, %rc_m0, %rc_m1, %r_em; mul.lo.u32 %r_ep, %r_em, {q};\n\
             \x20   prmt.b32 %r_es, %rc_s0, %rc_s1, %r_ei; and.b32 %r_es, %r_es, {qnz};\n\
             \x20   mul.lo.u32 %r_ek, %r_es, 255; xor.b32 %r_ep, %r_ep, %r_ek; add.u32 %r_ep, %r_ep, %r_es;\n\
             \x20   mov.b32 {dst}, %r_ep;"
        );
    };
    let emit_unp_4sc = |out: &mut String, cur_s: &str, s_boff: usize, fs_out: &str| {
        let _ = writeln!(
            out,
            "    ld.shared.b32 %sc0, [{cur_s} + {s_boff}];\n\
             \x20   mov.b32 {{%he0, %he1}}, %sc0;\n\
             \x20   // @E4M3X2_F16X2 %he0 %hw0\n\
             \x20   // @E4M3X2_F16X2 %he1 %hw1\n\
             \x20   mov.b32 {{%he0, %he1}}, %hw0; cvt.f32.f16 %fs0, %he0; cvt.f32.f16 %fs1, %he1;\n\
             \x20   mov.b32 {{%he0, %he1}}, %hw1; cvt.f32.f16 %fs2, %he0; cvt.f32.f16 %fs3, %he1;\n\
             \x20   abs.f32 %fx0, %fs0; abs.f32 %fx1, %fs1; max.f32 %fmx, %fx0, %fx1;\n\
             \x20   abs.f32 %fx2, %fs2; abs.f32 %fx3, %fs3; max.f32 %fx4, %fx2, %fx3;\n\
             \x20   max.f32 %fmx, %fmx, %fx4;\n\
             \x20   setp.gt.f32 %p13, %fmx, 0.0; mov.f32 %finv, 0.0;\n\
             \x20   @%p13 rcp.approx.f32 %finv, %fmx;\n\
             \x20   mul.rn.f32 %finv, %finv, 0f41200000;\n\
             \x20   mul.rn.f32 {fs_out}, %fmx, 0f3D4CCCCD;\n\
             \x20   mul.rn.f32 %fq0, %fx0, %finv; cvt.rni.u32.f32 %q0, %fq0; min.u32 %q0, %q0, 10; setp.ne.u32 %p13, %q0, 0; selp.u32 %qn0, 0x01010101, 0, %p13; setp.lt.f32 %p13, %fs0, 0.0; selp.u32 %qs0, 0x8888, 0, %p13;\n\
             \x20   mul.rn.f32 %fq0, %fx1, %finv; cvt.rni.u32.f32 %q1, %fq0; min.u32 %q1, %q1, 10; setp.ne.u32 %p13, %q1, 0; selp.u32 %qn1, 0x01010101, 0, %p13; setp.lt.f32 %p13, %fs1, 0.0; selp.u32 %qs1, 0x8888, 0, %p13;\n\
             \x20   mul.rn.f32 %fq0, %fx2, %finv; cvt.rni.u32.f32 %q2, %fq0; min.u32 %q2, %q2, 10; setp.ne.u32 %p13, %q2, 0; selp.u32 %qn2, 0x01010101, 0, %p13; setp.lt.f32 %p13, %fs2, 0.0; selp.u32 %qs2, 0x8888, 0, %p13;\n\
             \x20   mul.rn.f32 %fq0, %fx3, %finv; cvt.rni.u32.f32 %q3, %fq0; min.u32 %q3, %q3, 10; setp.ne.u32 %p13, %q3, 0; selp.u32 %qn3, 0x01010101, 0, %p13; setp.lt.f32 %p13, %fs3, 0.0; selp.u32 %qs3, 0x8888, 0, %p13;"
        );
    };
    let emit_unp_wrow = |out: &mut String, cur_w: &str, w_boff: usize, m0: &str, m2: &str, m4: &str, m6: &str| {
        let w16 = w_boff + 16;
        let _ = writeln!(out, "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w_boff}];\n    prmt.b32 %r38, %u0, %u1, %r45;");
        emit_e2m1_s8(out, "%r38", "%q0", "%qn0", "%qs0", m0);
        let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
        emit_e2m1_s8(out, "%r38", "%q1", "%qn1", "%qs1", m2);
        let _ = writeln!(out, "    ld.shared.v4.u32 {{%u0, %u1, %u2, %u3}}, [{cur_w} + {w16}];\n    prmt.b32 %r38, %u0, %u1, %r45;");
        emit_e2m1_s8(out, "%r38", "%q2", "%qn2", "%qs2", m4);
        let _ = writeln!(out, "    prmt.b32 %r38, %u2, %u3, %r45;");
        emit_e2m1_s8(out, "%r38", "%q3", "%qn3", "%qs3", m6);
    };
    let emit_s8_mma = |out: &mut String, acc_pfx: &str, a: usize, x_boff: usize, xs_boff: usize| {
        let (a0, a1, a2, a3) = (a, a + 1, a + 2, a + 3);
        let _ = writeln!(
            out,
            "    ld.shared.v2.f32 {{%fsx0, %fsx1}}, [%r_cur_xs + {xs_boff}];\n\
             \x20   ld.shared.b32 %mb0, [%r_xb0 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb1 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%iz, %iz, %iz, %iz}};\n\
             \x20   ld.shared.b32 %mb0, [%r_xb2 + {x_boff}]; ld.shared.b32 %mb1, [%r_xb3 + {x_boff}];\n\
             \x20   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%id0, %id1, %id2, %id3}}, {{%ma4, %ma5, %ma6, %ma7}}, {{%mb0, %mb1}}, {{%id0, %id1, %id2, %id3}};\n\
             \x20   cvt.rn.f32.s32 %fd0, %id0; cvt.rn.f32.s32 %fd1, %id1; cvt.rn.f32.s32 %fd2, %id2; cvt.rn.f32.s32 %fd3, %id3;\n\
             \x20   mul.rn.f32 %fx4, %fs_g, %fsx0; fma.rn.f32 {acc_pfx}{a0}, %fd0, %fx4, {acc_pfx}{a0};\n\
             \x20   mul.rn.f32 %fx5, %fs_g, %fsx1; fma.rn.f32 {acc_pfx}{a1}, %fd1, %fx5, {acc_pfx}{a1};\n\
             \x20   mul.rn.f32 %fx4, %fs_h, %fsx0; fma.rn.f32 {acc_pfx}{a2}, %fd2, %fx4, {acc_pfx}{a2};\n\
             \x20   mul.rn.f32 %fx5, %fs_h, %fsx1; fma.rn.f32 {acc_pfx}{a3}, %fd3, %fx5, {acc_pfx}{a3};"
        );
    };

    // 12b. sm86_nvfp4_s8tc_v3_moe_gu_128m64n_k64_2s_tiled_f32
    let emit_mgu3_cp = |out: &mut String, kb: &str, stg: &str, tag: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 13;\n\
             \x20   add.u64 %rd13, %rd6,  %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd6b, %rd12;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
             \x20   @!%p10 bra L_S8MGU3_CPW_{tag};\n\
             \x20   shl.b32 %r40, {kb}, 5; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 11;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_swg_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_swu_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   shl.b32 %r40, {kb}, 2; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 9;\n\
             \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
             \x20   @!%p11 bra L_S8MGU3_CPW_{tag};\n\
             \x20   shl.b32 %r41, {stg}, 8;\n\
             \x20   add.u64 %rd13, %rd10, %rd12; add.u32 %r42, %r_swgs_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
             \x20   add.u64 %rd13, %rd11, %rd12; add.u32 %r42, %r_swus_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
             L_S8MGU3_CPW_{tag}:\n\
             \x20   cp.async.commit_group;"
        );
    };
    out.push_str(
        ".visible .entry sm86_nvfp4_s8tc_v3_moe_gu_128m64n_k64_2s_tiled_f32(\n\
             .param .u64 p_xq, .param .u64 p_xs, .param .u64 p_slab, .param .u64 p_ptrs,\n\
             .param .u64 p_scale2, .param .u64 p_pairs, .param .u64 p_cnt, .param .u64 p_act,\n\
             .param .u64 p_stride, .param .u32 p_off_gw, .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw, .param .u32 p_off_us, .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_wg[4096];\n\
             .shared .align 16 .b8 s_wu[4096];\n\
             .shared .align 16 .b8 s_wgs[512];\n\
             .shared .align 16 .b8 s_wus[512];\n\
             .shared .align 16 .u32 s_m[128];\n\
             .shared .align 16 .u32 s_orow[128];\n\
             .reg .pred %p<16>, %p_bm<8>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_swg_st, %r_swu_st, %r_sxs_st, %r_swgs_st, %r_swus_st;\n\
             .reg .u32 %r_sx_rd, %r_swg_rd, %r_swu_rd, %r_sxs_rd, %r_swgs_rd, %r_swus_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_wg, %r_cur_wu, %r_cur_wgs, %r_cur_wus, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd6b, %rdt<4>;\n\
             .reg .f32 %cg<32>, %cu<32>, %fd<4>, %fx<6>, %fs2g, %fs2u, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>, %ft;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MGU3_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 7;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MGU3_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MGU3_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r21, [%rdt0]; shr.u32 %r22, %r21, 3; shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_m;    add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r22;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
         L_S8MGU3_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MGU3_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0; bra L_S8MGU3_BOK;\n\
         L_S8MGU3_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0; ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MGU3_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; ld.global.nc.f32 %fs2u, [%rdt0 + 4];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shl.b32 %r26, %r35, 6;\n",
    );
    for bm in 0..8usize {
        let off = bm * 8;
        let _ = writeln!(out, "    add.u32 %r27, %r26, {off}; setp.lt.u32 %p_bm{bm}, %r27, %r10;");
    }
    out.push_str(
        "    shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r18, 0; mov.u32 %r24, s_m; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             mul.wide.u32 %rd6, %r18, %r12; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r25, %r14, 64;\n\
             setp.lt.u32 %p1, %r25, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r18, 0; @%p1 ld.shared.u32 %r18, [%r24 + 256];\n\
             mul.wide.u32 %rd6b, %r18, %r12; add.u64 %rd6b, %rd6b, %rdt0; add.u64 %rd6b, %rd0, %rd6b;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128; setp.lt.u32 %p11, %r0, 64;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_gw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             ld.param.u32 %r20, [p_off_uw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_st, %r22, %r20;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0; mov.u32 %r24, s_m; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_xs];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_gs]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd10, %rd2, %rdt2; add.u64 %rd10, %rd10, %rdt0;\n\
             ld.param.u32 %r20, [p_off_us]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd11, %rd2, %rdt2; add.u64 %rd11, %rd11, %rdt0;\n\
             shl.b32 %r20, %r0, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_st, %r22, %r20;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(out, "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;");
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 4; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5;\n\
             mov.u32 %r22, s_wg; add.u32 %r_swg_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wu; add.u32 %r_swu_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2;\n\
             mov.u32 %r22, s_wgs; add.u32 %r_swgs_rd, %r22, %r28;\n\
             mov.u32 %r22, s_wus; add.u32 %r_swus_rd, %r22, %r28;\n",
    );
    for i in 0..32usize {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_mgu3_cp(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0; bar.sync 0;\n\
         L_S8MGU3_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MGU3_COMP;\n",
    );
    emit_mgu3_cp(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MGU3_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,   %r_sx_rd,   %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs,  %r_sxs_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wg,  %r_swg_rd,  %r37;\n\
             shl.b32 %r37, %r36, 11; add.u32 %r_cur_wu,  %r_swu_rd,  %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wgs, %r_swgs_rd, %r37;\n\
             shl.b32 %r37, %r36,  8; add.u32 %r_cur_wus, %r_swus_rd, %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    emit_unp_4sc(&mut out, "%r_cur_wgs", 0, "%fs_g");
    emit_unp_wrow(&mut out, "%r_cur_wg", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unp_4sc(&mut out, "%r_cur_wgs", 32, "%fs_h");
    emit_unp_wrow(&mut out, "%r_cur_wg", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU3_GSK_{bm};");
        emit_s8_mma(&mut out, "%cg", bm * 4, bm * 512, bm * 32);
        let _ = writeln!(out, "L_S8MGU3_GSK_{bm}:");
    }
    emit_unp_4sc(&mut out, "%r_cur_wus", 0, "%fs_g");
    emit_unp_wrow(&mut out, "%r_cur_wu", 0, "%ma0", "%ma2", "%ma4", "%ma6");
    emit_unp_4sc(&mut out, "%r_cur_wus", 32, "%fs_h");
    emit_unp_wrow(&mut out, "%r_cur_wu", 256, "%ma1", "%ma3", "%ma5", "%ma7");
    for bm in 0..8usize {
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU3_USK_{bm};");
        emit_s8_mma(&mut out, "%cu", bm * 4, bm * 512, bm * 32);
        let _ = writeln!(out, "L_S8MGU3_USK_{bm}:");
    }
    out.push_str(
        "    @!%p12 bra L_S8MGU3_EPI;\n\
             cp.async.wait_group 0; bar.sync 0; mov.u32 %r30, %r32; bra L_S8MGU3_KL;\n\
         L_S8MGU3_EPI:\n\
             ld.param.u64 %rd14, [p_act];\n\
             shl.b32 %r36, %r35, 6;\n\
             shl.b32 %r37, %r34, 4; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n\
             add.u32 %r39, %r37, 8; setp.lt.u32 %p6, %r37, %r11; setp.lt.u32 %p7, %r39, %r11;\n",
    );
    for bm in 0..8usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MGU3_W_{bm}_DN;");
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
             \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MGU3_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c0}; @%p7 st.global.f32 [%rd12 + 32], %cg{c2};\n\
             \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MGU3_W_{bm}_DN;\n\
             \x20   shl.b32 %r41, %r40, 2; mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
             \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r37; add.u64 %rd12, %rd12, %rd13;\n\
             \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
             \x20   @%p6 st.global.f32 [%rd12 +  0], %cg{c1}; @%p7 st.global.f32 [%rd12 + 32], %cg{c3};\n\
             L_S8MGU3_W_{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_S8MGU3_EXIT:\n    ret;\n}\n\n");

    // 12c. sm86_nvfp4_s8tc_v3_moe_down_128m128n_k64_2s_tiled_f32
    let emit_mdn3_cp = |out: &mut String, kb: &str, stg: &str, tag: &str| {
        let _ = writeln!(
            out,
            "    shl.b32 %r40, {kb}, 6; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 13;\n\
             \x20   add.u64 %rd13, %rd6,  %rd12; add.u32 %r42, %r_sx_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42 +    0], [%rd13], 16, %r_szx0;\n\
             \x20   add.u64 %rd13, %rd6b, %rd12;\n\
             \x20   cp.async.cg.shared.global [%r42 + 4096], [%rd13], 16, %r_szx1;\n\
             \x20   shl.b32 %r40, {kb}, 5; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 12;\n\
             \x20   add.u64 %rd13, %rd7, %rd12; add.u32 %r42, %r_sw_st, %r41;\n\
             \x20   cp.async.cg.shared.global [%r42], [%rd13], 16, %r_szw;\n\
             \x20   @!%p10 bra L_S8MDN3_CPS_{tag};\n\
             \x20   shl.b32 %r40, {kb}, 2; cvt.u64.u32 %rd12, %r40;\n\
             \x20   shl.b32 %r41, {stg}, 9;\n\
             \x20   add.u64 %rd13, %rd8, %rd12; add.u32 %r42, %r_ss_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szws;\n\
             \x20   add.u64 %rd13, %rd9, %rd12; add.u32 %r42, %r_sxs_st, %r41;\n\
             \x20   cp.async.ca.shared.global [%r42], [%rd13], 4, %r_szxs;\n\
             L_S8MDN3_CPS_{tag}:\n\
             \x20   cp.async.commit_group;"
        );
    };
    out.push_str(
        ".visible .entry sm86_nvfp4_s8tc_v3_moe_down_128m128n_k64_2s_tiled_f32(\n\
             .param .u64 p_aq, .param .u64 p_as, .param .u64 p_slab, .param .u64 p_ptrs,\n\
             .param .u64 p_scale2, .param .u64 p_pairs, .param .u64 p_wts, .param .u64 p_cnt,\n\
             .param .u64 p_tmp, .param .u64 p_stride, .param .u32 p_off_dw, .param .u32 p_off_ds,\n\
             .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_xs[1024];\n\
             .shared .align 16 .b8 s_w[8192];\n\
             .shared .align 16 .b8 s_s[1024];\n\
             .shared .align 16 .u32 s_orow[128];\n\
             .shared .align 16 .f32 s_rw[128];\n\
             .reg .pred %p<16>, %p_bm<8>;\n\
             .reg .u32 %r<48>, %r_szx<2>, %r_szw, %r_szxs, %r_szws, %r_xo<4>;\n\
             .reg .u32 %r_sx_st, %r_sw_st, %r_ss_st, %r_sxs_st, %r_sx_rd, %r_sw_rd, %r_ss_rd, %r_sxs_rd;\n\
             .reg .u32 %r_cur_x, %r_cur_xs, %r_cur_w, %r_cur_s, %r_xb<4>;\n\
             .reg .u32 %q<4>, %qn<4>, %qs<4>, %r_ei, %r_em, %r_ep, %r_es, %r_ek, %rc_m0, %rc_m1, %rc_s0, %rc_s1;\n\
             .reg .s32 %id<4>, %iz;\n\
             .reg .u64 %rd<16>, %rd6b, %rdt<4>;\n\
             .reg .f32 %fa<64>, %fd<4>, %fx<6>, %fsc2, %fs_g, %fs_h, %fs<4>, %fmx, %finv, %fq0, %fsx<2>, %frw;\n\
             .reg .b16 %he0, %he1;\n\
             .reg .b32 %ma<8>, %mb<2>, %sc0, %hw<2>, %u<4>;\n\
             mov.u32 %rc_m0, 0x03020100; mov.u32 %rc_m1, 0x0C080604;\n\
             mov.u32 %rc_s0, 0x80808000; mov.u32 %rc_s1, 0x80808080;\n\
             mov.s32 %iz, 0;\n\
             ld.param.u64 %rd0, [p_cnt];\n\
             mov.u32 %r14, %ctaid.y;\n\
             ld.global.nc.u32 %r15, [%rd0 + 3072];\n\
             setp.ge.u32 %p0, %r14, %r15; @%p0 bra L_S8MDN3_EXIT;\n\
             add.u32 %r15, %r14, 1024; cvt.u64.u32 %rdt0, %r15; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r15, [%rdt0];\n\
             shr.u32 %r16, %r15, 16; and.b32 %r17, %r15, 65535; shl.b32 %r17, %r17, 7;\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r18, [%rdt0];\n\
             setp.ge.u32 %p0, %r17, %r18; @%p0 bra L_S8MDN3_EXIT;\n\
             sub.u32 %r10, %r18, %r17; min.u32 %r10, %r10, 128;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs]; ld.param.u64 %rd5, [p_wts]; ld.param.u32 %r19, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r16, %r19; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd5, %rd5, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_S8MDN3_MSYNC;\n\
             add.u32 %r20, %r17, %r0; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r21, [%rdt1];\n\
             add.u64 %rdt1, %rd5, %rdt0; ld.global.nc.f32 %frw, [%rdt1];\n\
             shl.b32 %r23, %r0, 2;\n\
             mov.u32 %r24, s_orow; add.u32 %r24, %r24, %r23; st.shared.u32 [%r24], %r21;\n\
             mov.u32 %r24, s_rw;   add.u32 %r24, %r24, %r23; st.shared.f32 [%r24], %frw;\n\
         L_S8MDN3_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab]; ld.param.u64 %rd3, [p_ptrs]; ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_S8MDN3_PTRS;\n\
             cvt.u64.u32 %rdt0, %r16; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0; bra L_S8MDN3_BOK;\n\
         L_S8MDN3_PTRS:\n\
             cvt.u64.u32 %rdt0, %r16; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0; ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_S8MDN3_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             mul.lo.u32 %r20, %r16, 3; add.u32 %r20, %r20, 2; cvt.u64.u32 %rdt0, %r20; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fsc2, [%rdt0];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I];\n\
             mov.u32 %r1, %r0; shr.u32 %r1, %r1, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             and.b32 %r34, %r1, 3; shr.u32 %r35, %r1, 2;\n\
             shl.b32 %r45, %r4, 1; mul.lo.u32 %r45, %r45, 0x0011; add.u32 %r45, %r45, 0x0010;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shl.b32 %r26, %r35, 6;\n",
    );
    for bm in 0..8usize {
        let off = bm * 8;
        let _ = writeln!(out, "    add.u32 %r27, %r26, {off}; setp.lt.u32 %p_bm{bm}, %r27, %r10;");
    }
    out.push_str(
        "    shr.u32 %r14, %r0, 2; and.b32 %r15, %r0, 3;\n\
             ld.param.u64 %rd0, [p_aq];\n\
             shl.b32 %r19, %r15, 4; cvt.u64.u32 %rdt0, %r19;\n\
             setp.lt.u32 %p1, %r14, %r10; selp.u32 %r_szx0, 16, 0, %p1;\n\
             mov.u32 %r18, 0; mov.u32 %r24, s_orow; shl.b32 %r23, %r14, 2; add.u32 %r24, %r24, %r23;\n\
             @%p1 ld.shared.u32 %r18, [%r24];\n\
             mul.wide.u32 %rd6, %r18, %r12; add.u64 %rd6, %rd6, %rdt0; add.u64 %rd6, %rd0, %rd6;\n\
             add.u32 %r25, %r14, 64;\n\
             setp.lt.u32 %p1, %r25, %r10; selp.u32 %r_szx1, 16, 0, %p1;\n\
             mov.u32 %r18, 0; @%p1 ld.shared.u32 %r18, [%r24 + 256];\n\
             mul.wide.u32 %rd6b, %r18, %r12; add.u64 %rd6b, %rd6b, %rdt0; add.u64 %rd6b, %rd0, %rd6b;\n\
             and.b32 %r20, %r14, 3; xor.b32 %r20, %r15, %r20; shl.b32 %r20, %r20, 4;\n\
             shl.b32 %r21, %r14, 6; add.u32 %r20, %r20, %r21; mov.u32 %r22, s_x; add.u32 %r_sx_st, %r22, %r20;\n\
             shr.u32 %r22, %r0, 1; and.b32 %r23, %r0, 1;\n\
             add.u32 %r24, %r5, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r13, %r12, 1; mul.wide.u32 %rdt0, %r24, %r13; shl.b32 %r19, %r23, 4; cvt.u64.u32 %rdt1, %r19; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %r20, [p_off_dw]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd7, %rd2, %rdt2; add.u64 %rd7, %rd7, %rdt0;\n\
             shl.b32 %r20, %r22, 5; add.u32 %r20, %r20, %r19; mov.u32 %r22, s_w; add.u32 %r_sw_st, %r22, %r20;\n\
             setp.lt.u32 %p10, %r0, 128;\n\
             add.u32 %r24, %r5, %r0; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 4, 0, %p2;\n\
             sub.u32 %r25, %r11, 1; min.u32 %r24, %r24, %r25;\n\
             shr.u32 %r25, %r12, 4; mul.wide.u32 %rdt0, %r24, %r25;\n\
             ld.param.u32 %r20, [p_off_ds]; cvt.u64.u32 %rdt2, %r20; add.u64 %rd8, %rd2, %rdt2; add.u64 %rd8, %rd8, %rdt0;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_s; add.u32 %r_ss_st, %r22, %r20;\n\
             setp.lt.u32 %p2, %r0, %r10; selp.u32 %r_szxs, 4, 0, %p2;\n\
             mov.u32 %r18, 0; mov.u32 %r24, s_orow; shl.b32 %r23, %r0, 2; add.u32 %r24, %r24, %r23;\n\
             @%p2 ld.shared.u32 %r18, [%r24];\n\
             ld.param.u64 %rd5, [p_as];\n\
             shr.u32 %r25, %r12, 6; mul.wide.u32 %rd9, %r18, %r25; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             shl.b32 %r20, %r0, 2; mov.u32 %r22, s_xs; add.u32 %r_sxs_st, %r22, %r20;\n\
             and.b32 %r26, %r3, 3; shl.b32 %r27, %r4, 2;\n",
    );
    for c in 0..4usize {
        let _ = writeln!(out, "    xor.b32 %r_xo{c}, %r26, {c}; shl.b32 %r_xo{c}, %r_xo{c}, 4; add.u32 %r_xo{c}, %r_xo{c}, %r27;");
    }
    out.push_str(
        "    shl.b32 %r26, %r35, 6; add.u32 %r26, %r26, %r3; shl.b32 %r26, %r26, 6;\n\
             mov.u32 %r22, s_x; add.u32 %r_sx_rd, %r22, %r26;\n\
             shl.b32 %r26, %r35, 6; shl.b32 %r27, %r4, 1; add.u32 %r26, %r26, %r27; shl.b32 %r26, %r26, 2;\n\
             mov.u32 %r22, s_xs; add.u32 %r_sxs_rd, %r22, %r26;\n\
             shl.b32 %r27, %r34, 5; add.u32 %r27, %r27, %r3;\n\
             shl.b32 %r28, %r27, 5; mov.u32 %r22, s_w; add.u32 %r_sw_rd, %r22, %r28;\n\
             shl.b32 %r28, %r27, 2; mov.u32 %r22, s_s; add.u32 %r_ss_rd, %r22, %r28;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str("    shr.u32 %r29, %r12, 6; mov.u32 %r30, 0; mov.u32 %r31, 0;\n");
    emit_mdn3_cp(&mut out, "%r30", "%r31", "PRO");
    out.push_str(
        "    cp.async.wait_group 0; bar.sync 0;\n\
         L_S8MDN3_KL:\n\
             add.u32 %r32, %r30, 1; setp.lt.u32 %p12, %r32, %r29; and.b32 %r33, %r32, 1;\n\
             @!%p12 bra L_S8MDN3_COMP;\n",
    );
    emit_mdn3_cp(&mut out, "%r32", "%r33", "LP");
    out.push_str(
        "L_S8MDN3_COMP:\n\
             and.b32 %r36, %r30, 1;\n\
             shl.b32 %r37, %r36, 13; add.u32 %r_cur_x,  %r_sx_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_xs, %r_sxs_rd, %r37;\n\
             shl.b32 %r37, %r36, 12; add.u32 %r_cur_w,  %r_sw_rd,  %r37;\n\
             shl.b32 %r37, %r36,  9; add.u32 %r_cur_s,  %r_ss_rd,  %r37;\n\
             add.u32 %r_xb0, %r_cur_x, %r_xo0; add.u32 %r_xb1, %r_cur_x, %r_xo1;\n\
             add.u32 %r_xb2, %r_cur_x, %r_xo2; add.u32 %r_xb3, %r_cur_x, %r_xo3;\n",
    );
    for bn in 0..2usize {
        let w_boff_g = bn * 16 * 32;
        let w_boff_h = w_boff_g + 8 * 32;
        let s_boff_g = bn * 16 * 4;
        let s_boff_h = s_boff_g + 8 * 4;
        emit_unp_4sc(&mut out, "%r_cur_s", s_boff_g, "%fs_g");
        emit_unp_wrow(&mut out, "%r_cur_w", w_boff_g, "%ma0", "%ma2", "%ma4", "%ma6");
        emit_unp_4sc(&mut out, "%r_cur_s", s_boff_h, "%fs_h");
        emit_unp_wrow(&mut out, "%r_cur_w", w_boff_h, "%ma1", "%ma3", "%ma5", "%ma7");
        for bm in 0..8usize {
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_S8MDN3_SK_{bn}_{bm};");
            emit_s8_mma(&mut out, "%fa", (bn * 8 + bm) * 4, bm * 512, bm * 32);
            let _ = writeln!(out, "L_S8MDN3_SK_{bn}_{bm}:");
        }
    }
    out.push_str(
        "    @!%p12 bra L_S8MDN3_EPI;\n\
             cp.async.wait_group 0; bar.sync 0; mov.u32 %r30, %r32; bra L_S8MDN3_KL;\n\
         L_S8MDN3_EPI:\n\
             ld.param.u64 %rd14, [p_tmp];\n\
             shl.b32 %r36, %r35, 6;\n\
             shl.b32 %r37, %r34, 5; add.u32 %r37, %r5, %r37; add.u32 %r37, %r37, %r3;\n",
    );
    for bn in 0..2usize {
        let n_off = bn * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r38, %r37, {n_off}; add.u32 %r39, %r38, 8;\n\
             \x20   setp.lt.u32 %p6, %r38, %r11; setp.lt.u32 %p7, %r39, %r11;"
        );
        for bm in 0..8usize {
            let m_off = bm * 8;
            let a = (bn * 8 + bm) * 4;
            let _ = writeln!(
                out,
                "    @!%p_bm{bm} bra L_S8MDN3_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r40, %r4, 1; add.u32 %r40, %r40, %r36; add.u32 %r40, %r40, {m_off};\n\
                 \x20   setp.lt.u32 %p8, %r40, %r10; @!%p8 bra L_S8MDN3_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a0}, %fa{a0}, %fx0; mul.rn.f32 %fa{a2}, %fa{a2}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a0}; @%p7 st.global.f32 [%rd12 + 32], %fa{a2};\n\
                 \x20   add.u32 %r40, %r40, 1; setp.lt.u32 %p9, %r40, %r10; @!%p9 bra L_S8MDN3_W_{bn}_{bm}_DN;\n\
                 \x20   shl.b32 %r41, %r40, 2;\n\
                 \x20   mov.u32 %r42, s_orow; add.u32 %r42, %r42, %r41; ld.shared.u32 %r43, [%r42];\n\
                 \x20   mov.u32 %r42, s_rw;   add.u32 %r42, %r42, %r41; ld.shared.f32 %frw, [%r42];\n\
                 \x20   mul.rn.f32 %fx0, %fsc2, %frw;\n\
                 \x20   mul.rn.f32 %fa{a1}, %fa{a1}, %fx0; mul.rn.f32 %fa{a3}, %fa{a3}, %fx0;\n\
                 \x20   mul.wide.u32 %rd12, %r43, %r11; cvt.u64.u32 %rd13, %r38; add.u64 %rd12, %rd12, %rd13;\n\
                 \x20   shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;\n\
                 \x20   @%p6 st.global.f32 [%rd12 +  0], %fa{a1}; @%p7 st.global.f32 [%rd12 + 32], %fa{a3};\n\
                 L_S8MDN3_W_{bn}_{bm}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("L_S8MDN3_EXIT:\n    ret;\n}\n\n");

    // ========================================================================
    // 13a, 13b, 13c. Single-Pass Last-CTA Deterministic Fused Reduce Kernels (v4)
    //     Eliminates 161 standalone reduce launches/token (81 hc + 40 out_proj + 40 rtr_shgu)!
    //     Ordering proof: producer warp0 `st.global` -> `membar.gl` -> `bar.sync 0` ->
    //     tid0 `atom.global.add.u32` (L2) -> last CTA resets counter to 0 -> `bar.sync 0` ->
    //     L2-coherent `ld.global.cg` deterministic fixed-order 0..SK-1 binary-tree reduce.
    //     100% 0-ULP bit-identical to 2-kernel v3 & 100% CUDA-Graph safe!
    // ========================================================================

    // 13a. sm86_nvfp4_dec_1tile_bn16_gz8_fused_f32 (Grid (N/16, ceil(M/8), 8), Block 128)
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn16_gz8_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fr<8>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D1TF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D1TF_SYNC;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D1TF_W0DONE;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D1TF_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D1TF_W0DONE:\n\
             membar.gl;\n\
         L_D1TF_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_D1TF_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_D1TF_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 7; @%p6 bra L_D1TF_EXIT;\n\
             // Last CTA (gz=8): 128 threads cover 8 rows x 16 cols in 1 parallel step!\n\
             shr.u32 %r35, %r0, 4; and.b32 %r36, %r0, 15;\n\
             setp.ge.u32 %p7, %r35, %r24; @%p7 bra L_D1TF_EXIT;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_D1TF_EXIT;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd14, %r10, %r11; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r38, %r11; cvt.u64.u32 %rd16, %r37; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd17, %rd3, %rd15;\n\
             ld.global.cg.f32 %fr0, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr1, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr2, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr3, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr4, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr5, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr6, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr7, [%rd17];\n\
             add.rn.f32 %fr0, %fr0, %fr1; add.rn.f32 %fr2, %fr2, %fr3;\n\
             add.rn.f32 %fr4, %fr4, %fr5; add.rn.f32 %fr6, %fr6, %fr7;\n\
             add.rn.f32 %fr0, %fr0, %fr2; add.rn.f32 %fr4, %fr4, %fr6;\n\
             add.rn.f32 %fr0, %fr0, %fr4;\n\
             ld.param.f32 %fsc2, [p_scale2]; mul.rn.f32 %fr0, %fr0, %fsc2;\n\
             ld.param.u64 %rd18, [p_out]; add.u64 %rd18, %rd18, %rd15;\n\
             ld.param.u64 %rd19, [p_accum_scale];\n\
             setp.eq.u64 %p9, %rd19, 0; @%p9 bra L_D1TF_ST;\n\
             cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;\n\
             ld.global.nc.f32 %fas, [%rd20];\n\
             ld.global.f32 %fo, [%rd18];\n\
             fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
         L_D1TF_ST:\n\
             st.global.f32 [%rd18], %fr0;\n\
         L_D1TF_EXIT:\n\
             ret;\n}\n\n",
    );

    // 13b. sm86_nvfp4_hc_down_inj_bn16_sk16_fused_f32 (Grid (17, ceil(M/8), 16), Block 128)
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn16_sk16_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_inj, %p_ld, %p_inv;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCDF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r25, %ctaid.z;\n\
             add.u32 %r33, %r11, %r30;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_sx128_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCDF_INJ;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19;\n\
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
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    emit_smem_bn16_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_HCDF_RED;\n\
         L_HCDF_INJ:\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r25, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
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
        "L_HCDF_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCDF_SYNC;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCDF_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCDF_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 6; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 512], %fa3;\n\
         L_HCDF_W0DONE:\n\
             membar.gl;\n\
         L_HCDF_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_HCDF_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 15;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_HCDF_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 15; @%p6 bra L_HCDF_EXIT;\n\
             // Last CTA (sk=16): exact 0-ULP sm86_hc_sk16_reduce_silu_f16_f32 with ld.global.cg!\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             setp.ge.u32 %p1, %r39, 16; @%p1 bra L_HCDF_RINJ;\n\
             shr.u32 %r41, %r0, 4; and.b32 %r42, %r0, 15;\n\
             shl.b32 %r43, %r39, 4; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_HCDF_PACK;\n\
             add.u32 %r12, %r6, %r41;\n\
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
             mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         L_HCDF_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_HCDF_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_HCDF_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_HCDF_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_HCDF_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_HCDF_EXIT;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r42;\n\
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
             cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.f32 [%rd15], %fv0;\n\
         L_HCDF_EXIT:\n\
             ret;\n}\n\n",
    );

    // 13c. sm86_fp8_rtr_nvfp4_shgu_shs_1tile_gz4_fused_f32 (Grid (nr/8+ish/8+1, ceil(M/8), 4), Block 128)
    out.push_str(
        ".visible .entry sm86_fp8_rtr_nvfp4_shgu_shs_1tile_gz4_fused_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8, .param .u64 p_sr_f32, .param .u64 p_outr, .param .u32 p_nr,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_outsh, .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16, .param .u64 p_outsc,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<44>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs<2>, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsc_b, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RSF_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z; mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 3; shr.u32 %r38, %r31, 3; add.u32 %r39, %r33, %r38;\n\
             shl.b32 %r40, %r31, 1; add.u32 %r40, %r40, %r30; add.u32 %r40, %r40, 1;\n\
             mul.lo.u32 %r41, %r25, %r10;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_RSF_RTR;\n\
             setp.lt.u32 %p2, %r32, %r39; @%p2 bra L_RSF_SHGU;\n\
             bra L_RSF_SCALAR;\n\
         L_RSF_RTR:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             shl.b32 %r5, %r32, 3; add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r30;\n\
             shl.b32 %r14, %r25, 2; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0; mov.f32 %fsc_b, 0.0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 16];\n\
             @%p9 ld.global.nc.f32 %fsc_b, [%rd6];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.bf16x2.f32");
    out.push_str("    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n");
    for sub in 0..8usize {
        let _ = writeln!(out, "    mov.b32 {{%he0, %he1}}, %rw{sub};\n    // @E4M3X2_F16X2 %he0 %ma0\n    // @E4M3X2_F16X2 %he1 %ma2");
        emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
        );
    }
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
             bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fg0, %fg1}; bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RSF_RTR_S;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RSF_RTR_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RSF_RTR_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
         L_RSF_RTR_W0:\n\
             membar.gl;\n\
         L_RSF_RTR_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RSF_RTR_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RSF_RTR_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RSF_EXIT;\n\
             // Last CTA (RTR): threads 0..63 cover 8 rows x 8 cols\n\
             setp.ge.u32 %p6, %r0, 64; @%p6 bra L_RSF_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             setp.ge.u32 %p7, %r14, %r24; @%p7 bra L_RSF_EXIT;\n\
             add.u32 %r16, %r5, %r15; setp.ge.u32 %p8, %r16, %r30; @%p8 bra L_RSF_EXIT;\n\
             add.u32 %r17, %r6, %r14;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r16; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             ld.param.u64 %rd18, [p_outr];\n\
             mul.wide.u32 %rd19, %r17, %r30; add.u64 %rd19, %rd19, %rd16; shl.b64 %rd19, %rd19, 2; add.u64 %rd18, %rd18, %rd19;\n\
             st.global.f32 [%rd18], %fg0;\n\
             ret;\n\
         L_RSF_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su];\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r31;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd20, %rd22, %rd15;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd25];\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p9 ld.global.nc.b16 %hsb, [%rd20];\n",
    );
    emit_smem_sx128_setup(&mut out);
    emit_smem_sx128_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str(
        "    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n",
    );
    emit_smem_bn8_substeps(&mut out, 0, "%hsa", "{%fg0, %fg1, %fg2, %fg3}");
    emit_smem_bn8_substeps(&mut out, 4, "%hsb", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_RSF_SH_S;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str("    add.u64 %rd10, %rd10, 1024;\n");
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RSF_SH_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             add.u32 %r18, %r30, %r7;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             cvt.u64.u32 %rd14, %r31; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd11, %rd14;\n\
             @%p9 st.global.f32 [%rd11], %fg0; @%p9 st.global.f32 [%rd15], %fu0;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_RSF_SH_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13; add.u64 %rd15, %rd15, %rd13;\n\
             @%p9 st.global.f32 [%rd11], %fg1; @%p9 st.global.f32 [%rd15], %fu1;\n\
         L_RSF_SH_W0:\n\
             membar.gl;\n\
         L_RSF_SH_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RSF_SH_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RSF_SH_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RSF_EXIT;\n\
             // Last CTA (SHGU): threads 0..63 reduce 8 rows x 8 cols Gate+Up+SwiGLU\n\
             setp.ge.u32 %p6, %r0, 64; @%p6 bra L_RSF_EXIT;\n\
             shr.u32 %r14, %r0, 3; and.b32 %r15, %r0, 7;\n\
             setp.ge.u32 %p7, %r14, %r24; @%p7 bra L_RSF_EXIT;\n\
             add.u32 %r16, %r5, %r15; setp.ge.u32 %p8, %r16, %r31; @%p8 bra L_RSF_EXIT;\n\
             add.u32 %r17, %r6, %r14; add.u32 %r18, %r30, %r16;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r18; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             cvt.u64.u32 %rd17, %r31; shl.b64 %rd17, %rd17, 2; add.u64 %rd18, %rd15, %rd17;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             ld.global.cg.f32 %fu0, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu1, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu2, [%rd18]; add.u64 %rd18, %rd18, %rd14;\n\
             ld.global.cg.f32 %fu3, [%rd18];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             add.rn.f32 %fu0, %fu0, %fu1; add.rn.f32 %fu2, %fu2, %fu3; add.rn.f32 %fu0, %fu0, %fu2;\n\
             ld.param.f32 %fsg, [p_s2g]; ld.param.f32 %fsu, [p_s2u];\n\
             mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fu0, %fu0, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             ld.param.u64 %rd19, [p_outsh];\n\
             mul.wide.u32 %rd20, %r17, %r31; cvt.u64.u32 %rd16, %r16; add.u64 %rd20, %rd20, %rd16; shl.b64 %rd20, %rd20, 2;\n\
             add.u64 %rd19, %rd19, %rd20; st.global.f32 [%rd19], %fg0;\n\
             ret;\n\
         L_RSF_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16]; setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_RSF_EXIT;\n\
             shl.b32 %r18, %r25, 9; shl.b32 %r19, %r0, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd15];\n\
             shl.b32 %r26, %rw0, 16; mov.b32 %fw0, %r26; and.b32 %r26, %rw0, 0xFFFF0000; mov.b32 %fw1, %r26;\n\
             shl.b32 %r26, %rw1, 16; mov.b32 %fw2, %r26; and.b32 %r26, %rw1, 0xFFFF0000; mov.b32 %fw3, %r26;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n\
             mul.wide.u32 %rd7, %r6, %r12; add.u64 %rd7, %rd7, %rd14; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n",
    );
    for r in 0..8usize {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RSF_SCRED;\n    add.u64 %rd7, %rd7, %rd16;");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};"
        );
    }
    out.push_str("L_RSF_SCRED:\n    mov.u64 %rd8, s_x; setp.eq.u32 %p3, %r2, 0;\n");
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RSF_SCSYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    out.push_str(
        "L_RSF_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_RSF_SC_W0;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r29, %r6, %r0; add.u32 %r29, %r29, %r41; sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %fx0;\n\
             membar.gl;\n\
         L_RSF_SC_W0:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_RSF_SC_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_RSF_SC_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_RSF_EXIT;\n\
             setp.ge.u32 %p7, %r0, %r24; @%p7 bra L_RSF_EXIT;\n\
             ld.param.u64 %rd19, [p_outsc]; setp.eq.u64 %p8, %rd19, 0; @%p8 bra L_RSF_EXIT;\n\
             add.u32 %r17, %r6, %r0; sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd14, %r10, %r40; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r17, %r40; cvt.u64.u32 %rd16, %r18; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd15, %rd3, %rd15;\n\
             ld.global.cg.f32 %fg0, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg1, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg2, [%rd15]; add.u64 %rd15, %rd15, %rd14;\n\
             ld.global.cg.f32 %fg3, [%rd15];\n\
             add.rn.f32 %fg0, %fg0, %fg1; add.rn.f32 %fg2, %fg2, %fg3; add.rn.f32 %fg0, %fg0, %fg2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             cvt.u64.u32 %rd20, %r17; shl.b64 %rd20, %rd20, 2; add.u64 %rd19, %rd19, %rd20;\n\
             st.global.f32 [%rd19], %ft0;\n\
         L_RSF_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

pub fn build_sm86_fast29_ptx(cc_major: u32, cc_minor: u32) -> String {
    let body = build_body();
    let mut expanded = String::with_capacity(body.len() + 32768);
    let _ = writeln!(expanded, ".version 8.0\n.target sm_80\n.address_size 64\n");
    for line in body.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                expanded,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        expanded.push_str(line);
        expanded.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&expanded, cc_major, cc_minor)
}
