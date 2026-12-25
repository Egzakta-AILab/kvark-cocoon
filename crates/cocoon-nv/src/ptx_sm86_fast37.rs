//! Ampere `sm_86` fast37 decode_b8 0-ULP PTX suite (`cycle3-r114`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 100% untouched.
//!
//! 1. `sm86_nvfp4_smem_bn64_multi3_sk4_f32`:
//!    - Upgrades `sm86_nvfp4_smem_bn32_multi3_sk4_f32` (`#2` decode_b8 kernel at `0.959 ms`, `384` CTAs)
//!      to `BN=64` (2 warp-quads × 2 N-tiles = 64 cols/CTA, `192` CTAs = 2.34 CTAs/SM on RTX 3090)
//!      while keeping `s_x[8192]` (`8 KiB` SMEM only -> full SM occupancy) and 2-bank register W+S
//!      ping-pong prefetch between tile 0 and tile 1. Halves `X` L2/DRAM reads, `cvt.rn.f16x2`, and
//!      `bar.sync`s at strict `0-ULP == sm86_nvfp4_smem_bn32_multi3_sk4_f32`.
//! 2. `sm86_nvfp4_hc_down_inj_bn32_sk8_fused_f32`:
//!    - Upgrades `sm86_nvfp4_hc_down_inj_bn32_sk16_fused_f32` (`#5` decode_b8 kernel at `0.767 ms`, `n=81`,
//!      `9x1x16 = 144` CTAs = 2 waves) to `sk=8` (`9x1x8 = 72` CTAs = 1 single wave on 82 SMs!).
//!    - Each CTA computes `kb0 = 2*z` and `kb1 = 2*z+1` with W+S hoisted across the 2 K-blocks,
//!      performs exact `sk4_tree` per K-block and pairwise `p_{2z} + p_{2z+1}` before writing `d_part`,
//!      halving CTAs, `d_part` traffic, `membar.gl`/atomics, and final-reduce reads at strict `0-ULP == sk16`.
//! 3. `sm86_nvfp4_dec_1tile_bn32_gz4_fused_f32`:
//!    - Upgrades `sm86_nvfp4_dec_1tile_bn32_gz8_fused_f32` (`#8` decode_b8 kernel at `0.597 ms`, `n=40`,
//!      `64x1x8 = 512` CTAs) to `gz=4` (`64x1x4 = 256` CTAs) with 2-K-block W+S hoisting and exact
//!      pairwise `p_{2z} + p_{2z+1}` reduction -> strict `0-ULP == gz8`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast37.rs")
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

fn emit_smem_bn16_substeps_w(out: &mut String, w_pfx: &str, hsa: &str, hsb: &str, acc: &str) {
    let _ = writeln!(
        out,
        "    // @E4M3X2_F16X2 {hsa} %sca\n\
         \x20   // @E4M3X2_F16X2 {hsb} %scb\n\
         \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
         \x20   prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;"
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("{w_pfx}{w_idx}");
        let wb = format!("{w_pfx}{}", w_idx + 4);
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
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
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
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

pub fn build_sm86_fast37_ptx(cc_major: u32, cc_minor: u32) -> String {
    let mut out = String::with_capacity(128 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n",
    );

    // ========================================================================
    // 1. sm86_nvfp4_smem_bn64_multi3_sk4_f32
    //    256-thread (2 quads × 2 N-tiles = BN=64) fused 2/3-matrix decode sharing ONE 8 KiB s_x!
    //    Tile 0 = cols [base + q*16 .. +15], Tile 1 = cols [base + 32 + q*16 .. +15].
    //    Grid: (t0 + t1 + n2/64, ceil(M/8), 1), Block: (256, 1, 1), n0/n1/n2 % 64 == 0, K % 512 == 0.
    //    Strict 0-ULP bit-identical to `sm86_nvfp4_smem_bn32_multi3_sk4_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_smem_bn64_multi3_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<14>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0, %rd_w32, %rd_s32;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M3B64_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M3B64_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_M3B64_SEL;\n\
         L_M3B64_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_M3B64_SEL;\n\
         L_M3B64_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_M3B64_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r33, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             // Tile 0 col base = ctaid.x * 64 + quad * 16; Tile 1 = Tile 0 + 32\n\
             shl.b32 %r5, %r32, 6; shl.b32 %r38, %r33, 4; add.u32 %r5, %r5, %r38;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3B64_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             add.u32 %r39, %r7, 32; add.u32 %r40, %r8, 32;\n\
             setp.lt.u32 %p9,  %r7,  %r11; setp.lt.u32 %p10, %r8,  %r11;\n\
             setp.lt.u32 %p11, %r39, %r11; setp.lt.u32 %p12, %r40, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shl.b32 %r13, %r14, 5; cvt.u64.u32 %rd_w32, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             shl.b32 %r17, %r13, 5; cvt.u64.u32 %rd_s32, %r17;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.u32 %r25, 0;\n\
         L_M3B64_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3B64_RED;\n\
             // Hoist Tile 0 W+S BEFORE 4-load s_x staging!\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd21, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd21];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd19];\n\
             add.u64 %rd22, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd22];\n",
    );
    emit_smem_sx256_load(&mut out, "%r25", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch Tile 1 (+32 cols) W+S into %rwn/%hsan/%hsbn BEFORE Tile 0 MMAs!\n\
             add.u64 %rd20, %rd20, %rd_w32;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             @%p11 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd20];\n\
             add.u64 %rd21, %rd20, %rd16;\n\
             @%p12 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd21];\n\
             add.u64 %rd19, %rd19, %rd_s32;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p11 ld.global.nc.b16 %hsan, [%rd19];\n\
             add.u64 %rd22, %rd19, %rd17;\n\
             @%p12 ld.global.nc.b16 %hsbn, [%rd22];\n",
    );
    emit_smem_bn16_substeps_w(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    emit_smem_bn16_substeps_w(&mut out, "%rwn", "%hsan", "%hsbn", "{%fb0, %fb1, %fb2, %fb3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_M3B64_KB;\n\
         L_M3B64_RED:\n\
             mov.u64 %rd8, s_x;\n\
             // Tile 0 uses [0..4096), Tile 1 uses [4096..8192) inside s_x[8192]!\n\
             shl.b32 %r26, %r33, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fa0, %fa1, %fa2, %fa3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fb0, %fb1, %fb2, %fb3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3B64_EXIT;\n\
             shl.b32 %r38, %r33, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str("    add.u64 %rd10, %rd10, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %fb0, %fb0, %fsc2; mul.rn.f32 %fb1, %fb1, %fsc2;\n\
             mul.rn.f32 %fb2, %fb2, %fsc2; mul.rn.f32 %fb3, %fb3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3B64_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 +  32], %fa2;\n\
             @%p11 st.global.f32 [%rd11 + 128], %fb0;\n\
             @%p12 st.global.f32 [%rd11 + 160], %fb2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3B64_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 +  32], %fa3;\n\
             @%p11 st.global.f32 [%rd11 + 128], %fb1;\n\
             @%p12 st.global.f32 [%rd11 + 160], %fb3;\n\
         L_M3B64_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_hc_down_inj_bn32_sk8_fused_f32
    //    Grid: (N/32 + (N_inj>0?1:0), ceil(M/8), 8) = (9, 1, 8) = 72 CTAs (1 wave on 82 SMs!).
    //    Block: (256, 1, 1). Exact pairwise p_{2z} + p_{2z+1} -> strict 0-ULP == sk16_fused!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_hc_down_inj_bn32_sk8_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w_u8, .param .u64 p_s_e4m3, .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2_dn, .param .f32 p_inv_hc, .param .u64 p_out_inj, .param .u64 p_out_f16,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_N_inj, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_inj, %p_ld, %p_inv, %p_q1;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %ft0, %fv0, %fv1, %fsc2_dn, %finv;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w_u8]; ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r30, [p_N_inj]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD8_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r5, %r5, %r45;\n\
             // r25 = z (0..7), r46 = 2*z (kb0), r47 = 2*z+1 (kb1)\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r46, %r25, 1; add.u32 %r47, %r46, 1;\n\
             add.u32 %r33, %r11, %r30;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    @%p_inj bra L_HCD8_INJ;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r46, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shl.b32 %r19, %r14, 3; cvt.u64.u32 %rd16, %r19;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r46, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             shl.b32 %r19, %r13, 3; cvt.u64.u32 %rd17, %r19;\n\
             // Hoist kb0 W+S BEFORE kb0 s_x load!\n\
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
    emit_smem_sx256_load(&mut out, "%r46", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch kb1 (+256B W, +32B S) into %rwn/%hsan/%hsbn BEFORE kb0 MMAs!\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd6 + 256];\n\
             add.u64 %rd18, %rd6, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd18 + 256];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd7 + 32];\n\
             add.u64 %rd18, %rd7, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd18 + 32];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_bn16_substeps_w(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    // Exact 0-ULP sk4_tree reduction of kb0 -> save in %fb0..3 on warp 0!\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.eq.u32 %p2, %r1, 0; @!%p2 bra L_HCD8_KB1;\n\
             shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("L_HCD8_KB1:\n    bar.sync 0;\n");
    emit_smem_sx256_load(&mut out, "%r47", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_w(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bra L_HCD8_RED;\n\
         L_HCD8_INJ:\n\
             setp.ne.u32 %p_q1, %r44, 0;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             add.u32 %r7, %r11, %r3; setp.lt.u32 %p9, %r3, %r30; setp.lt.u32 %p10, %r3, 0;\n\
             shl.b32 %r9, %r46, 10; shl.b32 %r18, %r1, 8; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 6; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             // kb0 for INJ\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx256_load(&mut out, "%r46", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_q1 bra L_HCD8_INJ_R0;\n",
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
        "L_HCD8_INJ_R0:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.eq.u32 %p2, %r1, 0; @!%p2 bra L_HCD8_INJ_KB1;\n\
             @%p_q1 bra L_HCD8_INJ_KB1;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str(
        "L_HCD8_INJ_KB1:\n\
             bar.sync 0;\n\
             add.u64 %rd6, %rd6, 1024;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd6 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6 + 16];\n",
    );
    emit_smem_sx256_load(&mut out, "%r47", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_q1 bra L_HCD8_RED;\n",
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
        "L_HCD8_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD8_SYNC;\n\
             setp.ne.u32 %p_q1, %r44, 0; and.pred %p2, %p_inj, %p_q1; @%p2 bra L_HCD8_SYNC;\n\
             shl.b32 %r38, %r44, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    // Exact pairwise p_{2z} + p_{2z+1} -> matches sk16 tree leaf pair bit-for-bit!\n\
             add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD8_W0DONE;\n\
             add.u32 %r29, %r6, %r28;\n\
             // Store 8 floats (32B) per (m, col): stride = 8 floats = shl 3 then + z\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r25; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD8_W0DONE;\n\
             cvt.u64.u32 %rd13, %r33; shl.b64 %rd13, %rd13, 5; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +   0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 256], %fa3;\n\
         L_HCD8_W0DONE:\n\
             membar.gl;\n\
         L_HCD8_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_HCD8_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r37, %nctaid.x; mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             mad.lo.u32 %r37, %r38, %r37, %r39;\n\
             cvt.u64.u32 %rd22, %r37; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r40, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r40;\n\
             setp.eq.u32 %p6, %r40, 7;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_HCD8_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r40, [s_done];\n\
             setp.ne.u32 %p6, %r40, 7; @%p6 bra L_HCD8_EXIT;\n\
             ld.param.f32 %fsc2_dn, [p_scale2_dn]; ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r38, %ctaid.y; mov.u32 %r39, %ctaid.x;\n\
             @%p_inj bra L_HCD8_RINJ;\n\
             shr.u32 %r41, %r0, 5; and.b32 %r42, %r0, 31;\n\
             shl.b32 %r43, %r39, 5; add.u32 %r43, %r43, %r42;\n\
             setp.lt.u32 %p2, %r41, %r24;\n\
             setp.gt.f32 %p_inv, %finv, 0.0;\n\
             mov.f32 %fv0, 0.0;\n\
             @!%p2 bra L_HCD8_PACK;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, %r43;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %fsc2_dn;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %finv;\n\
             @%p_inv mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B;\n\
             @%p_inv ex2.approx.f32 %ft0, %ft0;\n\
             @%p_inv add.rn.f32 %ft0, %ft0, 1.0;\n\
             @%p_inv rcp.rn.f32 %ft0, %ft0;\n\
             @%p_inv mul.rn.f32 %fv0, %fv0, %ft0;\n\
         L_HCD8_PACK:\n\
             shfl.sync.down.b32 %fv1, %fv0, 1, 0x1f, 0xffffffff;\n\
             and.b32 %r14, %r42, 1; setp.ne.u32 %p3, %r14, 0; @%p3 bra L_HCD8_EXIT;\n\
             cvt.rn.f16x2.f32 %mb0, %fv1, %fv0;\n\
             shl.b32 %r14, %r38, 12; shl.b32 %r15, %r41, 9; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r43, 1; add.u32 %r14, %r14, %r15;\n\
             ld.param.u64 %rd15, [p_out_f16]; cvt.u64.u32 %rd16, %r14; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.b32 [%rd15], %mb0;\n\
             ret;\n\
         L_HCD8_RINJ:\n\
             setp.ge.u32 %p2, %r0, 32; @%p2 bra L_HCD8_EXIT;\n\
             shr.u32 %r41, %r0, 2; and.b32 %r42, %r0, 3;\n\
             setp.ge.u32 %p3, %r41, %r24; @%p3 bra L_HCD8_EXIT;\n\
             setp.ge.u32 %p4, %r42, %r30; @%p4 bra L_HCD8_EXIT;\n\
             add.u32 %r12, %r6, %r41;\n\
             mul.lo.u32 %r13, %r12, %r33; add.u32 %r13, %r13, 256; add.u32 %r13, %r13, %r42;\n\
             cvt.u64.u32 %rd14, %r13; shl.b64 %rd14, %rd14, 5; add.u64 %rd14, %rd3, %rd14;\n\
             ld.global.cg.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd14 +  0];\n\
             ld.global.cg.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd14 + 16];\n\
             add.rn.f32 %fa0, %fa0, %fa1; add.rn.f32 %fa2, %fa2, %fa3;\n\
             add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fa2; add.rn.f32 %fb0, %fb0, %fb2;\n\
             add.rn.f32 %fv0, %fa0, %fb0;\n\
             mul.rn.f32 %fv0, %fv0, %finv;\n\
             mul.rn.f32 %ft0, %fv0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fv0, %ft0, %ft0;\n\
             ld.param.u64 %rd15, [p_out_inj];\n\
             mul.lo.u32 %r14, %r12, %r30; add.u32 %r14, %r14, %r42;\n\
             cvt.u64.u32 %rd16, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd15, %rd15, %rd16;\n\
             st.global.f32 [%rd15], %fv0;\n\
         L_HCD8_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_dec_1tile_bn32_gz4_fused_f32
    //    BN=32 256-thread gz=4 fused decode (`K=4096`, `Grid=(N/32, ceil(M/8), 4)`, `Block=256`).
    //    2-K-block W+S prefetch + exact pairwise p_{2z} + p_{2z+1} -> strict 0-ULP == gz8_fused!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_1tile_bn32_gz4_fused_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s, .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<46>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fb<4>, %fx<8>, %fr<4>, %fsc2, %fas, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r40, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r41, %r40, 4; add.u32 %r42, %r5, %r41;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D32G4_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             // r25 = z (0..3), r44 = 2*z (kb0), r45 = 2*z+1 (kb1)\n\
             mov.u32 %r25, %ctaid.z; shl.b32 %r44, %r25, 1; add.u32 %r45, %r44, 1;\n\
             add.u32 %r7, %r42, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r44, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd20, %rd5, %rd16;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r44, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n",
    );
    emit_smem_sx256_setup(&mut out);
    emit_smem_sx256_load(&mut out, "%r44", "cvt.rn.f16x2.f32");
    out.push_str(
        "    // Prefetch kb1 (+256B W, +32B S) into %rwn/%hsan/%hsbn BEFORE kb0 MMAs!\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd5  + 256];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd20 + 256];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd6  + 32];\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd19 + 32];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_bn16_substeps_w(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    // Exact 0-ULP sk4_tree reduction of kb0 -> save in %fb0..3 on warp 0!\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.eq.u32 %p2, %r1, 0; @!%p2 bra L_D32G4_KB1;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fb0", "%fb1", "%fb2", "%fb3");
    out.push_str("L_D32G4_KB1:\n    bar.sync 0;\n");
    emit_smem_sx256_load(&mut out, "%r45", "cvt.rn.f16x2.f32");
    out.push_str("    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n");
    emit_smem_bn16_substeps_w(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r40, 11; shl.b32 %r43, %r1, 9; add.u32 %r26, %r26, %r43;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D32G4_SYNC;\n\
             shl.b32 %r43, %r40, 11; add.u32 %r43, %r43, %r27;\n\
             cvt.u64.u32 %rd10, %r43; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    add.rn.f32 %fa0, %fb0, %fa0; add.rn.f32 %fa1, %fb1, %fa1;\n\
             add.rn.f32 %fa2, %fb2, %fa2; add.rn.f32 %fa3, %fb3, %fa3;\n\
             mul.lo.u32 %r30, %r25, %r10;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D32G4_W0DONE;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r30;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D32G4_W0DONE;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D32G4_W0DONE:\n\
             membar.gl;\n\
         L_D32G4_SYNC:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_D32G4_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r31, %nctaid.x; mov.u32 %r32, %ctaid.y; mov.u32 %r33, %ctaid.x;\n\
             mad.lo.u32 %r31, %r32, %r31, %r33;\n\
             cvt.u64.u32 %rd22, %r31; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r34, [%rd21], 1;\n\
             st.shared.u32 [s_done], %r34;\n\
             setp.eq.u32 %p6, %r34, 3;\n\
             @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_D32G4_CHK:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r34, [s_done];\n\
             setp.ne.u32 %p6, %r34, 3; @%p6 bra L_D32G4_EXIT;\n\
             shr.u32 %r35, %r0, 5; and.b32 %r36, %r0, 31;\n\
             setp.ge.u32 %p7, %r35, %r24; @%p7 bra L_D32G4_EXIT;\n\
             add.u32 %r37, %r5, %r36;\n\
             setp.ge.u32 %p8, %r37, %r11; @%p8 bra L_D32G4_EXIT;\n\
             add.u32 %r38, %r6, %r35;\n\
             mul.wide.u32 %rd14, %r10, %r11; shl.b64 %rd14, %rd14, 2;\n\
             mul.wide.u32 %rd15, %r38, %r11; cvt.u64.u32 %rd16, %r37; add.u64 %rd15, %rd15, %rd16; shl.b64 %rd15, %rd15, 2;\n\
             add.u64 %rd17, %rd3, %rd15;\n\
             ld.global.cg.f32 %fr0, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr1, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr2, [%rd17]; add.u64 %rd17, %rd17, %rd14;\n\
             ld.global.cg.f32 %fr3, [%rd17];\n\
             add.rn.f32 %fr0, %fr0, %fr1; add.rn.f32 %fr2, %fr2, %fr3;\n\
             add.rn.f32 %fr0, %fr0, %fr2;\n\
             ld.param.f32 %fsc2, [p_scale2]; mul.rn.f32 %fr0, %fr0, %fsc2;\n\
             ld.param.u64 %rd18, [p_out]; add.u64 %rd18, %rd18, %rd15;\n\
             ld.param.u64 %rd19, [p_accum_scale];\n\
             setp.eq.u64 %p9, %rd19, 0; @%p9 bra L_D32G4_ST;\n\
             cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;\n\
             ld.global.nc.f32 %fas, [%rd20];\n\
             ld.global.f32 %fo, [%rd18];\n\
             fma.rn.f32 %fr0, %fr0, %fas, %fo;\n\
         L_D32G4_ST:\n\
             st.global.f32 [%rd18], %fr0;\n\
         L_D32G4_EXIT:\n\
             ret;\n}\n\n",
    );

    crate::build_sm80_safe_fp8_fp4_ptx(&out, cc_major, cc_minor)
}
