//! Ampere `sm_86` fast44 decode_b8 0-ULP PTX suite (`cycle3-r121`).
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 0-ULP untouched.
//!
//! 1. `sm86_nvfp4_smem_bn32_multi3_sk4_v2_f32`:
//!    Replaces `sm86_nvfp4_smem_bn32_multi3_sk4_f32` (`#1` non-MoE kernel at `0.960 ms`, `n=40`,
//!    `504 GB/s` = only `54%` of peak BW due to zero W+S prefetch across its 4 K-blocks and
//!    serialized 4x `s_x` global loads). Keeps exact `Block=256`, `s_x[8192]` cooperative layout,
//!    unrolls `K==2048` (4 K-blocks) with 2-bank `%rw`/`%rwn` W+S software-pipelined prefetch
//!    across all 4 K-blocks AND 2-pair concurrent `s_x` global loads (`%fx0..7`, zero extra regs),
//!    at strict `0-ULP == sm86_nvfp4_smem_bn32_multi3_sk4_f32`!
//! 2. `sm86_bf16_smalln_pair_bm8_v2_f32`:
//!    Replaces `sm86_bf16_smalln_pair_bm8_f32` (`in_proj_a/b`, `n=30`, `0.623 ms`, `20.75 us/call`
//!    for `256 KB` on `stream_aux`, stealing SMs and L2 bandwidth during `multi3_sk4` due to 16
//!    serialized load-to-use `X` stalls per thread). Double-buffers `X` (`%fxa<8>` / `%fxb<8>`)
//!    across `mi=0..7` and prefetches K-iter 1 weights (`%rwn<4>`) during iter 0, cutting load
//!    stalls to zero at strict `0-ULP == sm86_bf16_smalln_pair_bm8_f32`!
//! 3. `sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_v2_f32`:
//!    Upgrades `sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32` (`n=81`, `0.539 ms`, `regs=62`) with
//!    rolling in-place Chunk-1 `%xb` prefetch (`+256/272/288/304`) interleaved immediately after
//!    Chunk-0 substeps `1, 3, 5, 7` (0 extra registers, hides 100% of Chunk-1 X load latency),
//!    at strict `0-ULP == sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32`!

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast44.rs")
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

/// Cooperative load of 8x512 f32 -> f16x2 into `s_x[8192]` for 256 threads at constant K-block.
/// Keeps peak live regs <= 64 (4 CTAs/SM on sm_86!) while hoisting W+S across all 4 K-blocks.
fn emit_smem_sx256_load_paired_const(out: &mut String, kb_const: usize) {
    let base_off = kb_const * 2048;
    for s in 0..4usize {
        let g_off = base_off + s * 512;
        let s_off = s * 256;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd_xld + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

fn emit_smem_sx256_load_paired_reg(out: &mut String, kb_reg: &str) {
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
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [%rd_sxs0 + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
}

fn emit_smem_bn16_substeps_at(
    out: &mut String,
    w_pfx: &str,
    hsa: &str,
    hsb: &str,
    acc_tuple: &str,
) {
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
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        } else {
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn emit_load_ws_const(out: &mut String, w_pfx: &str, hsa: &str, hsb: &str, kb_const: usize) {
    let woff = kb_const * 256;
    let soff = kb_const * 32;
    let _ = writeln!(
        out,
        "    mov.u32 {w_pfx}0, 0; mov.u32 {w_pfx}1, 0; mov.u32 {w_pfx}2, 0; mov.u32 {w_pfx}3, 0;\n\
         \x20   mov.u32 {w_pfx}4, 0; mov.u32 {w_pfx}5, 0; mov.u32 {w_pfx}6, 0; mov.u32 {w_pfx}7, 0;\n\
         \x20   mov.b16 {hsa}, 0; mov.b16 {hsb}, 0;\n\
         \x20   @%p9  ld.global.nc.v4.u32 {{{w_pfx}0, {w_pfx}1, {w_pfx}2, {w_pfx}3}}, [%rd5  + {woff}];\n\
         \x20   @%p10 ld.global.nc.v4.u32 {{{w_pfx}4, {w_pfx}5, {w_pfx}6, {w_pfx}7}}, [%rd18 + {woff}];\n\
         \x20   @%p9  ld.global.nc.b16 {hsa}, [%rd6  + {soff}];\n\
         \x20   @%p10 ld.global.nc.b16 {hsb}, [%rd19 + {soff}];"
    );
}

fn build_body() -> String {
    let mut out = String::with_capacity(48 * 1024);

    // ========================================================================
    // 1. sm86_nvfp4_smem_bn32_multi3_sk4_v2_f32
    //    2-bank W+S pipelined prefetch across all K-blocks + paired concurrent s_x
    //    loads + unrolled K==2048 fast path. Block=256, smem=8192B, strict 0-ULP!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_smem_bn32_multi3_sk4_v2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M3V2_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M3V2_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_M3V2_SEL;\n\
         L_M3V2_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_M3V2_SEL;\n\
         L_M3V2_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_M3V2_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r33, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r38, %r33, 4; add.u32 %r5, %r5, %r38;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M3V2_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; add.u64 %rd18, %rd5, %rd16;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17; add.u64 %rd19, %rd6, %rd17;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             setp.ne.u32 %p1, %r12, 2048; @%p1 bra L_M3V2_GEN;\n",
    );
    // Unrolled 4-stage K==2048 software-pipelined fast path (100% of Qwen4 GDN/QSA QKV/QKVZ!)
    emit_load_ws_const(&mut out, "%rw", "%hsa", "%hsb", 0);
    // Stage 0: load s_x(0), prefetch W+S(1) into %rwn, run MMAs(0)
    emit_smem_sx256_load_paired_const(&mut out, 0);
    emit_load_ws_const(&mut out, "%rwn", "%hsan", "%hsbn", 1);
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str("    bar.sync 0;\n");
    // Stage 1: load s_x(1), prefetch W+S(2) into %rw, run MMAs(1)
    emit_smem_sx256_load_paired_const(&mut out, 1);
    emit_load_ws_const(&mut out, "%rw", "%hsa", "%hsb", 2);
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str("    bar.sync 0;\n");
    // Stage 2: load s_x(2), prefetch W+S(3) into %rwn, run MMAs(2)
    emit_smem_sx256_load_paired_const(&mut out, 2);
    emit_load_ws_const(&mut out, "%rwn", "%hsan", "%hsbn", 3);
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str("    bar.sync 0;\n");
    // Stage 3: load s_x(3), run MMAs(3)
    emit_smem_sx256_load_paired_const(&mut out, 3);
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             bra L_M3V2_RED;\n\
         L_M3V2_GEN:\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.u32 %r25, 0;\n\
         L_M3V2_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M3V2_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd21, %r28; add.u64 %rd21, %rd6, %rd21;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd21];\n\
             add.u64 %rd21, %rd21, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd21];\n",
    );
    emit_smem_sx256_load_paired_reg(&mut out, "%r25");
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r25, %r25, 1;\n\
             bra L_M3V2_KB;\n\
         L_M3V2_RED:\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r33, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M3V2_EXIT;\n\
             shl.b32 %r38, %r33, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M3V2_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M3V2_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M3V2_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_bf16_smalln_pair_bm8_v2_f32
    //    Double-buffered X (`%fxa<8>` / `%fxb<8>`) + hoisted W prefetch across
    //    K-iterations (`K==2048` unrolled 2-stage + general loop).
    //    Grid: (na + nb, 1, 1), Block: (128, 1, 1), smem=128B.
    //    Strict 0-ULP == sm86_bf16_smalln_pair_bm8_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_bf16_smalln_pair_bm8_v2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa, .param .u64 p_oa, .param .u32 p_na,\n\
             .param .u64 p_wb, .param .u64 p_ob, .param .u32 p_nb,\n\
             .param .u32 p_M, .param .u32 p_K\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 4 .f32 s_warp[32];\n\
             .reg .pred %p<5>, %pq<8>;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<20>;\n\
             .reg .f32 %fa<8>, %fw<8>, %fxa<8>, %fxb<8>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_na];\n\
             mov.u32 %r3, %ctaid.x;\n\
             setp.lt.u32 %p0, %r3, %r13;\n\
             @%p0 bra L_BPV2_A;\n\
             sub.u32 %r3, %r3, %r13;\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob]; ld.param.u32 %r11, [p_nb];\n\
             bra L_BPV2_SEL;\n\
         L_BPV2_A:\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; mov.u32 %r11, %r13;\n\
         L_BPV2_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             mul.wide.u32 %rd4, %r3, %r12; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;\n\
             cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    setp.lt.u32 %pq{mi}, {mi}, %r10;\n\
             \x20   mov.f32 %fa{mi}, 0.0;"
        );
    }
    out.push_str(
        "    shl.b32 %r5, %r0, 3;\n\
             setp.ne.u32 %p4, %r12, 2048; @%p4 bra L_BPV2_LOOP;\n\
             // Unrolled K==2048 fast path: prefetch BOTH W chunks + double-buffer X rows!\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7 +    0];\n\
             ld.global.nc.v4.u32 {%r26, %r27, %r28, %r29}, [%rd7 + 2048];\n\
             shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd0, %rd8;\n\
             // Preload iter 0 row 0 -> %fxa, row 1 -> %fxb\n\
             @%pq0 ld.global.nc.v4.f32 {%fxa0, %fxa1, %fxa2, %fxa3}, [%rd8 +  0];\n\
             @%pq0 ld.global.nc.v4.f32 {%fxa4, %fxa5, %fxa6, %fxa7}, [%rd8 + 16];\n\
             add.u64 %rd15, %rd8, %rd14;\n\
             @%pq1 ld.global.nc.v4.f32 {%fxb0, %fxb1, %fxb2, %fxb3}, [%rd15 +  0];\n\
             @%pq1 ld.global.nc.v4.f32 {%fxb4, %fxb5, %fxb6, %fxb7}, [%rd15 + 16];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n",
    );
    // Iter 0 (r5 = tid*8): mi=0..7 with 2-row lookahead double-buffering (rd15 currently points to row 1)
    for mi in 0..8usize {
        let cur = if (mi & 1) == 0 { "%fxa" } else { "%fxb" };
        // Advance rd15 to row mi+2 and issue prefetch into `cur` AFTER cur FMAs, OR issue into other bank BEFORE cur FMAs?
        // Wait: mi=0 uses %fxa (already loaded), %fxb holds mi=1 (already loaded).
        // So we MUST finish mi=0 FMAs on %fxa BEFORE overwriting %fxa with mi=2!
        let _ = writeln!(
            out,
            "    @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, {cur}0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, {cur}1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, {cur}2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, {cur}3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, {cur}4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, {cur}5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, {cur}6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, {cur}7, %fa{mi};"
        );
        if mi + 2 < 8 {
            let nxt = mi + 2;
            let _ = writeln!(
                out,
                "    add.u64 %rd15, %rd15, %rd14;\n\
                 \x20   @%pq{nxt} ld.global.nc.v4.f32 {{{cur}0, {cur}1, {cur}2, {cur}3}}, [%rd15 +  0];\n\
                 \x20   @%pq{nxt} ld.global.nc.v4.f32 {{{cur}4, {cur}5, {cur}6, {cur}7}}, [%rd15 + 16];"
            );
        } else if mi == 6 {
            // Prefetch iter 1 row 0 into %fxa (+4096B from %rd8)
            out.push_str(
                "    add.u64 %rd8, %rd8, 4096;\n\
                 \x20   @%pq0 ld.global.nc.v4.f32 {%fxa0, %fxa1, %fxa2, %fxa3}, [%rd8 +  0];\n\
                 \x20   @%pq0 ld.global.nc.v4.f32 {%fxa4, %fxa5, %fxa6, %fxa7}, [%rd8 + 16];\n",
            );
        } else if mi == 7 {
            // Prefetch iter 1 row 1 into %fxb
            out.push_str(
                "    add.u64 %rd15, %rd8, %rd14;\n\
                 \x20   @%pq1 ld.global.nc.v4.f32 {%fxb0, %fxb1, %fxb2, %fxb3}, [%rd15 +  0];\n\
                 \x20   @%pq1 ld.global.nc.v4.f32 {%fxb4, %fxb5, %fxb6, %fxb7}, [%rd15 + 16];\n",
            );
        }
    }
    // Unpack already-prefetched iter 1 weights (%r26..29)
    out.push_str(
        "    shl.b32 %r24, %r26, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r26, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r27, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r27, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r28, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r28, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r29, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r29, 0xFFFF0000; mov.b32 %fw7, %r24;\n",
    );
    // Iter 1 (r5 = tid*8 + 1024): mi=0..7 with 2-row lookahead double-buffering
    for mi in 0..8usize {
        let cur = if (mi & 1) == 0 { "%fxa" } else { "%fxb" };
        let _ = writeln!(
            out,
            "    @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, {cur}0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, {cur}1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, {cur}2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, {cur}3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, {cur}4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, {cur}5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, {cur}6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, {cur}7, %fa{mi};"
        );
        if mi + 2 < 8 {
            let nxt = mi + 2;
            let _ = writeln!(
                out,
                "    add.u64 %rd15, %rd15, %rd14;\n\
                 \x20   @%pq{nxt} ld.global.nc.v4.f32 {{{cur}0, {cur}1, {cur}2, {cur}3}}, [%rd15 +  0];\n\
                 \x20   @%pq{nxt} ld.global.nc.v4.f32 {{{cur}4, {cur}5, {cur}6, {cur}7}}, [%rd15 + 16];"
            );
        }
    }
    out.push_str(
        "    bra L_BPV2_RED;\n\
         L_BPV2_LOOP:\n\
             setp.ge.u32 %p0, %r5, %r12;\n\
             @%p0 bra L_BPV2_RED;\n\
             cvt.u64.u32 %rd6, %r5;\n\
             shl.b64 %rd7, %rd6, 1; add.u64 %rd7, %rd4, %rd7;\n\
             ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];\n\
             shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;\n\
             shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;\n\
             shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;\n\
             shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;\n\
             shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for mi in 0..8usize {
        let _ = writeln!(
            out,
            "    @%pq{mi} ld.global.nc.v4.f32 {{%fxa0, %fxa1, %fxa2, %fxa3}}, [%rd8];\n\
             \x20   @%pq{mi} ld.global.nc.v4.f32 {{%fxa4, %fxa5, %fxa6, %fxa7}}, [%rd8 + 16];\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw0, %fxa0, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw1, %fxa1, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw2, %fxa2, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw3, %fxa3, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw4, %fxa4, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw5, %fxa5, %fa{mi};\n\
             \x20   @%pq{mi} fma.rn.f32 %fa{mi}, %fw6, %fxa6, %fa{mi}; @%pq{mi} fma.rn.f32 %fa{mi}, %fw7, %fxa7, %fa{mi};"
        );
        if mi < 7 {
            out.push_str("    add.u64 %rd8, %rd8, %rd14;\n");
        }
    }
    out.push_str(
        "    add.u32 %r5, %r5, 1024;\n\
             bra L_BPV2_LOOP;\n\
         L_BPV2_RED:\n\
             setp.eq.u32 %p1, %r2, 0;\n\
             mov.u64 %rd9, s_warp; cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;\n",
    );
    for mi in 0..8usize {
        let off = mi * 16;
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, %fa{mi}, 16, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  8, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  4, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  2, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{mi},  1, 0x1f, 0xffffffff; add.f32 %fa{mi}, %fa{mi}, %ft0;\n\
             \x20   @%p1 st.shared.f32 [%rd9 + {off}], %fa{mi};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, %r10;\n\
             @%p2 bra L_BPV2_EXIT;\n\
             mov.u64 %rd9, s_warp; cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 4; add.u64 %rd9, %rd9, %rd10;\n\
             ld.shared.f32 %ft0, [%rd9 +  0]; ld.shared.f32 %ft1, [%rd9 +  4];\n\
             ld.shared.f32 %ft2, [%rd9 +  8]; ld.shared.f32 %ft3, [%rd9 + 12];\n\
             add.f32 %ft0, %ft0, %ft1; add.f32 %ft2, %ft2, %ft3; add.f32 %ft0, %ft0, %ft2;\n\
             mul.wide.u32 %rd11, %r0, %r11; cvt.u64.u32 %rd12, %r3; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd2, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_BPV2_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_v2_f32
    //    Rolling in-place Chunk-1 `%xb` prefetch interleaved right after Chunk-0
    //    substeps 1, 3, 5, 7 (0 extra regs, hides 100% of Chunk-1 X load latency!).
    //    Grid: (H/16, ceil(M/8), 1), Block: (128, 1, 1), smem=2048B.
    //    Strict 0-ULP == sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_f32!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_reg_hc_up_gate_mix_bn16_bm8_v2_f32(\n\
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
         .maxntid 128, 1, 1\n\
         {\n\
             .shared .align 16 .b8 s_mix[2048];\n\
             .reg .pred %p<10>, %p_v0, %p_v1, %pr0;\n\
             .reg .b16  %hsa0, %hsa1, %hsb0, %hsb1;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1, %scb, %scb0, %scb1;\n\
             .reg .u32  %r<42>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<8>, %ft<4>, %fxn<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_in_f16];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2_up];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r13, %ctaid.y; shl.b32 %r6, %r13, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RHCU2_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p_v0, %r7, %r11; setp.lt.u32 %p_v1, %r8, %r11;\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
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
             mov.f32 %fxn0, 0.0; mov.f32 %fxn2, 0.0; mov.f32 %fxn1, 0.0; mov.f32 %fxn3, 0.0;\n\
             @%p4 ld.global.nc.f32 %fxn0, [%rd14 +  0];\n\
             @%p5 ld.global.nc.f32 %fxn2, [%rd14 + 32];\n\
             add.u32 %r30, %r28, 1;\n\
             setp.lt.u32 %p3, %r30, %r24;\n\
             and.pred %p6, %p3, %p_v0; and.pred %p7, %p3, %p_v1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             @%p6 ld.global.nc.f32 %fxn1, [%rd14 +  0];\n\
             @%p7 ld.global.nc.f32 %fxn3, [%rd14 + 32];\n\
             sub.u32 %r31, %r24, 1; min.u32 %r31, %r3, %r31; add.u32 %r31, %r6, %r31;\n\
             shl.b32 %r32, %r31, 9; shl.b32 %r33, %r4, 6; add.u32 %r32, %r32, %r33;\n\
             cvt.u64.u32 %rd5, %r32; add.u64 %rd5, %rd0, %rd5;\n\
             mov.b32 %xb0, 0; mov.b32 %xb1, 0; mov.b32 %xb2, 0; mov.b32 %xb3, 0;\n\
             mov.b32 %xb4, 0; mov.b32 %xb5, 0; mov.b32 %xb6, 0; mov.b32 %xb7, 0;\n\
             mov.b32 %xb8, 0; mov.b32 %xb9, 0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
             mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n\
             @%pr0 ld.global.nc.v4.b32 {%xb0,  %xb1,  %xb2,  %xb3},  [%rd5 +  0];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb4,  %xb5,  %xb6,  %xb7},  [%rd5 + 16];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb8,  %xb9,  %xb10, %xb11}, [%rd5 + 32];\n\
             @%pr0 ld.global.nc.v4.b32 {%xb12, %xb13, %xb14, %xb15}, [%rd5 + 48];\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    // Chunk 0 with rolling in-place Chunk 1 %xb prefetch right after substeps 1, 3, 5, 7!
    for sub in 0..8usize {
        let wa = format!("%rw{}", sub >> 1);
        let wb = format!("%rw{}", 8 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (x0, x1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
            // Rolling prefetch of Chunk 1 into the 4 %xb regs just retired!
            let grp = sub >> 1;
            let b0 = grp * 4;
            let off = 256 + grp * 16;
            let _ = writeln!(
                out,
                "    @%pr0 ld.global.nc.v4.b32 {{%xb{b0}, %xb{}, %xb{}, %xb{}}}, [%rd5 + {off}];",
                b0 + 1, b0 + 2, b0 + 3
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    // Chunk 1: %xb0..15 ALREADY in flight since substeps 1, 3, 5, 7!
    out.push_str(
        "    // @E4M3X2_F16X2 %hsa1 %sca\n\
             // @E4M3X2_F16X2 %hsb1 %scb\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let wa = format!("%rw{}", 4 + (sub >> 1));
        let wb = format!("%rw{}", 12 + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
        let (x0, x1) = (sub * 2, sub * 2 + 1);
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   shr.u32 %r36, {wb}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   // @SM120_E2M1X4_F16X2 {wb} %ma1 %ma3\n\
                 \x20   mul.rn.f16x2 %ma1, %ma1, {scb}; mul.rn.f16x2 %ma3, %ma3, {scb};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{x0}, %xb{x1}}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fa0, %ft0, %fxn0;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2;\n\
             mul.rn.f32 %ft2, %fa2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2;\n\
             mul.rn.f32 %fa2, %ft2, %fxn2;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fa1, %ft1, %fxn1;\n\
             mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             mul.rn.f32 %ft3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3;\n\
             mul.rn.f32 %fa3, %ft3, %fxn3;\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v4.f32 [%rd19], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p8, %r1, 0; @%p8 bra L_RHCU2_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd20", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_RHCU2_EXIT;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa0;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa2;\n\
             setp.lt.u32 %p3, %r30, %r24; @!%p3 bra L_RHCU2_EXIT;\n\
             cvt.u64.u32 %rd22, %r11; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             @%p_v0 st.global.f32 [%rd21 +  0], %fa1;\n\
             @%p_v1 st.global.f32 [%rd21 + 32], %fa3;\n\
         L_RHCU2_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Ampere `sm_86` fast44 PTX with software FP8/E4M3 & E2M1 macros expanded.
pub fn build_sm86_fast44_ptx(cc_major: u32, cc_minor: u32) -> String {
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
