//! cycle3-r108 (profile #22): Ampere `sm_86` fast32 decode_b8 0-ULP PTX suite.
//! Immutable append-only PTX module loaded ONLY on Ampere (`major == 8 && minor < 9`, never on
//! Ada `sm_89`, Hopper `sm_90`, or Blackwell `sm_120/121`), leaving all other families 100% untouched.
//!
//! 1. `sm86_fp8_rtr_shgu_shs_par8_fused_f32`:
//!    Upgrades `rtr_shgu_shs_1tile_gz4_fused` from half-empty `BN=8` (388 CTAs) to full-MMA `BN=32`
//!    (256 thr, 100 CTAs = 3.9x less X traffic) AND executes exact 0-ULP `router_topk_bucket_par8`
//!    inside the 8th finished router tile while `shgu` runs on the other 81 SMs -> eliminates 40
//!    launches and overlaps 0.408 ms serial `par8` completely!
//! 2. `sm86_nvfp4_smem_bn32_multi3_sk4_2b_f32`:
//!    Adds 2-bank ping-pong W+S prefetch + double-buffered `s_x[16384]` (1 bar.sync/kb vs 2) to
//!    `multi3_sk4` (#2 kernel in decode_b8 at 0.939 ms -> hides K=2048 DRAM stalls at strict 0-ULP).
//! 3. `sm86_nvfp4_dec_bn16_k4096_2b_f32`:
//!    Zero-atomic 1-pass `out_proj` (`K=4096`, `grid=(N/16, ceil(M/8), 1)`, 128 CTAs, 2-bank W+S
//!    prefetch + double-buffered `s_x[16384]` + exact 8-leaf binary tree in `s_tree[4096]` ->
//!    eliminates 512-CTA global partial writes, `membar.gl`, and atomics at strict 0-ULP == `gz=8`!).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm86_fast32.rs")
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

fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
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

fn emit_smem_sx256_load_nobar(out: &mut String, kb_reg: &str, sxs_ptr: &str, cvt_op: &str) {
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
             \x20   st.shared.v2.b32 [{sxs_ptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
}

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

fn emit_smem_sx128_load_nobar(out: &mut String, kb_reg: &str, buf_off_reg: &str, cvt_op: &str) {
    let _ = writeln!(
        out,
        "    cvt.u64.u32 %rd24, {kb_reg}; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n\
         \x20   add.u64 %rd25, %rd_sxs0, {buf_off_reg}; add.u64 %rd26, %rd_sxs1, {buf_off_reg};"
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd25" } else { "%rd26" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld {cvt_op} %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld {cvt_op} %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
}

fn emit_smem_bn16_substeps_at(
    out: &mut String,
    w_prefix: &str,
    hsa: &str,
    hsb: &str,
    sx_base: &str,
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
        let wa = format!("{w_prefix}{w_idx}");
        let wb = format!("{w_prefix}{}", w_idx + 4);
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
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_base}, %rd26;\n\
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
                 \x20   xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, {sx_base}, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc_tuple}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc_tuple};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(96 * 1024);

    // ========================================================================
    // 1. sm86_fp8_rtr_shgu_shs_par8_fused_f32
    //    BN=32 256-thread full-MMA fused Router(FP8) + SharedGateUp(NVFP4) +
    //    SharedScalar(BF16) + in-kernel 0-ULP `router_topk_bucket_par8` (M=1..8,
    //    nr=256, ish%32==0, K=2048).
    //    Grid: (nr/32 + ish/32 + 1, 1, 4) = (25, 1, 4), Block: (256, 1, 1).
    //    0-ULP bit-identical to `fast29 rtr_shgu_shs_1tile_gz4_fused` + `fast14 par8`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_fp8_rtr_shgu_shs_par8_fused_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8, .param .u64 p_sr_f32, .param .u64 p_outr, .param .u32 p_nr,\n\
             .param .u64 p_wg, .param .u64 p_sg, .param .f32 p_s2g,\n\
             .param .u64 p_wu, .param .u64 p_su, .param .f32 p_s2u,\n\
             .param .u64 p_outsh, .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16, .param .u64 p_outsc,\n\
             .param .u64 p_part, .param .u64 p_ctr,\n\
             .param .u32 p_M, .param .u32 p_K,\n\
             .param .u64 p_eids, .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs, .param .u64 p_bucket_wts, .param .u64 p_bucket_cnt,\n\
             .param .u32 p_max_m, .param .u32 p_norm_topk, .param .u64 p_rtr_done_ctr\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 4 .u32 s_done[1];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<48>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %fv<8>, %ft<8>, %fsc_b, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r44, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_F32R_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r25, %ctaid.z; mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 5; shr.u32 %r38, %r31, 5; add.u32 %r39, %r33, %r38;\n\
             shl.b32 %r40, %r31, 1; add.u32 %r40, %r40, %r30; add.u32 %r40, %r40, 1;\n\
             mul.lo.u32 %r41, %r25, %r10;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_F32R_RTR;\n\
             setp.lt.u32 %p2, %r32, %r39; @%p2 bra L_F32R_SHGU;\n\
             bra L_F32R_SCALAR;\n\
         L_F32R_RTR:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r45, %r44, 4; add.u32 %r46, %r5, %r45;\n\
             add.u32 %r7, %r46, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r30; setp.lt.u32 %p10, %r8, %r30;\n\
             shl.b32 %r14, %r25, 2; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r9, %r14, 7; shl.b32 %r18, %r4, 5; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r18, %r12, 3; cvt.u64.u32 %rd16, %r18; add.u64 %rd17, %rd5, %rd16;\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.lo.u32 %r16, %r13, %r15; add.u32 %r16, %r16, %r14;\n\
             cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.f32 %fsc_b, 0.0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5 +  0];\n\
             @%p9  ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd5 + 16];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd17 +  0];\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd17 + 16];\n\
             @%p9  ld.global.nc.f32 %fsc_b, [%rd6];\n",
    );
    emit_smem_sx256_setup(&mut out);
    emit_smem_sx256_load_nobar(&mut out, "%r25", "%rd_sxs0", "cvt.rn.bf16x2.f32");
    out.push_str(
        "    bar.sync 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n",
    );
    for sub in 0..8usize {
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rw{sub};\n    // @E4M3X2_F16X2 %he0 %ma0\n    // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
        let _ = writeln!(
            out,
            "    mov.b32 {{%he0, %he1}}, %rwn{sub};\n    // @E4M3X2_F16X2 %he0 %ma1\n    // @E4M3X2_F16X2 %he1 %ma3"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma1", "%ma1");
        emit_f16x2_to_bf16x2(&mut out, "%ma3", "%ma3");
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fg0, %fg1, %fg2, %fg3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fg0, %fg1, %fg2, %fg3}};"
        );
    }
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsc_b; mul.rn.f32 %fg1, %fg1, %fsc_b;\n\
             mul.rn.f32 %fg2, %fg2, %fsc_b; mul.rn.f32 %fg3, %fg3, %fsc_b;\n\
             bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r47, %r1, 9; add.u32 %r26, %r26, %r47;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fg0, %fg1, %fg2, %fg3}; bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_F32R_RTR_S;\n\
             shl.b32 %r47, %r44, 11; add.u32 %r47, %r47, %r27;\n\
             cvt.u64.u32 %rd10, %r47; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_F32R_RTR_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_F32R_RTR_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
         L_F32R_RTR_W0:\n\
             membar.gl;\n\
         L_F32R_RTR_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_F32R_RTR_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_F32R_RTR_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_F32R_EXIT;\n\
             // Last z-slice of router tile: 256 threads reduce 8 rows x 32 cols in 1 step!\n\
             shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
             setp.lt.u32 %p7, %r14, %r24; add.u32 %r16, %r5, %r15; setp.lt.u32 %p8, %r16, %r30; and.pred %p7, %p7, %p8;\n\
             @!%p7 bra L_F32R_RTR_BUMP;\n\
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
         L_F32R_RTR_BUMP:\n\
             membar.gl;\n\
             bar.sync 0;\n\
             ld.param.u64 %rd21, [p_rtr_done_ctr];\n\
             setp.eq.u64 %p6, %rd21, 0; @%p6 bra L_F32R_EXIT;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_F32R_PAR8_CHK;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             sub.u32 %r42, %r33, 1;\n\
             setp.eq.u32 %p6, %r43, %r42; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_F32R_PAR8_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; sub.u32 %r42, %r33, 1;\n\
             setp.ne.u32 %p6, %r43, %r42; @%p6 bra L_F32R_EXIT;\n\
             // === IN-KERNEL EXACT 0-ULP router_topk_bucket_par8 (256 thr, M=1..8, overlapped with SHGU!) ===\n\
             // Layout in s_x[8192]: s_tope=[0..256), s_topw=[256..512), s_act=[512..1568)\n\
             ld.param.u64 %rd0,  [p_outr];\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u64 %rd1,  [p_bucket_pairs];\n\
             ld.param.u64 %rd2,  [p_bucket_wts];\n\
             ld.param.u64 %rd3,  [p_bucket_cnt];\n\
             ld.param.u32 %r14,  [p_M];\n\
             ld.param.u32 %r15,  [p_max_m];\n\
             ld.param.u32 %r35,  [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2;\n\
             mul.wide.u32 %rd10, %r2, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10; add.u64 %rd12, %rd2, %rd10;\n\
             mov.u32 %r16, 0;\n\
             setp.ge.u32 %p1, %r3, %r14; @%p1 bra L_F32P_SYNC1;\n\
             shl.b32 %r5, %r3, 8; add.u32 %r5, %r5, %r4;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for g in 0..8usize {
        let off = g * 128;
        let _ = writeln!(out, "    ld.global.cg.f32 %fv{g}, [%rd8 + {off}];");
    }
    out.push_str("    mov.f32 %ft0, %fv0;\n");
    for g in 1..8usize {
        let _ = writeln!(out, "    max.f32 %ft0, %ft0, %fv{g};");
    }
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft2, %ft0, {d}, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft2;"
        );
    }
    for g in 0..8usize {
        let _ = writeln!(
            out,
            "    sub.f32 %fv{g}, %fv{g}, %ft0; mul.f32 %fv{g}, %fv{g}, 0f3FB8AA3B; ex2.approx.f32 %fv{g}, %fv{g};\n\
             \x20   mov.f32 %ft1, %fv{g};"
        );
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft2, %ft1, {d}, 0x1f, 0xffffffff; add.f32 %ft1, %ft1, %ft2;"
            );
        }
        if g == 0 {
            out.push_str("    mov.f32 %ft3, %ft1;\n");
        } else {
            out.push_str("    add.f32 %ft3, %ft3, %ft1;\n");
        }
    }
    for g in 0..8usize {
        let _ = writeln!(out, "    div.rn.f32 %fv{g}, %fv{g}, %ft3;");
    }
    out.push_str(
        "    shl.b32 %r26, %r3, 5; cvt.u64.u32 %rd18, %r26;\n\
             mov.u64 %rd19, s_x; add.u64 %rd19, %rd19, %rd18;\n\
             add.u64 %rd20, %rd19, 256;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        out.push_str("    mov.f32 %ft4, %fv0; mov.u32 %r7, %r4;\n");
        for g in 1..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.gt.f32 %p2, %fv{g}, %ft4;\n\
                 \x20   selp.f32 %ft4, %fv{g}, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %ft5, %ft4, {d}, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, {d}, 0x1f, 0xffffffff;\n\
                 \x20   setp.gt.f32 %p2, %ft5, %ft4; setp.eq.f32 %p3, %ft5, %ft4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
                 \x20   selp.f32 %ft4, %ft5, %ft4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for g in 0..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.eq.u32 %p2, %r8, %r7; selp.f32 %fv{g}, -1.0, %fv{g}, %p2;"
            );
        }
        let _ = writeln!(
            out,
            "    @%p0 st.shared.u32 [%rd19 + {ko}], %r7; @%p0 st.shared.f32 [%rd20 + {ko}], %ft4;"
        );
    }
    out.push_str(
        "    @!%p0 bra L_F32P_SYNC1;\n\
             ld.shared.f32 %fv0, [%rd20 +  0]; ld.shared.f32 %fv1, [%rd20 +  4];\n\
             ld.shared.f32 %fv2, [%rd20 +  8]; ld.shared.f32 %fv3, [%rd20 + 12];\n\
             ld.shared.f32 %fv4, [%rd20 + 16]; ld.shared.f32 %fv5, [%rd20 + 20];\n\
             ld.shared.f32 %fv6, [%rd20 + 24]; ld.shared.f32 %fv7, [%rd20 + 28];\n\
             setp.eq.u32 %p2, %r35, 0; @%p2 bra L_F32P_WRT;\n\
             add.f32 %ft7, %fv0, %fv1; add.f32 %ft7, %ft7, %fv2; add.f32 %ft7, %ft7, %fv3;\n\
             add.f32 %ft7, %ft7, %fv4; add.f32 %ft7, %ft7, %fv5; add.f32 %ft7, %ft7, %fv6; add.f32 %ft7, %ft7, %fv7;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    div.rn.f32 %fv{k}, %fv{k}, %ft7; st.shared.f32 [%rd20 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_F32P_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_F32P_SYNC1;\n\
             shl.b32 %r27, %r3, 3; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd14, %rd8; add.u64 %rd21, %rd15, %rd8;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r12, [%rd19 + {ko}]; st.global.u32 [%rd9 + {ko}], %r12; st.global.f32 [%rd21 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_F32P_SYNC1:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r14, 3;\n\
             mov.u32 %r17, 0;\n\
             mov.u64 %rd22, s_x; add.u64 %rd23, %rd22, 256;\n\
         L_F32P_SC:\n\
             setp.ge.u32 %p1, %r17, %r28; @%p1 bra L_F32P_FIN;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd8, %rd22, %rd9; ld.shared.u32 %r18, [%rd8];\n\
             setp.ne.u32 %p2, %r18, %r2; @%p2 bra L_F32P_SCN;\n\
             add.u64 %rd8, %rd23, %rd9; ld.shared.f32 %ft6, [%rd8];\n\
             st.global.u32 [%rd11], %r17; st.global.f32 [%rd12], %ft6;\n\
             add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4;\n\
             add.u32 %r16, %r16, 1;\n\
         L_F32P_SCN:\n\
             add.u32 %r17, %r17, 1; bra L_F32P_SC;\n\
         L_F32P_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;\n\
             st.global.u32 [%rd13], %r16;\n\
             mov.u64 %rd8, s_x; add.u64 %rd8, %rd8, 512;\n\
             cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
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
         L_F32P_WS:\n\
             setp.ge.u32 %p2, %r17, %r3; @%p2 bra L_F32P_SCAT;\n\
             add.u64 %rd16, %rd8, 1024; cvt.u64.u32 %rd17, %r17; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             ld.shared.u32 %r18, [%rd16]; add.u32 %r23, %r23, %r18;\n\
             add.u32 %r17, %r17, 1; bra L_F32P_WS;\n\
         L_F32P_SCAT:\n\
             add.u32 %r23, %r23, %r22;\n\
             @!%p1 bra L_F32P_WRA;\n\
             cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd8, %rd17;\n\
             st.shared.u32 [%rd17], %r2;\n\
         L_F32P_WRA:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%rd9];\n\
             st.global.u32 [%rd13 + 1024], %r18;\n\
             ret;\n\
         L_F32R_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su];\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 5;\n\
             shl.b32 %r45, %r44, 4; add.u32 %r46, %r5, %r45;\n\
             add.u32 %r7, %r46, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r31; setp.lt.u32 %p10, %r8, %r31;\n\
             shr.u32 %r14, %r12, 1;\n\
             shl.b32 %r9, %r25, 8; shl.b32 %r18, %r1, 6; add.u32 %r9, %r9, %r18; shl.b32 %r18, %r4, 4; add.u32 %r9, %r9, %r18;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             shl.b32 %r18, %r14, 3; cvt.u64.u32 %rd16, %r18;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4;\n\
             shl.b32 %r16, %r25, 5; shl.b32 %r18, %r1, 3; add.u32 %r16, %r16, %r18; shl.b32 %r18, %r4, 1; add.u32 %r16, %r16, %r18;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             shl.b32 %r18, %r13, 3; cvt.u64.u32 %rd17, %r18;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd20, %rd22, %rd15;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0; mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             add.u64 %rd18, %rd5, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             add.u64 %rd18, %rd6, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd18];\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd25];\n\
             add.u64 %rd18, %rd25, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd18];\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd20];\n\
             add.u64 %rd18, %rd20, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd18];\n",
    );
    emit_smem_sx256_setup(&mut out);
    emit_smem_sx256_load_nobar(&mut out, "%r25", "%rd_sxs0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    bar.sync 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n",
    );
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_sx0", "{%fg0, %fg1, %fg2, %fg3}");
    emit_smem_bn16_substeps_at(&mut out, "%rwn", "%hsan", "%hsbn", "%rd_sx0", "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    bar.sync 0; mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r44, 11; shl.b32 %r47, %r1, 9; add.u32 %r26, %r26, %r47;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +    0], {%fg0, %fg1, %fg2, %fg3};\n\
             st.shared.v4.f32 [%rd9 + 4096], {%fu0, %fu1, %fu2, %fu3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p3, %r1, 0; @%p3 bra L_F32R_SH_S;\n\
             shl.b32 %r47, %r44, 11; add.u32 %r47, %r47, %r27;\n\
             cvt.u64.u32 %rd10, %r47; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fg0", "%fg1", "%fg2", "%fg3");
    out.push_str("    add.u64 %rd10, %rd10, 4096;\n");
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fu0", "%fu1", "%fu2", "%fu3");
    out.push_str(
        "    shl.b32 %r28, %r4, 1; setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_F32R_SH_W0;\n\
             add.u32 %r29, %r6, %r28; add.u32 %r29, %r29, %r41;\n\
             add.u32 %r18, %r30, %r7;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             cvt.u64.u32 %rd14, %r31; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd11, %rd14;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg0; @%p10 st.global.f32 [%rd11 + 32], %fg2;\n\
             @%p9  st.global.f32 [%rd15 +  0], %fu0; @%p10 st.global.f32 [%rd15 + 32], %fu2;\n\
             add.u32 %r28, %r28, 1; setp.lt.u32 %p5, %r28, %r24; @!%p5 bra L_F32R_SH_W0;\n\
             cvt.u64.u32 %rd13, %r40; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13; add.u64 %rd15, %rd15, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fg1; @%p10 st.global.f32 [%rd11 + 32], %fg3;\n\
             @%p9  st.global.f32 [%rd15 +  0], %fu1; @%p10 st.global.f32 [%rd15 + 32], %fu3;\n\
         L_F32R_SH_W0:\n\
             membar.gl;\n\
         L_F32R_SH_S:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_F32R_SH_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_F32R_SH_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_F32R_EXIT;\n\
             // Last z-slice (SHGU): 256 threads reduce 8 rows x 32 cols Gate+Up+SwiGLU in 1 step!\n\
             shr.u32 %r14, %r0, 5; and.b32 %r15, %r0, 31;\n\
             setp.ge.u32 %p7, %r14, %r24; @%p7 bra L_F32R_EXIT;\n\
             add.u32 %r16, %r5, %r15; setp.ge.u32 %p8, %r16, %r31; @%p8 bra L_F32R_EXIT;\n\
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
         L_F32R_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16]; setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_F32R_EXIT;\n\
             setp.ne.u32 %p1, %r44, 0; @%p1 bra L_F32R_SCSYNC;\n\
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
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_F32R_SCRED;\n    add.u64 %rd7, %rd7, %rd16;");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd7];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};"
        );
    }
    out.push_str("L_F32R_SCRED:\n    mov.u64 %rd8, s_x; setp.eq.u32 %p3, %r2, 0;\n");
    for r in 0..8usize {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_F32R_SCSYNC;");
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
        "L_F32R_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_F32R_SC_W0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r29, %r6, %r0; add.u32 %r29, %r29, %r41; sub.u32 %r18, %r40, 1;\n\
             mul.wide.u32 %rd11, %r29, %r40; cvt.u64.u32 %rd12, %r18; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; st.global.f32 [%rd11], %fx0;\n\
             membar.gl;\n\
         L_F32R_SC_W0:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p5, %r0, 0; @%p5 bra L_F32R_SC_CHK;\n\
             ld.param.u64 %rd21, [p_ctr];\n\
             mov.u32 %r42, %nctaid.x; mov.u32 %r43, %ctaid.y; mad.lo.u32 %r42, %r43, %r42, %r32;\n\
             cvt.u64.u32 %rd22, %r42; shl.b64 %rd22, %rd22, 2; add.u64 %rd21, %rd21, %rd22;\n\
             atom.global.add.u32 %r43, [%rd21], 1; st.shared.u32 [s_done], %r43;\n\
             setp.eq.u32 %p6, %r43, 3; @%p6 st.global.cg.u32 [%rd21], 0;\n\
         L_F32R_SC_CHK:\n\
             bar.sync 0; ld.shared.u32 %r43, [s_done]; setp.ne.u32 %p6, %r43, 3; @%p6 bra L_F32R_EXIT;\n\
             setp.ge.u32 %p7, %r0, %r24; @%p7 bra L_F32R_EXIT;\n\
             ld.param.u64 %rd19, [p_outsc]; setp.eq.u64 %p8, %rd19, 0; @%p8 bra L_F32R_EXIT;\n\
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
         L_F32R_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm86_nvfp4_smem_bn32_multi3_sk4_2b_f32
    //    2-bank ping-pong W+S prefetch + double-buffered s_x[16384] (1 bar.sync/kb!).
    //    0-ULP bit-identical to `sm86_nvfp4_smem_bn32_multi3_sk4_f32`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_smem_bn32_multi3_sk4_2b_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_sc0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_t0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_sc1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_t1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_sc2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,  .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .reg .pred %p<14>, %p_ld, %p_nx;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sx0, %rd_cur_sx, %rd_nxt_sxs;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_t0]; ld.param.u32 %r31, [p_t1];\n\
             mov.u32 %r32, %ctaid.x;\n\
             setp.lt.u32 %p0, %r32, %r30; @%p0 bra L_M32B_M0;\n\
             sub.u32 %r32, %r32, %r30;\n\
             setp.lt.u32 %p0, %r32, %r31; @%p0 bra L_M32B_M1;\n\
             sub.u32 %r32, %r32, %r31;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_sc2]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             bra L_M32B_SEL;\n\
         L_M32B_M0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_sc0]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             bra L_M32B_SEL;\n\
         L_M32B_M1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_sc1]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
         L_M32B_SEL:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r33, %r0, 7;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r1, %r1, 3;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r5, %r32, 5; shl.b32 %r38, %r33, 4; add.u32 %r5, %r5, %r38;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M32B_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx256_setup(&mut out);
    out.push_str(
        "    shr.u32 %r15, %r12, 9;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             setp.eq.u32 %p1, %r15, 0; @%p1 bra L_M32B_RED;\n\
             // Prologue: load kb=0 W+S and stage s_x[0]\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             add.u64 %rd20, %rd5, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             add.u64 %rd19, %rd6, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             mov.u32 %r25, 0;\n",
    );
    emit_smem_sx256_load_nobar(&mut out, "%r25", "%rd_sxs0", "cvt.rn.f16x2.f32");
    out.push_str(
        "    bar.sync 0;\n\
         L_M32B_KB:\n\
             and.b32 %r39, %r25, 1; shl.b32 %r39, %r39, 13; cvt.u64.u32 %rd22, %r39; add.u64 %rd_cur_sx, %rd_sx0, %rd22;\n\
             add.u32 %r40, %r25, 1;\n\
             setp.lt.u32 %p_nx, %r40, %r15;\n\
             @!%p_nx bra L_M32B_MMA;\n\
             // Prefetch next kb W+S into %rwn/%hsan/%hsbn AND stage s_x[next&1] BEFORE current MMAs!\n\
             shl.b32 %r28, %r40, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd20];\n\
             shl.b32 %r28, %r40, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd19];\n\
             and.b32 %r41, %r40, 1; shl.b32 %r41, %r41, 13; cvt.u64.u32 %rd23, %r41; add.u64 %rd_nxt_sxs, %rd_sxs0, %rd23;\n",
    );
    emit_smem_sx256_load_nobar(&mut out, "%r40", "%rd_nxt_sxs", "cvt.rn.f16x2.f32");
    out.push_str("L_M32B_MMA:\n");
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_cur_sx", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    @!%p_nx bra L_M32B_RED;\n\
             bar.sync 0;\n\
             mov.u32 %rw0, %rwn0; mov.u32 %rw1, %rwn1; mov.u32 %rw2, %rwn2; mov.u32 %rw3, %rwn3;\n\
             mov.u32 %rw4, %rwn4; mov.u32 %rw5, %rwn5; mov.u32 %rw6, %rwn6; mov.u32 %rw7, %rwn7;\n\
             mov.b16 %hsa, %hsan; mov.b16 %hsb, %hsbn;\n\
             mov.u32 %r25, %r40;\n\
             bra L_M32B_KB;\n\
         L_M32B_RED:\n\
             bar.sync 0;\n\
             mov.u64 %rd8, s_x;\n\
             shl.b32 %r26, %r33, 11; shl.b32 %r38, %r1, 9; add.u32 %r26, %r26, %r38;\n\
             shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M32B_EXIT;\n\
             shl.b32 %r38, %r33, 11; add.u32 %r38, %r38, %r27;\n\
             cvt.u64.u32 %rd10, %r38; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M32B_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M32B_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M32B_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm86_nvfp4_dec_bn16_k4096_2b_f32
    //    Zero-atomic 1-pass K=4096 out_proj (`Grid=(N/16, ceil(M/8), 1)`, Block=128).
    //    2-bank ping-pong W+S + double-buffered s_x[16384] + exact 8-leaf binary tree
    //    in s_tree[4096] -> 0-ULP bit-identical to `dec_1tile_bn16_gz8_fused`!
    // ========================================================================
    out.push_str(
        ".visible .entry sm86_nvfp4_dec_bn16_k4096_2b_f32(\n\
             .param .u64 p_x, .param .u64 p_w, .param .u64 p_s,\n\
             .param .f32 p_scale2, .param .u64 p_out, .param .u64 p_accum_scale,\n\
             .param .u32 p_M, .param .u32 p_N, .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[16384];\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .shared .align 16 .b8 s_tree[4096];\n\
             .reg .pred %p<14>, %p_ld, %p_nx;\n\
             .reg .b16  %hsa, %hsb, %hsan, %hsbn;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<8>, %rwn<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0, %rd_cur_sx;\n\
             .reg .f32  %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fx<8>, %fsc2, %fas0, %fas1, %fo;\n\
             ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w]; ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out]; ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D4K_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9, %r7, %r11; setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             shl.b32 %r17, %r13, 3; cvt.u64.u32 %rd17, %r17;\n\
             shl.b32 %r18, %r1, 6; cvt.u64.u32 %rd8, %r18; add.u64 %rd5, %rd5, %rd8;\n\
             shl.b32 %r18, %r1, 3; cvt.u64.u32 %rd8, %r18; add.u64 %rd6, %rd6, %rd8;\n",
    );
    emit_smem_sx128_setup(&mut out);
    out.push_str(
        "    // Prologue: load kb=0 W+S and stage s_x[0]\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa, 0; mov.b16 %hsb, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];\n\
             add.u64 %rd20, %rd5, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             @%p9  ld.global.nc.b16 %hsa, [%rd6];\n\
             add.u64 %rd19, %rd6, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsb, [%rd19];\n\
             mov.u32 %r25, 0;\n\
             mov.u64 %rd22, 0;\n",
    );
    emit_smem_sx128_load_nobar(&mut out, "%r25", "%rd22", "cvt.rn.f16x2.f32");
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
         L_D4K_KB:\n\
             and.b32 %r39, %r25, 1; shl.b32 %r39, %r39, 13; cvt.u64.u32 %rd22, %r39; add.u64 %rd_cur_sx, %rd_sx0, %rd22;\n\
             add.u32 %r40, %r25, 1;\n\
             setp.lt.u32 %p_nx, %r40, 8;\n\
             @!%p_nx bra L_D4K_MMA;\n\
             shl.b32 %r28, %r40, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rwn0, 0; mov.u32 %rwn1, 0; mov.u32 %rwn2, 0; mov.u32 %rwn3, 0;\n\
             mov.u32 %rwn4, 0; mov.u32 %rwn5, 0; mov.u32 %rwn6, 0; mov.u32 %rwn7, 0;\n\
             @%p9  ld.global.nc.v4.u32 {%rwn0, %rwn1, %rwn2, %rwn3}, [%rd20];\n\
             add.u64 %rd20, %rd20, %rd16;\n\
             @%p10 ld.global.nc.v4.u32 {%rwn4, %rwn5, %rwn6, %rwn7}, [%rd20];\n\
             shl.b32 %r28, %r40, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsan, 0; mov.b16 %hsbn, 0;\n\
             @%p9  ld.global.nc.b16 %hsan, [%rd19];\n\
             add.u64 %rd19, %rd19, %rd17;\n\
             @%p10 ld.global.nc.b16 %hsbn, [%rd19];\n\
             and.b32 %r41, %r40, 1; shl.b32 %r41, %r41, 13; cvt.u64.u32 %rd23, %r41;\n",
    );
    emit_smem_sx128_load_nobar(&mut out, "%r40", "%rd23", "cvt.rn.f16x2.f32");
    out.push_str(
        "L_D4K_MMA:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    emit_smem_bn16_substeps_at(&mut out, "%rw", "%hsa", "%hsb", "%rd_cur_sx", "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    mov.u64 %rd8, s_red; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D4K_NEXT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mov.u64 %rd11, s_tree; shl.b32 %r42, %r25, 9; add.u32 %r42, %r42, %r27;\n\
             cvt.u64.u32 %rd12, %r42; add.u64 %rd11, %rd11, %rd12;\n\
             st.shared.v4.f32 [%rd11], {%fa0, %fa1, %fa2, %fa3};\n\
         L_D4K_NEXT:\n\
             @!%p_nx bra L_D4K_TREE;\n\
             bar.sync 0;\n\
             mov.u32 %rw0, %rwn0; mov.u32 %rw1, %rwn1; mov.u32 %rw2, %rwn2; mov.u32 %rw3, %rwn3;\n\
             mov.u32 %rw4, %rwn4; mov.u32 %rw5, %rwn5; mov.u32 %rw6, %rwn6; mov.u32 %rw7, %rwn7;\n\
             mov.b16 %hsa, %hsan; mov.b16 %hsb, %hsbn;\n\
             mov.u32 %r25, %r40;\n\
             bra L_D4K_KB;\n\
         L_D4K_TREE:\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D4K_EXIT;\n\
             mov.u64 %rd11, s_tree; cvt.u64.u32 %rd12, %r27; add.u64 %rd11, %rd11, %rd12;\n\
             // Exact 8-leaf binary tree: ((b0+b1)+(b2+b3)) + ((b4+b5)+(b6+b7)) -> 0-ULP == gz=8!\n\
             ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd11 +    0];\n\
             ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd11 +  512];\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
             ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd11 + 1024];\n\
             ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11 + 1536];\n\
             add.rn.f32 %fc0, %fc0, %fd0; add.rn.f32 %fc1, %fc1, %fd1; add.rn.f32 %fc2, %fc2, %fd2; add.rn.f32 %fc3, %fc3, %fd3;\n\
             add.rn.f32 %fa0, %fa0, %fc0; add.rn.f32 %fa1, %fa1, %fc1; add.rn.f32 %fa2, %fa2, %fc2; add.rn.f32 %fa3, %fa3, %fc3;\n\
             ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd11 + 2048];\n\
             ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd11 + 2560];\n\
             add.rn.f32 %fb0, %fb0, %fc0; add.rn.f32 %fb1, %fb1, %fc1; add.rn.f32 %fb2, %fb2, %fc2; add.rn.f32 %fb3, %fb3, %fc3;\n\
             ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd11 + 3072];\n\
             ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11 + 3584];\n\
             add.rn.f32 %fc0, %fc0, %fd0; add.rn.f32 %fc1, %fc1, %fd1; add.rn.f32 %fc2, %fc2, %fd2; add.rn.f32 %fc3, %fc3, %fd3;\n\
             add.rn.f32 %fb0, %fb0, %fc0; add.rn.f32 %fb1, %fb1, %fc1; add.rn.f32 %fb2, %fb2, %fc2; add.rn.f32 %fb3, %fb3, %fc3;\n\
             add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1; add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D4K_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             @!%p5 bra L_D4K_ST0;\n\
             cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;\n\
             ld.global.nc.f32 %fas0, [%rd14];\n\
             @%p9  ld.global.f32 %fo, [%rd11 +  0];\n\
             @%p9  fma.rn.f32 %fa0, %fa0, %fas0, %fo;\n\
             @%p10 ld.global.f32 %fo, [%rd11 + 32];\n\
             @%p10 fma.rn.f32 %fa2, %fa2, %fas0, %fo;\n\
         L_D4K_ST0:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D4K_EXIT;\n\
             cvt.u64.u32 %rd13, %r11; shl.b64 %rd13, %rd13, 2; add.u64 %rd11, %rd11, %rd13;\n\
             @!%p5 bra L_D4K_ST1;\n\
             add.u32 %r29, %r29, 1;\n\
             cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd4, %rd14;\n\
             ld.global.nc.f32 %fas1, [%rd14];\n\
             @%p9  ld.global.f32 %fo, [%rd11 +  0];\n\
             @%p9  fma.rn.f32 %fa1, %fa1, %fas1, %fo;\n\
             @%p10 ld.global.f32 %fo, [%rd11 + 32];\n\
             @%p10 fma.rn.f32 %fa3, %fa3, %fas1, %fo;\n\
         L_D4K_ST1:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D4K_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

pub fn build_sm86_fast32_ptx(cc_major: u32, cc_minor: u32) -> String {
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
