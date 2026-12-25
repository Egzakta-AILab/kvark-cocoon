//! Arena B V13 Full-Wave BN=8 NVFP4 Decode/MoE + Fused Router/SharedGU/Scalar + Non-Hopper BF16 TC QSA (`ptx_sm120_fast13.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched):
//!
//!  1. `sm120_nvfp4_zstc_dec_bm8_bn8_sk4_f32`            - Full-wave BN=8 zero-shuffle m16n8k16 TC NVFP4 decode (2x CTAs, 0-ULP == fast9/fast12/fast10)
//!  2. `sm120_nvfp4_zstc_router_shgu_shs_bm8_bn8_sk4_f32`- 1-launch fused Router + Shared Gate+Up+SwiGLU + BF16 Scalar (97 CTAs, 0-ULP == fast9 + fast12)
//!  3. `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_f32`          - Dual-mode (slab/ptrtbl) BN=8 zero-shuffle TC MoE GU+SwiGLU (512 CTAs = 3.01 waves on 170-SM 5090, 0-ULP == fast9)
//!  4. `sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_f32`        - Dual-mode (slab/ptrtbl) BN=8 zero-shuffle TC MoE Down+Weight+Scatter (2048 CTAs, 0-ULP == fast9)
//!  5. `sm120_moe_reduce8_fma_sh_v4_f32`                 - Vectorized v4.f32 0-ULP 8-expert reduce + fma(sh_out, sh_scalar, sum) for hybrid overlap and launch fusion
//!  6. `sm120_qsa_scores_bf16_tc_f32`                    - Non-Hopper m16n8k16 BF16 Tensor Core QSA Indexer Scorer (0-bank-conflict s_k, 8x Q register reuse, contiguous+paged)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast13.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit 8 zero-shuffle BN=8 `m16n8k16` substeps streaming `X` directly from L1/L2 (`v4.f32`).
/// Expects `%rw0..%rw3` (32 FP4 weights for row `g`), `%sca0/%sca1`, `%ma1 = 0`, `%ma3 = 0`,
/// `%rd24 = &X[tok_g, k_base + t*32]`, `%pr0 = (tok_g < lim)`.
fn emit_zstc_bn8_substeps(out: &mut String, acc: &str) {
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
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

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` on `v2.f32` from
/// `[ptr + 0, 256, 512, 768]` into `d0, d1` (exact 0-ULP match to `fast9` `s_red`).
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

/// Emit deterministic 32-lane warp butterfly sum into `reg`.
fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(64_000);

    // ========================================================================
    // 1. sm120_nvfp4_zstc_dec_bm8_bn8_sk4_f32
    //    Full-wave BN=8 zero-shuffle m16n8k16 TC NVFP4 decode.
    //    Grid: (ceil(N/8), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 1,024 B, K % 128 == 0.
    //    0-ULP bit-identical to fast9/fast12/fast10 across M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_dec_bm8_bn8_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[1024];\n\
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<38>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<26>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D13_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_D13_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D13_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_D13_KB;\n\
         L_D13_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D13_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D13_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         L_D13_S0:\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D13_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         L_D13_S1:\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_D13_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_zstc_router_shgu_shs_bm8_bn8_sk4_f32
    //    1-launch fused Router (optional if p_nr > 0) + Shared Gate+Up+SwiGLU (BN=8)
    //    + BF16 shared_expert_gate scalar (optional if p_wsc_bf16 != 0).
    //    Grid: (nr/8 + ish/8 + has_sc, ceil(M/8), 1), Block: (128, 1, 1), SMEM: 2,048 B.
    //    Requires K % 128 == 0, nr % 8 == 0, ish % 8 == 0.
    //    0-ULP identical to fast9 zstc_dec + fast9/fast12 zstc_swiglu + L_SS12_SCALAR!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_router_shgu_shs_bm8_bn8_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr,\n\
             .param .u64 p_sr,\n\
             .param .f32 p_s2r,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RS13_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 3; // tr = nr / 8\n\
             shr.u32 %r34, %r31, 3; // tsh = ish / 8\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_RS13_RTR;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_RS13_SHGU;\n\
             bra L_RS13_SCALAR;\n\
         \n\
         L_RS13_RTR:\n\
             ld.param.u64 %rd1, [p_wr]; ld.param.u64 %rd2, [p_sr]; ld.param.f32 %fsg, [p_s2r];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_RS13_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RS13_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_RS13_RKB;\n\
         L_RS13_RRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fg0, %fg1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_RS13_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RS13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_RS13_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3, [p_outsh];\n\
             mov.u32 %r11, %r31;\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_RS13_SKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RS13_SRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // Gate\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    // Up\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd26, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_RS13_SKB;\n\
         L_RS13_SRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_RS13_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             add.u64 %rd10, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RS13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS13_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_RS13_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16];\n\
             ld.param.u64 %rd5, [p_outsc];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_RS13_EXIT;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r18, %r0, 3;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_RS13_SCL:\n\
             setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_RS13_SCRED;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];\n\
             shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
             shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
             shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
             shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
             shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS13_SCN;");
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
    out.push_str(
        "L_RS13_SCN:\n\
             add.u32 %r18, %r18, 1024; bra L_RS13_SCL;\n\
         L_RS13_SCRED:\n\
             mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS13_SCSYNC;");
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
        "L_RS13_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_RS13_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_RS13_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_f32
    //    Dual-mode (slab / ptrtbl, NULL early-exit) BN=8 zero-shuffle TC MoE GU+SwiGLU.
    //    Grid: (I/8, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 2,048 B.
    //    512 CTAs at M=1 (3.01 waves on 170-SM RTX 5090, 4.00 waves on 128-SM RTX 4090).
    //    0-ULP placement-invariant and M=1..64 batch-invariant (0-ULP == fast9/fast10)!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_f32(\n\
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
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fx<4>, %ft<2>, %fgsc2, %fusc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_act_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26, [p_off_gw]; ld.param.u32 %r27, [p_off_gs];\n\
             ld.param.u32 %r32, [p_off_uw]; ld.param.u32 %r33, [p_off_us];\n\
             ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MGU13_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MGU13_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MGU13_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MGU13_BASE_OK;\n\
         L_MGU13_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MGU13_EXIT;\n\
         L_MGU13_BASE_OK:\n\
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
             cvt.u64.u32 %rd5, %r26; add.u64 %rd5, %rd8, %rd5; add.u64 %rd5, %rd5, %rd9;\n\
             cvt.u64.u32 %rd26, %r32; add.u64 %rd26, %rd8, %rd26; add.u64 %rd26, %rd26, %rd9;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd9, %r7, %r13; cvt.u64.u32 %rd10, %r16; add.u64 %rd9, %rd9, %rd10;\n\
             cvt.u64.u32 %rd6, %r27; add.u64 %rd6, %rd8, %rd6; add.u64 %rd6, %rd6, %rd9;\n\
             cvt.u64.u32 %rd27, %r33; add.u64 %rd27, %rd8, %rd27; add.u64 %rd27, %rd27, %rd9;\n\
             mul.wide.u32 %rd9, %r35, %r34; shl.b64 %rd9, %rd9, 2; add.u64 %rd14, %rd3, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.u32 %r6, 0;\n\
         L_MGU13_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MGU13_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MGU13_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MGU13_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_MGU13_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MGU13_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // Gate\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    // Up\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd26, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd27, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_MGU13_KB;\n\
         L_MGU13_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MGU13_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2;\n\
             add.u64 %rd10, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MGU13_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MGU13_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg1;\n\
         L_MGU13_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MGU13_EXIT;\n\
             bar.sync 0;\n\
             bra L_MGU13_T0;\n\
         L_MGU13_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_f32
    //    Dual-mode (slab / ptrtbl, NULL early-exit) BN=8 zero-shuffle TC MoE Down+Weight+Scatter.
    //    Grid: (H/8, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 1,024 B.
    //    0-ULP placement-invariant and M=1..64 batch-invariant (0-ULP == fast9)!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_f32(\n\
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
             .reg .pred %p<10>, %pr0;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<34>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2, %fw;\n\
             ld.param.u64 %rd0, [p_act_in];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd32, [p_ptrs];\n\
             ld.param.u64 %rd2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_bucket_pairs];\n\
             ld.param.u64 %rd4, [p_bucket_wts];\n\
             ld.param.u64 %rd13, [p_bucket_cnt];\n\
             ld.param.u64 %rd17, [p_tmp_out];\n\
             ld.param.u64 %rd18, [p_stride];\n\
             ld.param.u32 %r26, [p_off_dw]; ld.param.u32 %r27, [p_off_ds];\n\
             ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r34, [p_max_m];\n\
             mov.u32 %r35, %ctaid.y; add.u32 %r35, %r35, 256;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r35, [%rd8];\n\
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN13_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN13_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MDN13_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN13_BASE_OK;\n\
         L_MDN13_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN13_EXIT;\n\
         L_MDN13_BASE_OK:\n\
             mul.lo.u32 %r37, %r35, 3; add.u32 %r37, %r37, 2;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fsc2, [%rd9];\n\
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
             add.u64 %rd14, %rd3, %rd9;\n\
             add.u64 %rd15, %rd4, %rd9;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.u32 %r6, 0;\n\
         L_MDN13_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN13_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN13_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN13_XP_OK:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_MDN13_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MDN13_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps(&mut out, "{%fa0, %fa1, %fa2, %fa3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4;\n\
             bra L_MDN13_KB;\n\
         L_MDN13_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MDN13_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN13_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             mul.rn.f32 %fa0, %fa0, %fw;\n\
             st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN13_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             mul.rn.f32 %fa1, %fa1, %fw;\n\
             st.global.f32 [%rd11], %fa1;\n\
         L_MDN13_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN13_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN13_T0;\n\
         L_MDN13_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm120_moe_reduce8_fma_sh_v4_f32
    //    Universal non-Hopper 0-ULP 8-expert ascending reduce + fma(sh_out, sh_scalar, sum).
    //    Note: p_sh_scalar ALREADY holds sigmoid(dot), NOT raw dot!
    //    If p_sh_out == 0, stores pure 8-expert sum.
    //    Grid: (ceil(H/512), M, 1), Block: (128, 1, 1), H % 4 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_moe_reduce8_fma_sh_v4_f32(\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_sh_out,\n\
             .param .u64 p_sh_scalar,\n\
             .param .u64 p_y,\n\
             .param .u32 p_H\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32  %r<6>;\n\
             .reg .u64  %rd<10>;\n\
             .reg .f32  %fa<4>, %fb<4>, %fs;\n\
             ld.param.u64 %rd0, [p_tmp];\n\
             ld.param.u64 %rd1, [p_sh_out];\n\
             ld.param.u64 %rd2, [p_sh_scalar];\n\
             ld.param.u64 %rd3, [p_y];\n\
             ld.param.u32 %r0, [p_H];\n\
             mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 7; mov.u32 %r2, %tid.x; add.u32 %r1, %r1, %r2; shl.b32 %r1, %r1, 2;\n\
             setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_R8S13_EXIT;\n\
             mov.u32 %r3, %ctaid.y;\n\
             cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 2;\n\
             shl.b32 %r4, %r3, 3;\n\
             mul.wide.u32 %rd5, %r4, %r0; cvt.u64.u32 %rd6, %r1; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd7, %rd0, %rd5;\n\
             ld.global.nc.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd7]; add.u64 %rd7, %rd7, %rd4;\n",
    );
    for _ in 1..8 {
        out.push_str(
            "    ld.global.nc.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd7]; add.u64 %rd7, %rd7, %rd4;\n\
                 add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1;\n\
                 add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;\n",
        );
    }
    out.push_str(
        "    mul.wide.u32 %rd8, %r3, %r0; add.u64 %rd8, %rd8, %rd6; shl.b64 %rd8, %rd8, 2;\n\
             setp.ne.u64 %p1, %rd1, 0; @!%p1 bra L_R8S13_ST;\n\
             cvt.u64.u32 %rd9, %r3; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;\n\
             ld.global.nc.f32 %fs, [%rd9];\n\
             add.u64 %rd9, %rd1, %rd8;\n\
             ld.global.nc.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd9];\n\
             fma.rn.f32 %fa0, %fb0, %fs, %fa0; fma.rn.f32 %fa1, %fb1, %fs, %fa1;\n\
             fma.rn.f32 %fa2, %fb2, %fs, %fa2; fma.rn.f32 %fa3, %fb3, %fs, %fa3;\n\
         L_R8S13_ST:\n\
             add.u64 %rd8, %rd3, %rd8;\n\
             st.global.v4.f32 [%rd8], {%fa0, %fa1, %fa2, %fa3};\n\
         L_R8S13_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 6. sm120_qsa_scores_bf16_tc_f32
    //    Portable SM80+ / Blackwell m16n8k16 BF16 Tensor Core QSA Indexer Scorer.
    //    Grid: (ceil(score_stride / 256), ceil(tile_m / 16), 1), Block: (128, 1, 1).
    //    SMEM: s_k[8704] (32 rows x 272 B padded -> exact 0-way bank conflict!).
    //    Preloads Q[16, 128] into %qa0..%qa31 ONCE per CTA (8x Q reuse across 256 K-blocks),
    //    loops 8 passes of 32 K-blocks, fuses ReLU + exact 4-head butterfly ((h0+h1)+(h2+h3))
    //    + 1/sqrt(128) scale. Supports both contiguous (p_block_tables == 0) and paged KV pools.
    //    0-ULP invariant across tile_m, row_off, and contiguous vs paged!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_qsa_scores_bf16_tc_f32(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k_comp_bf16,\n\
             .param .u64 p_block_tables,\n\
             .param .u64 p_slot_ids,\n\
             .param .u64 p_pos_arr,\n\
             .param .u64 p_scores,\n\
             .param .u32 p_row_off,\n\
             .param .u32 p_tile_m,\n\
             .param .u32 p_score_stride,\n\
             .param .u32 p_max_blocks,\n\
             .param .u32 p_topk\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_k[8704];\n\
             .reg .pred %p<12>, %p_qu, %p_ql, %p_pg, %p_v0, %p_v1;\n\
             .reg .b32  %qa<32>, %mb<2>;\n\
             .reg .u32  %r<44>, %rw<4>;\n\
             .reg .u64  %rd<24>;\n\
             .reg .f32  %fa<16>, %fx<4>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_q];\n\
             ld.param.u64 %rd1, [p_k_comp_bf16];\n\
             ld.param.u64 %rd2, [p_block_tables];\n\
             ld.param.u64 %rd3, [p_slot_ids];\n\
             ld.param.u64 %rd4, [p_pos_arr];\n\
             ld.param.u64 %rd5, [p_scores];\n\
             ld.param.u32 %r10, [p_row_off];\n\
             ld.param.u32 %r11, [p_tile_m];\n\
             ld.param.u32 %r12, [p_score_stride];\n\
             ld.param.u32 %r13, [p_max_blocks];\n\
             ld.param.u32 %r14, [p_topk];\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 8;        // j_cta = ctaid.x * 256\n\
             mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 4;        // m_base = ctaid.y * 16\n\
             setp.ge.u32 %p0, %r7, %r11; @%p0 bra L_QSA13_EXIT;\n\
             ld.global.u32 %r15, [%rd4];                        // base_pos = pos_arr[0]\n\
             add.u32 %r16, %r7, 16; min.u32 %r16, %r16, %r11;\n\
             sub.u32 %r16, %r16, 1;                             // last_m\n\
             add.u32 %r17, %r15, %r10; add.u32 %r17, %r17, %r16;\n\
             add.u32 %r17, %r17, 1; shr.u32 %r17, %r17, 2;      // max_vis\n\
             setp.le.u32 %p0, %r17, %r14;\n\
             setp.ge.u32 %p1, %r6, %r17;\n\
             or.pred %p0, %p0, %p1;\n\
             @%p0 bra L_QSA13_EXIT;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             // Warp w owns 4 tokens = 16 rows: tok0 = m_base + w*4 + (gid>>2), tok1 = tok0 + 2, qh = gid & 3\n\
             shl.b32 %r18, %r1, 2; shr.u32 %r19, %r3, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r7, %r18; // tok0\n\
             add.u32 %r19, %r18, 2;                                                                         // tok1\n\
             and.b32 %r20, %r3, 3;                                                                          // qh\n\
             setp.lt.u32 %p_qu, %r18, %r11;\n\
             setp.lt.u32 %p_ql, %r19, %r11;\n\
             // Preload Q[tok0, qh, 0..128] and Q[tok1, qh, 0..128] -> %qa0..%qa31 (BF16)\n\
             add.u32 %r21, %r10, %r18; shl.b32 %r21, %r21, 9; shl.b32 %r22, %r20, 7; add.u32 %r21, %r21, %r22;\n\
             shl.b32 %r23, %r4, 1; add.u32 %r21, %r21, %r23;\n\
             cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6; // &Q[row_off+tok0, qh, t*2]\n\
             add.u64 %rd7, %rd6, 4096;                                                // &Q[row_off+tok1, qh, t*2] (+2*512*4B)\n",
    );
    for ks in 0..8usize {
        let a0 = ks * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let off0 = ks * 64;
        let off1 = off0 + 32;
        let _ = writeln!(
            out,
            "    mov.b32 %qa{a0}, 0; mov.b32 %qa{a1}, 0; mov.b32 %qa{a2}, 0; mov.b32 %qa{a3}, 0;\n\
             \x20   @%p_qu ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd6 + {off0}];\n\
             \x20   @%p_qu cvt.rn.bf16x2.f32 %qa{a0}, %fx1, %fx0;\n\
             \x20   @%p_qu ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd6 + {off1}];\n\
             \x20   @%p_qu cvt.rn.bf16x2.f32 %qa{a2}, %fx3, %fx2;\n\
             \x20   @%p_ql ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd7 + {off0}];\n\
             \x20   @%p_ql cvt.rn.bf16x2.f32 %qa{a1}, %fx1, %fx0;\n\
             \x20   @%p_ql ld.global.nc.v2.f32 {{%fx2, %fx3}}, [%rd7 + {off1}];\n\
             \x20   @%p_ql cvt.rn.bf16x2.f32 %qa{a3}, %fx3, %fx2;"
        );
    }
    out.push_str(
        "    // Per-token visibility and output store pointers\n\
             add.u32 %r24, %r15, %r10;\n\
             add.u32 %r25, %r24, %r18; add.u32 %r25, %r25, 1; shr.u32 %r25, %r25, 2; // vis0\n\
             add.u32 %r26, %r24, %r19; add.u32 %r26, %r26, 1; shr.u32 %r26, %r26, 2; // vis1\n\
             setp.eq.u32 %p2, %r20, 0;                                               // is_leader (qh == 0)\n\
             setp.gt.u32 %p3, %r25, %r14; and.pred %p_v0, %p_qu, %p3; and.pred %p_v0, %p_v0, %p2;\n\
             setp.gt.u32 %p4, %r26, %r14; and.pred %p_v1, %p_ql, %p4; and.pred %p_v1, %p_v1, %p2;\n\
             mul.wide.u32 %rd16, %r18, %r12; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd5, %rd16; // &scores[tok0, 0]\n\
             mul.wide.u32 %rd17, %r19, %r12; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd5, %rd17; // &scores[tok1, 0]\n\
             // K-load setup: 128 threads = 8 rows x 16 cols of 16B; s_k row stride = 272 B (0-way bank conflict!)\n\
             sub.u32 %r27, %r17, 1;                                                  // max_vis - 1\n\
             setp.ne.u64 %p_pg, %rd2, 0;                                             // is_paged\n\
             mov.u32 %r28, 0;\n\
             @%p_pg ld.global.u32 %r28, [%rd3];                                      // sid = slot_ids[0]\n\
             mul.lo.u32 %r29, %r28, %r13; cvt.u64.u32 %rd12, %r29; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;\n\
             shr.u32 %r30, %r0, 4; and.b32 %r31, %r0, 15; shl.b32 %r31, %r31, 4;     // r_local (0..7), c_bytes (0..240)\n\
             cvt.u64.u32 %rd13, %r31;\n\
             mov.u64 %rd10, s_k;\n\
             mul.lo.u32 %r32, %r30, 272; add.u32 %r32, %r32, %r31; cvt.u64.u32 %rd11, %r32; add.u64 %rd11, %rd10, %rd11;\n\
             mul.lo.u32 %r33, %r3, 272; shl.b32 %r34, %r4, 2; add.u32 %r33, %r33, %r34;\n\
             cvt.u64.u32 %rd18, %r33; add.u64 %rd18, %rd10, %rd18;                   // &s_k[gid*272 + t*4]\n\
             shl.b32 %r35, %r4, 1;                                                   // t*2\n\
             mov.u32 %r36, 0;                                                        // pass = 0..7 (8 x 32 = 256 K-blocks)\n\
         L_QSA13_PASS:\n\
             shl.b32 %r37, %r36, 5; add.u32 %r37, %r6, %r37;                         // j_pass = j_cta + pass*32\n\
             setp.ge.u32 %p5, %r37, %r17; @%p5 bra L_QSA13_EXIT;\n\
             // Load 32 K-blocks into s_k[32][272 B] (4 iterations x 8 rows)\n\
             mov.u64 %rd19, %rd11;\n\
             mov.u32 %r38, 0;\n\
         L_QSA13_LDK:\n\
             shl.b32 %r39, %r38, 3; add.u32 %r39, %r39, %r30;                        // row_k = p*8 + r_local\n\
             add.u32 %r40, %r37, %r39; min.u32 %r40, %r40, %r27;                     // j_safe\n\
             @%p_pg bra L_QSA13_KPAGED;\n\
             cvt.u64.u32 %rd14, %r40; shl.b64 %rd14, %rd14, 8; add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;\n\
             bra L_QSA13_KLD;\n\
         L_QSA13_KPAGED:\n\
             shr.u32 %r41, %r40, 4; and.b32 %r42, %r40, 15;\n\
             cvt.u64.u32 %rd15, %r41; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd12, %rd15;\n\
             ld.global.nc.u32 %r41, [%rd15];\n\
             cvt.u64.u32 %rd14, %r41; shl.b64 %rd14, %rd14, 12;\n\
             cvt.u64.u32 %rd15, %r42; shl.b64 %rd15, %rd15, 8; add.u64 %rd14, %rd14, %rd15;\n\
             add.u64 %rd14, %rd14, %rd13; add.u64 %rd14, %rd1, %rd14;\n\
         L_QSA13_KLD:\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd14];\n\
             st.shared.v4.u32 [%rd19], {%rw0, %rw1, %rw2, %rw3};\n\
             add.u64 %rd19, %rd19, 2176;\n\
             add.u32 %r38, %r38, 1;\n\
             setp.lt.u32 %p6, %r38, 4; @%p6 bra L_QSA13_LDK;\n\
             bar.sync 0;\n",
    );
    for i in 0..16 {
        let _ = write!(out, "    mov.f32 %fa{i}, 0.0;");
        if (i & 3) == 3 {
            out.push('\n');
        }
    }
    for ks in 0..8usize {
        let a0 = ks * 4;
        let a1 = a0 + 1;
        let a2 = a0 + 2;
        let a3 = a0 + 3;
        let ko = ks * 32;
        for nt in 0..4usize {
            let f0 = nt * 4;
            let f1 = f0 + 1;
            let f2 = f0 + 2;
            let f3 = f0 + 3;
            let bo0 = nt * 2176 + ko;
            let bo1 = bo0 + 16;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd18 + {bo0}]; ld.shared.b32 %mb1, [%rd18 + {bo1}];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa{f0}, %fa{f1}, %fa{f2}, %fa{f3}}}, {{%qa{a0}, %qa{a1}, %qa{a2}, %qa{a3}}}, {{%mb0, %mb1}}, {{%fa{f0}, %fa{f1}, %fa{f2}, %fa{f3}}};"
            );
        }
    }
    out.push_str(
        "    // ReLU + exact 4-head butterfly ((h0+h1)+(h2+h3)) + 1/sqrt(128) + causal store\n\
             add.u32 %r39, %r37, %r35;                                               // col_base = j_pass + t*2\n\
             cvt.u64.u32 %rd20, %r39; shl.b64 %rd20, %rd20, 2;\n\
             add.u64 %rd21, %rd16, %rd20;\n\
             add.u64 %rd22, %rd17, %rd20;\n",
    );
    for nt in 0..4usize {
        let f0 = nt * 4;
        let f1 = f0 + 1;
        let f2 = f0 + 2;
        let f3 = f0 + 3;
        let c_off = nt * 8;
        let b_off0 = nt * 32;
        let b_off1 = b_off0 + 4;
        let _ = writeln!(
            out,
            "    max.f32 %fa{f0}, %fa{f0}, 0.0; max.f32 %fa{f1}, %fa{f1}, 0.0; max.f32 %fa{f2}, %fa{f2}, 0.0; max.f32 %fa{f3}, %fa{f3}, 0.0;\n\
             \x20   shfl.sync.bfly.b32 %ft0, %fa{f0}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{f0}, %fa{f0}, %ft0; shfl.sync.bfly.b32 %ft0, %fa{f0}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{f0}, %fa{f0}, %ft0; mul.rn.f32 %fa{f0}, %fa{f0}, 0f3DB504F3;\n\
             \x20   shfl.sync.bfly.b32 %ft1, %fa{f1}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{f1}, %fa{f1}, %ft1; shfl.sync.bfly.b32 %ft1, %fa{f1}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{f1}, %fa{f1}, %ft1; mul.rn.f32 %fa{f1}, %fa{f1}, 0f3DB504F3;\n\
             \x20   shfl.sync.bfly.b32 %ft2, %fa{f2}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{f2}, %fa{f2}, %ft2; shfl.sync.bfly.b32 %ft2, %fa{f2}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{f2}, %fa{f2}, %ft2; mul.rn.f32 %fa{f2}, %fa{f2}, 0f3DB504F3;\n\
             \x20   shfl.sync.bfly.b32 %ft3, %fa{f3}, 4, 0x1f, 0xffffffff; add.rn.f32 %fa{f3}, %fa{f3}, %ft3; shfl.sync.bfly.b32 %ft3, %fa{f3}, 8, 0x1f, 0xffffffff; add.rn.f32 %fa{f3}, %fa{f3}, %ft3; mul.rn.f32 %fa{f3}, %fa{f3}, 0f3DB504F3;\n\
             \x20   add.u32 %r40, %r39, {c_off}; add.u32 %r41, %r40, 1;\n\
             \x20   setp.lt.u32 %p7, %r40, %r25; and.pred %p7, %p7, %p_v0; @%p7 st.global.f32 [%rd21 + {b_off0}], %fa{f0};\n\
             \x20   setp.lt.u32 %p7, %r41, %r25; and.pred %p7, %p7, %p_v0; @%p7 st.global.f32 [%rd21 + {b_off1}], %fa{f1};\n\
             \x20   setp.lt.u32 %p7, %r40, %r26; and.pred %p7, %p7, %p_v1; @%p7 st.global.f32 [%rd22 + {b_off0}], %fa{f2};\n\
             \x20   setp.lt.u32 %p7, %r41, %r26; and.pred %p7, %p7, %p_v1; @%p7 st.global.f32 [%rd22 + {b_off1}], %fa{f3};"
        );
    }
    out.push_str(
        "    add.u32 %r36, %r36, 1;\n\
             setp.lt.u32 %p8, %r36, 8; @!%p8 bra L_QSA13_EXIT;\n\
             bar.sync 0;\n\
             bra L_QSA13_PASS;\n\
         L_QSA13_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) PTX using hardware `cvt.rn.f16x2.e2m1x2` & `e4m3x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_body();
    let mut out = String::with_capacity(raw.len() + 8192);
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
    let mut pre = String::with_capacity(raw.len() + 8192);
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
