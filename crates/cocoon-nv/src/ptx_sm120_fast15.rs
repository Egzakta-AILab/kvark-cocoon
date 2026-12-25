//! Arena B V15 Software-Pipelined 2x Ping-Pong NVFP4 Decode/MoE + Low-Reg BM=8 FP8 K-Tree + Prefill Suite (`ptx_sm120_fast15.rs`).
//!
//! Brand-new PTX module (never loaded on Hopper `use_hopper_wgmma`, leaving all frozen
//! Hopper and prior PTX module hashes 0-ULP untouched):
//!
//!  1. `sm120_nvfp4_zstc_dec_bm8_bn8_sk4_p2_f32`     - 2x ping-pong W/S prefetched BN=8 m16n8k16 TC NVFP4 decode (0-ULP == fast13/fast9)
//!  2. `sm120_nvfp4_zstc_dec_bm8_bn16_sk4_p2_f32`    - 2x ping-pong W/S prefetched BN=16 m16n8k16 TC NVFP4 decode (0-ULP == fast9)
//!  3. `sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_p2_f32`  - Single-load X (%xb0..15) + ping-pong Gate/Up W/S prefetch BN=8 SwiGLU (+optional BF16 scalar, 0-ULP == fast13/fast9)
//!  4. `sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_p2_f32` - 2x ping-pong W/S prefetched fused 2/3-mat BN=16 decode (0-ULP == fast9)
//!  5. `sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32`   - Dual-mode (slab/ptrtbl) single-load X + ping-pong Gate/Up MoE GU+SwiGLU (0-ULP == fast13/fast9)
//!  6. `sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32` - Dual-mode (slab/ptrtbl) 2x ping-pong MoE Down+Weight+Scatter (0-ULP == fast13/fast9)
//!  7. `sm120_bf16_gemm_ab_pair_tc_prefill_f32`      - Non-Hopper m16n8k16 BF16 Tensor Core prefill for GDN a/b pairs (na=32, nb=32, K%64==0)
//!  8. `sm120_hc_gate_mix_v4_f32`                    - Vectorized v4.f32 unrolled hc_count=4 gate mix (0-ULP == q4_hc_gate_mix_f32)
//!  9. `sm120_fp8_decode_bm8_bn16_ktree_f32` (sm_89+)- Low-register (8 acc regs vs 64) BM=8 native FP8 m16n8k32 K-tree decode (0-ULP == tp_fast bm64)
//! 10. `sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s[_tiled]_f32` (sm_120a/121a) - 2-stage K=128 low-reg Blackwell MXF4 MoE prefill GU (0-ULP == fast14/fast5)

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast15.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit 8 zero-shuffle BN=8 `m16n8k16` substeps using weight regs `w_base..w_base+3`,
/// scales `sca0`/`sca1`, streaming `X` directly from `[%rd24 + sub*16]`.
fn emit_zstc_bn8_substeps_w(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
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

/// Emit 8 zero-shuffle BN=8 `m16n8k16` substeps reading preloaded `%xb0..%xb15` (`f16x2`).
fn emit_zstc_bn8_substeps_xb(out: &mut String, acc: &str, w_base: usize, sca0: &str, sca1: &str) {
    for sub in 0..8usize {
        let w_idx = w_base + (sub >> 1);
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { sca0 } else { sca1 };
        let xb0 = sub * 2;
        let xb1 = xb0 + 1;
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%xb{xb0}, %xb{xb1}}}, {acc};"
            );
        }
    }
}

/// Emit 8 zero-shuffle BN=16 `m16n8k16` substeps using weight regs `wa_base..wa_base+3` (row g)
/// and `wb_base..wb_base+3` (row g+8), streaming `X` directly from `[%rd24 + sub*16]`.
fn emit_zstc_bn16_substeps_w(out: &mut String, acc: &str, wa_base: usize, wb_base: usize) {
    for sub in 0..8usize {
        let wa = format!("%rw{}", wa_base + (sub >> 1));
        let wb = format!("%rw{}", wb_base + (sub >> 1));
        let is_hi = (sub & 1) != 0;
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let scb = if sub < 4 { "%scb0" } else { "%scb1" };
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
}

/// Emit preload of 32 contiguous `f32` activations `[%rd24 + 0..128)` into `%xb0..%xb15` (`f16x2`).
fn emit_preload_xb16(out: &mut String, lbl_done: &str) {
    out.push_str(
        "    mov.b32 %xb0,  0; mov.b32 %xb1,  0; mov.b32 %xb2,  0; mov.b32 %xb3,  0;\n\
         \x20   mov.b32 %xb4,  0; mov.b32 %xb5,  0; mov.b32 %xb6,  0; mov.b32 %xb7,  0;\n\
         \x20   mov.b32 %xb8,  0; mov.b32 %xb9,  0; mov.b32 %xb10, 0; mov.b32 %xb11, 0;\n\
         \x20   mov.b32 %xb12, 0; mov.b32 %xb13, 0; mov.b32 %xb14, 0; mov.b32 %xb15, 0;\n",
    );
    let _ = writeln!(out, "    @!%pr0 bra {lbl_done};");
    for sub in 0..8usize {
        let off = sub * 16;
        let b0 = sub * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {off}];\n\
             \x20   cvt.rn.f16x2.f32 %xb{b0}, %fx1, %fx0; cvt.rn.f16x2.f32 %xb{b1}, %fx3, %fx2;"
        );
    }
    let _ = writeln!(out, "{lbl_done}:");
}

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` on `v2.f32` from
/// `[ptr + 0, 256, 512, 768]` into `d0, d1`.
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

/// Emit deterministic 4-warp binary tree reduction on `v4.f32` from `[ptr + 0, 512, 1024, 1536]`.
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

fn build_body() -> String {
    let mut out = String::with_capacity(96_000);

    // ========================================================================
    // 1. sm120_nvfp4_zstc_dec_bm8_bn8_sk4_p2_f32
    //    2x ping-pong W/S prefetched BN=8 m16n8k16 TC NVFP4 decode.
    //    Grid: (ceil(N/8), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 1,024 B, K % 128 == 0.
    //    0-ULP bit-identical to fast13/fast14/fast12/fast9 across M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_dec_bm8_bn8_sk4_p2_f32(\n\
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
             .reg .pred %p<12>, %pr0, %p_nx, %p_ldn;\n\
             .reg .b16  %hsa, %hsb;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>;\n\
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
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D15_EXIT;\n\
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
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D15_RED;\n\
             // Prologue: load first K-block into A-buf (rw0..3, hsa)\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
         L_D15_KB:\n\
             // Phase A: prefetch k+4 into B-buf (rw4..7, hsb), then compute A-buf\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_ldn, %p_nx, %p9;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsb, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_ldn ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_ldn ld.global.nc.b16 %hsb, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_D15_RED;\n\
             // Phase B: prefetch k+8 into A-buf (rw0..3, hsa), then compute B-buf\n\
             mov.u32 %r25, %r30;\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_ldn, %p_nx, %p9;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.b16 %hsa, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_ldn ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_ldn ld.global.nc.b16 %hsa, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsb %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_D15_RED;\n\
             mov.u32 %r25, %r30;\n\
             bra L_D15_KB;\n\
         L_D15_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D15_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D15_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D15_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         L_D15_S0:\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D15_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D15_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         L_D15_S1:\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_D15_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 2. sm120_nvfp4_zstc_dec_bm8_bn16_sk4_p2_f32
    //    2x ping-pong W/S prefetched BN=16 m16n8k16 TC NVFP4 decode (large N > 8192).
    //    Grid: (ceil(N/16), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 2,048 B, K % 128 == 0.
    //    0-ULP bit-identical to fast9/fast12 across M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_dec_bm8_bn16_sk4_p2_f32(\n\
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
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<14>, %pr0, %p_nx, %p_la, %p_lb;\n\
             .reg .b16  %hsa0, %hsb0, %hsa1, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<40>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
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
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_D16_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9,  %r7, %r11;\n\
             setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd16, %r9; add.u64 %rd5, %rd5, %rd16; add.u64 %rd5, %rd1, %rd5;\n\
             mul.wide.u32 %rd17, %r8, %r14; add.u64 %rd17, %rd17, %rd16; add.u64 %rd17, %rd1, %rd17;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd18, %r16; add.u64 %rd6, %rd6, %rd18; add.u64 %rd6, %rd2, %rd6;\n\
             mul.wide.u32 %rd18, %r8, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd18, %rd18, %rd8; add.u64 %rd18, %rd2, %rd18;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_D16_RED;\n\
             // Prologue: load first K-block into A-buf (rw0..7, hsa0/hsb0)\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsb0, 0;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p9  ld.global.nc.b16 %hsa0, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p10 ld.global.nc.b16 %hsb0, [%rd22];\n\
         L_D16_KB:\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_la, %p_nx, %p9; and.pred %p_lb, %p_nx, %p10;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa1, 0; mov.b16 %hsb1, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p_la ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p_lb ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd22];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p_la ld.global.nc.b16 %hsa1, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p_lb ld.global.nc.b16 %hsb1, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    out.push_str(
        "    @!%p_nx bra L_D16_RED;\n\
             mov.u32 %r25, %r30;\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_la, %p_nx, %p9; and.pred %p_lb, %p_nx, %p10;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsb0, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p_la ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p_lb ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p_la ld.global.nc.b16 %hsa0, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p_lb ld.global.nc.b16 %hsb0, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa1 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb1 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 8, 12);
    out.push_str(
        "    @!%p_nx bra L_D16_RED;\n\
             mov.u32 %r25, %r30;\n\
             bra L_D16_KB;\n\
         L_D16_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_D16_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_D16_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D16_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;\n\
         L_D16_S0:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_D16_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_D16_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9  ld.global.f32 %fx1, [%rd11 +  0]; @%p9  fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
             @%p10 ld.global.f32 %fx2, [%rd11 + 32]; @%p10 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;\n\
         L_D16_S1:\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_D16_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 3. sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_p2_f32
    //    Single-load X (%xb0..15) + ping-pong Gate/Up W/S prefetch BN=8 SwiGLU
    //    + optional BF16 shared_expert_gate scalar (when p_wsc_bf16 != 0).
    //    Grid: (ceil(I/8) + (has_sc ? 1 : 0), ceil(M/8), 1), Block: (128, 1, 1), SMEM: 2,048 B.
    //    0-ULP bit-identical to fast13/fast12/fast9 across M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_swiglu_bm8_bn8_sk4_p2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_out,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_I,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %pr0, %p_nx, %p_ldn;\n\
             .reg .b16  %hsg, %hsu;\n\
             .reg .b32  %ma<4>, %xb<16>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsg, %fsu;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SW15_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             add.u32 %r33, %r11, 7; shr.u32 %r33, %r33, 3;\n\
             setp.ge.u32 %p1, %r32, %r33; @%p1 bra L_SW15_SCALAR;\n\
             ld.param.u64 %rd1,  [p_wg]; ld.param.u64 %rd2,  [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3,  [p_out];\n\
             shl.b32 %r5, %r32, 3;\n\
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
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SW15_RED;\n\
             // Prologue: issue BOTH Gate(k0) AND Up(k0) loads simultaneously!\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd19, %rd5,  %rd20; @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd25, %rd20; @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             mov.b16 %hsg, 0; mov.b16 %hsu, 0;\n\
             add.u64 %rd19, %rd6,  %rd20; @%p9 ld.global.nc.b16 %hsg, [%rd19];\n\
             add.u64 %rd19, %rd26, %rd20; @%p9 ld.global.nc.b16 %hsu, [%rd19];\n\
         L_SW15_KB:\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_preload_xb16(&mut out, "L_SW15_XOK");
    out.push_str(
        "    // Gate(k) compute (overlaps Up(k) DRAM latency)\n\
             // @E4M3X2_F16X2 %hsg %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_xb(&mut out, "{%fg0, %fg1, %fg2, %fg3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    // Prefetch Gate(k+4) into rw0..3, hsg BEFORE Up(k) compute!\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_ldn, %p_nx, %p9;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.b16 %hsg, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd5, %rd20;\n\
             @%p_ldn ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd6, %rd20;\n\
             @%p_ldn ld.global.nc.b16 %hsg, [%rd19];\n\
             // Up(k) compute (overlaps Gate(k+4) DRAM latency)\n\
             // @E4M3X2_F16X2 %hsu %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_xb(&mut out, "{%fu0, %fu1, %fu2, %fu3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_SW15_RED;\n\
             // Prefetch Up(k+4) into rw4..7, hsu BEFORE next X preload & Gate(k+4)!\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsu, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd25, %rd20;\n\
             @%p_ldn ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd26, %rd20;\n\
             @%p_ldn ld.global.nc.b16 %hsu, [%rd19];\n\
             mov.u32 %r25, %r30;\n\
             bra L_SW15_KB;\n\
         L_SW15_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SW15_EXIT;\n\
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
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SW15_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SW15_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_SW15_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16];\n\
             ld.param.u64 %rd5, [p_outsc];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_SW15_EXIT;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r18, %r0, 3;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_SW15_SCL:\n\
             setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_SW15_SCRED;\n\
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
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_SW15_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fx0, %fw0, %fs{r}; fma.rn.f32 %fs{r}, %fx1, %fw1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fx2, %fw2, %fs{r}; fma.rn.f32 %fs{r}, %fx3, %fw3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fx4, %fw4, %fs{r}; fma.rn.f32 %fs{r}, %fx5, %fw5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fx6, %fw6, %fs{r}; fma.rn.f32 %fs{r}, %fx7, %fw7, %fs{r};"
        );
    }
    out.push_str(
        "L_SW15_SCN:\n\
             add.u32 %r18, %r18, 1024; bra L_SW15_SCL;\n\
         L_SW15_SCRED:\n\
             mov.u64 %rd8, s_red;\n",
    );
    for r in 0..8 {
        emit_warp_reduce_f32(&mut out, &format!("%fs{r}"));
    }
    out.push_str(
        "    setp.ne.u32 %p2, %r2, 0; @%p2 bra L_SW15_SCSY;\n\
             shl.b32 %r26, %r1, 5; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9 +  0], {%fs0, %fs1, %fs2, %fs3};\n\
             st.shared.v4.f32 [%rd9 + 16], {%fs4, %fs5, %fs6, %fs7};\n\
         L_SW15_SCSY:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p2, %r0, %r24; @%p2 bra L_SW15_EXIT;\n\
             shl.b32 %r26, %r0, 2; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.f32 %fx0, [%rd9 +  0]; ld.shared.f32 %fx1, [%rd9 + 32];\n\
             ld.shared.f32 %fx2, [%rd9 + 64]; ld.shared.f32 %fx3, [%rd9 + 96];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             st.global.f32 [%rd11], %fx0;\n\
         L_SW15_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 4. sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_p2_f32
    //    2x ping-pong W/S prefetched fused 2/3-mat BN=16 decode (0-ULP == fast9).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_zstc_multi3_bm8_bn16_sk4_p2_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .f32 p_s20, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .f32 p_s21, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .f32 p_s22, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<14>, %pr0, %p_nx, %p_la, %p_lb;\n\
             .reg .b16  %hsa0, %hsb0, %hsa1, %hsb1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %scb, %sca0, %sca1, %scb0, %scb1;\n\
             .reg .u32  %r<44>, %rw<16>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fa<4>, %fx<8>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r38, [p_nb0]; ld.param.u32 %r39, [p_nb1];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_M315_EXIT;\n\
             mov.u32 %r40, %ctaid.x;\n\
             add.u32 %r41, %r38, %r39;\n\
             setp.lt.u32 %p11, %r40, %r38; @%p11 bra L_M315_S0;\n\
             setp.lt.u32 %p12, %r40, %r41; @%p12 bra L_M315_S1;\n\
             ld.param.u64 %rd1, [p_w2]; ld.param.u64 %rd2, [p_s2]; ld.param.f32 %fsc2, [p_s22]; ld.param.u64 %rd3, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r40, %r41; shl.b32 %r5, %r5, 4; bra L_M315_GO;\n\
         L_M315_S0:\n\
             ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_s0]; ld.param.f32 %fsc2, [p_s20]; ld.param.u64 %rd3, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r40, 4; bra L_M315_GO;\n\
         L_M315_S1:\n\
             ld.param.u64 %rd1, [p_w1]; ld.param.u64 %rd2, [p_s1]; ld.param.f32 %fsc2, [p_s21]; ld.param.u64 %rd3, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r40, %r38; shl.b32 %r5, %r5, 4;\n\
         L_M315_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p9,  %r7, %r11;\n\
             setp.lt.u32 %p10, %r8, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd16, %r9; add.u64 %rd5, %rd5, %rd16; add.u64 %rd5, %rd1, %rd5;\n\
             mul.wide.u32 %rd17, %r8, %r14; add.u64 %rd17, %rd17, %rd16; add.u64 %rd17, %rd1, %rd17;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd18, %r16; add.u64 %rd6, %rd6, %rd18; add.u64 %rd6, %rd2, %rd6;\n\
             mul.wide.u32 %rd18, %r8, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd18, %rd18, %rd8; add.u64 %rd18, %rd2, %rd18;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_M315_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p9  ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p10 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsb0, 0;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p9  ld.global.nc.b16 %hsa0, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p10 ld.global.nc.b16 %hsb0, [%rd22];\n\
         L_M315_KB:\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_la, %p_nx, %p9; and.pred %p_lb, %p_nx, %p10;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             mov.b16 %hsa1, 0; mov.b16 %hsb1, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p_la ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p_lb ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd22];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p_la ld.global.nc.b16 %hsa1, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p_lb ld.global.nc.b16 %hsb1, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa0 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb0 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, 4);
    out.push_str(
        "    @!%p_nx bra L_M315_RED;\n\
             mov.u32 %r25, %r30;\n\
             add.u32 %r30, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r30, %r15;\n\
             and.pred %p_la, %p_nx, %p9; and.pred %p_lb, %p_nx, %p10;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             mov.b16 %hsa0, 0; mov.b16 %hsb0, 0;\n\
             shl.b32 %r28, %r30, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd21, %rd5,  %rd20; @%p_la ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd21];\n\
             add.u64 %rd22, %rd17, %rd20; @%p_lb ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd22];\n\
             shl.b32 %r28, %r30, 3; cvt.u64.u32 %rd19, %r28;\n\
             add.u64 %rd21, %rd6,  %rd19; @%p_la ld.global.nc.b16 %hsa0, [%rd21];\n\
             add.u64 %rd22, %rd18, %rd19; @%p_lb ld.global.nc.b16 %hsb0, [%rd22];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa1 %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n\
             // @E4M3X2_F16X2 %hsb1 %scb\n\
             prmt.b32 %scb0, %scb, 0, 0x1010; prmt.b32 %scb1, %scb, 0, 0x3232;\n",
    );
    emit_zstc_bn16_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 8, 12);
    out.push_str(
        "    @!%p_nx bra L_M315_RED;\n\
             mov.u32 %r25, %r30;\n\
             bra L_M315_KB;\n\
         L_M315_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 9; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_M315_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v4(&mut out, "%rd10", "%fa0", "%fa1", "%fa2", "%fa3");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_M315_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa0;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa2;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_M315_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9  st.global.f32 [%rd11 +  0], %fa1;\n\
             @%p10 st.global.f32 [%rd11 + 32], %fa3;\n\
         L_M315_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 5. sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32
    //    Dual-mode (slab / ptrtbl, NULL early-exit) single-load X (%xb0..15) +
    //    ping-pong Gate/Up W/S prefetch BN=8 MoE GU+SwiGLU.
    //    Grid: (I/8, min(m*8, 256), 1), Block: (128, 1, 1), SMEM: 2,048 B.
    //    0-ULP placement-invariant & M=1..64 batch-invariant (0-ULP == fast13/fast9)!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_gu_bn8_p2_f32(\n\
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
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MGU15_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MGU15_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MGU15_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MGU15_BASE_OK;\n\
         L_MGU15_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MGU15_EXIT;\n\
         L_MGU15_BASE_OK:\n\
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
         L_MGU15_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MGU15_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MGU15_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             shr.u32 %r17, %r17, 3;\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MGU15_XP_OK:\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MGU15_RED;\n\
             // Prologue: issue BOTH Gate(k0) AND Up(k0) loads!\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd5,  %rd20; ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             add.u64 %rd19, %rd26, %rd20; ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd20, %r28;\n\
             add.u64 %rd19, %rd6,  %rd20; ld.global.nc.b16 %hsg, [%rd19];\n\
             add.u64 %rd19, %rd27, %rd20; ld.global.nc.b16 %hsu, [%rd19];\n\
         L_MGU15_KB:\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n",
    );
    emit_preload_xb16(&mut out, "L_MGU15_XOK");
    out.push_str(
        "    // Gate(k) compute\n\
             // @E4M3X2_F16X2 %hsg %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_xb(&mut out, "{%fg0, %fg1, %fg2, %fg3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    // Prefetch Gate(k+4)\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd5, %rd20;\n\
             @%p_nx ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd6, %rd20;\n\
             @%p_nx ld.global.nc.b16 %hsg, [%rd19];\n\
             // Up(k) compute\n\
             // @E4M3X2_F16X2 %hsu %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_xb(&mut out, "{%fu0, %fu1, %fu2, %fu3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_MGU15_RED;\n\
             // Prefetch Up(k+4)\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd26, %rd20;\n\
             ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd20, %r28; add.u64 %rd19, %rd27, %rd20;\n\
             ld.global.nc.b16 %hsu, [%rd19];\n\
             mov.u32 %r25, %r38;\n\
             bra L_MGU15_KB;\n\
         L_MGU15_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MGU15_NEXT_T0;\n\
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
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MGU15_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MGU15_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd14, %rd11;\n\
             ld.global.nc.u32 %r29, [%rd11];\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fg1;\n\
         L_MGU15_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MGU15_EXIT;\n\
             bar.sync 0;\n\
             bra L_MGU15_T0;\n\
         L_MGU15_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 6. sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32
    //    Dual-mode (slab / ptrtbl, NULL early-exit) 2x ping-pong W/S prefetched
    //    BN=8 zero-shuffle TC MoE Down+Weight+Scatter (0-ULP == fast13/fast9).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_moe_ptrtbl_zstc_down_bn8_p2_f32(\n\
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
             setp.eq.u32 %p0, %r35, 0xffffffff; @%p0 bra L_MDN15_EXIT;\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;\n\
             ld.global.nc.u32 %r10, [%rd8];\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_MDN15_EXIT;\n\
             setp.ne.u64 %p0, %rd32, 0; @%p0 bra L_MDN15_PTRS;\n\
             cvt.u64.u32 %rd8, %r35; mul.lo.u64 %rd8, %rd8, %rd18; add.u64 %rd8, %rd1, %rd8;\n\
             bra L_MDN15_BASE_OK;\n\
         L_MDN15_PTRS:\n\
             cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd32, %rd8;\n\
             ld.global.nc.u64 %rd8, [%rd8];\n\
             setp.eq.u64 %p0, %rd8, 0; @%p0 bra L_MDN15_EXIT;\n\
         L_MDN15_BASE_OK:\n\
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
         L_MDN15_T0:\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_MDN15_EXIT;\n\
             add.u32 %r17, %r6, %r3;\n\
             setp.lt.u32 %pr0, %r17, %r10;\n\
             mov.u64 %rd7, %rd0;\n\
             @!%pr0 bra L_MDN15_XP_OK;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd14, %rd9;\n\
             ld.global.nc.u32 %r17, [%rd9];\n\
             mul.wide.u32 %rd7, %r17, %r12; shl.b32 %r18, %r4, 5; cvt.u64.u32 %rd9, %r18; add.u64 %rd7, %rd7, %rd9;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_MDN15_XP_OK:\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_MDN15_RED;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             ld.global.nc.b16 %hsa, [%rd19];\n\
         L_MDN15_KB:\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_nx ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_nx ld.global.nc.b16 %hsb, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 0, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_MDN15_RED;\n\
             mov.u32 %r25, %r38;\n\
             add.u32 %r38, %r25, 4;\n\
             setp.lt.u32 %p_nx, %r38, %r15;\n\
             shl.b32 %r28, %r38, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             @%p_nx ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r38, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             @%p_nx ld.global.nc.b16 %hsa, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             // @E4M3X2_F16X2 %hsb %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_substeps_w(&mut out, "{%fa0, %fa1, %fa2, %fa3}", 4, "%sca0", "%sca1");
    out.push_str(
        "    @!%p_nx bra L_MDN15_RED;\n\
             mov.u32 %r25, %r38;\n\
             bra L_MDN15_KB;\n\
         L_MDN15_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r28, %r1, 8; shl.b32 %r29, %r2, 3; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd9, %r28; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_MDN15_NEXT_T0;\n\
             cvt.u64.u32 %rd10, %r29; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             shl.b32 %r28, %r4, 1; add.u32 %r28, %r6, %r28;\n\
             setp.lt.u32 %p3, %r28, %r10; @!%p3 bra L_MDN15_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa0, %fa0, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r10; @!%p4 bra L_MDN15_NEXT_T0;\n\
             cvt.u64.u32 %rd11, %r28; shl.b64 %rd11, %rd11, 2;\n\
             add.u64 %rd12, %rd14, %rd11; ld.global.nc.u32 %r29, [%rd12];\n\
             add.u64 %rd12, %rd15, %rd11; ld.global.nc.f32 %fw,  [%rd12];\n\
             mul.rn.f32 %fa1, %fa1, %fw;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd17, %rd11;\n\
             st.global.f32 [%rd11], %fa1;\n\
         L_MDN15_NEXT_T0:\n\
             add.u32 %r6, %r6, 8;\n\
             setp.ge.u32 %p7, %r6, %r10; @%p7 bra L_MDN15_EXIT;\n\
             bar.sync 0;\n\
             bra L_MDN15_T0;\n\
         L_MDN15_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 7. sm120_bf16_gemm_ab_pair_tc_prefill_f32
    //    Non-Hopper m16n8k16 BF16 Tensor Core prefill for GDN a/b pairs (na=32, nb=32, K%64==0).
    //    Grid: (ceil(M/32), 2, 1), Block: (128, 1, 1), SMEM: 9,216 B (padded stride 144 B, 0 bank conflicts).
    //    ctaid.y == 0 -> O_a = X @ W_a^T, ctaid.y == 1 -> O_b = X @ W_b^T.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_bf16_gemm_ab_pair_tc_prefill_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wa,\n\
             .param .u64 p_oa,\n\
             .param .u64 p_wb,\n\
             .param .u64 p_ob,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[4608];\n\
             .shared .align 16 .b8 s_w[4608];\n\
             .reg .pred %p<8>;\n\
             .reg .b32  %ma<4>, %mb<4>, %bx<4>, %bw<4>;\n\
             .reg .u32  %r<32>;\n\
             .reg .u64  %rd<20>;\n\
             .reg .f32  %c<8>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r1, %ctaid.y;\n\
             setp.ne.u32 %p0, %r1, 0; @%p0 bra L_AB15_SELB;\n\
             ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa]; bra L_AB15_GO;\n\
         L_AB15_SELB:\n\
             ld.param.u64 %rd1, [p_wb]; ld.param.u64 %rd2, [p_ob];\n\
         L_AB15_GO:\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 5;\n\
             setp.ge.u32 %p0, %r5, %r10; @%p0 bra L_AB15_EXIT;\n\
             shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31;\n\
             shr.u32 %r4, %r3, 2; and.b32 %r6, %r3, 3;\n\
             // Cooperative load indices: 128 threads load 32x64 (each thread loads 16 elems = 2 chunks of 8)\n\
             // tid -> row = tid >> 2 (0..31), col_chunk = (tid & 3) * 16 (0,16,32,48)\n\
             shr.u32 %r7, %r0, 2; and.b32 %r8, %r0, 3; shl.b32 %r8, %r8, 4;\n\
             add.u32 %r9, %r5, %r7; setp.lt.u32 %p1, %r9, %r10;\n\
             mul.wide.u32 %rd3, %r9, %r12; cvt.u64.u32 %rd4, %r8; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;\n\
             mul.wide.u32 %rd5, %r7, %r12; add.u64 %rd5, %rd5, %rd4; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd1, %rd5;\n\
             // SMEM store pointers (stride 144 B per row, 16 elems = 32 B per thread)\n\
             mul.lo.u32 %r13, %r7, 144; shl.b32 %r14, %r8, 1; add.u32 %r13, %r13, %r14;\n\
             mov.u64 %rd6, s_x; cvt.u64.u32 %rd7, %r13; add.u64 %rd6, %rd6, %rd7;\n\
             mov.u64 %rd8, s_w; add.u64 %rd8, %rd8, %rd7;\n\
             // Warp tile: wm = (warp >> 1) * 16, wn = (warp & 1) * 16\n\
             shr.u32 %r15, %r2, 1; shl.b32 %r15, %r15, 4;\n\
             and.b32 %r16, %r2, 1; shl.b32 %r16, %r16, 4;\n\
             add.u32 %r17, %r15, %r4;\n\
             mul.lo.u32 %r18, %r17, 144; shl.b32 %r19, %r6, 2; add.u32 %r18, %r18, %r19;\n\
             mov.u64 %rd9, s_x; cvt.u64.u32 %rd10, %r18; add.u64 %rd9, %rd9, %rd10;\n\
             add.u32 %r20, %r16, %r4;\n\
             mul.lo.u32 %r21, %r20, 144; add.u32 %r21, %r21, %r19;\n\
             mov.u64 %rd11, s_w; cvt.u64.u32 %rd12, %r21; add.u64 %rd11, %rd11, %rd12;\n\
             mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;\n\
             mov.f32 %c4, 0.0; mov.f32 %c5, 0.0; mov.f32 %c6, 0.0; mov.f32 %c7, 0.0;\n\
             shr.u32 %r22, %r12, 6;\n\
             mov.u32 %r23, 0;\n\
         L_AB15_KB:\n\
             setp.ge.u32 %p2, %r23, %r22; @%p2 bra L_AB15_ST;\n\
             // Load 16 f32 of X -> convert to 16 bf16 (4 x b32 = 16B x 2)\n\
             shl.b32 %r24, %r23, 8; cvt.u64.u32 %rd13, %r24; add.u64 %rd13, %rd3, %rd13;\n\
             mov.b32 %bx0, 0; mov.b32 %bx1, 0; mov.b32 %bx2, 0; mov.b32 %bx3, 0;\n\
             @!%p1 bra L_AB15_XZERO;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd13 + 16];\n\
             cvt.rn.bf16x2.f32 %bx0, %fx1, %fx0; cvt.rn.bf16x2.f32 %bx1, %fx3, %fx2;\n\
             cvt.rn.bf16x2.f32 %bx2, %fx5, %fx4; cvt.rn.bf16x2.f32 %bx3, %fx7, %fx6;\n\
             st.shared.v4.b32 [%rd6 +  0], {%bx0, %bx1, %bx2, %bx3};\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13 + 32];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd13 + 48];\n\
             cvt.rn.bf16x2.f32 %bx0, %fx1, %fx0; cvt.rn.bf16x2.f32 %bx1, %fx3, %fx2;\n\
             cvt.rn.bf16x2.f32 %bx2, %fx5, %fx4; cvt.rn.bf16x2.f32 %bx3, %fx7, %fx6;\n\
             st.shared.v4.b32 [%rd6 + 16], {%bx0, %bx1, %bx2, %bx3};\n\
             bra L_AB15_WLD;\n\
         L_AB15_XZERO:\n\
             st.shared.v4.b32 [%rd6 +  0], {%bx0, %bx1, %bx2, %bx3};\n\
             st.shared.v4.b32 [%rd6 + 16], {%bx0, %bx1, %bx2, %bx3};\n\
         L_AB15_WLD:\n\
             shl.b32 %r24, %r23, 7; cvt.u64.u32 %rd14, %r24; add.u64 %rd14, %rd5, %rd14;\n\
             ld.global.nc.v4.b32 {%bw0, %bw1, %bw2, %bw3}, [%rd14 +  0];\n\
             st.shared.v4.b32 [%rd8 +  0], {%bw0, %bw1, %bw2, %bw3};\n\
             ld.global.nc.v4.b32 {%bw0, %bw1, %bw2, %bw3}, [%rd14 + 16];\n\
             st.shared.v4.b32 [%rd8 + 16], {%bw0, %bw1, %bw2, %bw3};\n\
             bar.sync 0;\n",
    );
    for ks in 0..4usize {
        let ko = ks * 32;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %ma0, [%rd9  + {}]; ld.shared.b32 %ma1, [%rd9  + {}];\n\
             \x20   ld.shared.b32 %ma2, [%rd9  + {}]; ld.shared.b32 %ma3, [%rd9  + {}];\n\
             \x20   ld.shared.b32 %mb0, [%rd11 + {}]; ld.shared.b32 %mb1, [%rd11 + {}];\n\
             \x20   ld.shared.b32 %mb2, [%rd11 + {}]; ld.shared.b32 %mb3, [%rd11 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%c0, %c1, %c2, %c3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%c0, %c1, %c2, %c3}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%c4, %c5, %c6, %c7}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb2, %mb3}}, {{%c4, %c5, %c6, %c7}};",
            ko,
            ko + 8 * 144,
            ko + 16,
            ko + 8 * 144 + 16,
            ko,
            ko + 16,
            ko + 8 * 144,
            ko + 8 * 144 + 16,
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r23, %r23, 1;\n\
             bra L_AB15_KB;\n\
         L_AB15_ST:\n\
             // Store 16x16 per warp to O[M, 32]\n\
             add.u32 %r25, %r5, %r17;\n\
             shl.b32 %r26, %r6, 1; add.u32 %r26, %r16, %r26;\n\
             setp.lt.u32 %p3, %r25, %r10; @!%p3 bra L_AB15_ST2;\n\
             shl.b32 %r27, %r25, 5; add.u32 %r27, %r27, %r26;\n\
             cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15;\n\
             st.global.v2.f32 [%rd15 +  0], {%c0, %c1};\n\
             st.global.v2.f32 [%rd15 + 32], {%c4, %c5};\n\
         L_AB15_ST2:\n\
             add.u32 %r25, %r25, 8;\n\
             setp.lt.u32 %p4, %r25, %r10; @!%p4 bra L_AB15_EXIT;\n\
             shl.b32 %r27, %r25, 5; add.u32 %r27, %r27, %r26;\n\
             cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15;\n\
             st.global.v2.f32 [%rd15 +  0], {%c2, %c3};\n\
             st.global.v2.f32 [%rd15 + 32], {%c6, %c7};\n\
         L_AB15_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 8. sm120_hc_gate_mix_v4_f32
    //    Vectorized v4.f32 unrolled hc_count=4 gate mix (H % 4 == 0).
    //    Grid: (ceil((H/4)/128), M, 1), Block: (128, 1, 1).
    //    0-ULP bit-identical to q4_hc_gate_mix_f32 for hc_count == 4!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_hc_gate_mix_v4_f32(\n\
             .param .u64 p_xn,\n\
             .param .u64 p_gate,\n\
             .param .u64 p_out,\n\
             .param .u32 p_H\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32  %r<8>;\n\
             .reg .u64  %rd<12>;\n\
             .reg .f32  %fa<4>, %fx<4>, %fg<4>, %ft<4>;\n\
             ld.param.u64 %rd0, [p_xn];\n\
             ld.param.u64 %rd1, [p_gate];\n\
             ld.param.u64 %rd2, [p_out];\n\
             ld.param.u32 %r0,  [p_H];\n\
             mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 7; mov.u32 %r2, %tid.x; add.u32 %r1, %r1, %r2;\n\
             shl.b32 %r1, %r1, 2;\n\
             setp.ge.u32 %p0, %r1, %r0; @%p0 bra L_HCG15_EXIT;\n\
             mov.u32 %r3, %ctaid.y;\n\
             shl.b32 %r4, %r3, 2;\n\
             mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;\n\
             cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;\n\
             add.u64 %rd6, %rd0, %rd3;\n\
             add.u64 %rd7, %rd1, %rd3;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    for c in 0..4usize {
        if c > 0 {
            out.push_str("    add.u64 %rd6, %rd6, %rd5; add.u64 %rd7, %rd7, %rd5;\n");
        }
        out.push_str(
            "    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd6];\n\
                 ld.global.nc.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];\n\
                 mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; fma.rn.f32 %fa0, %ft0, %fx0, %fa0;\n\
                 mul.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; fma.rn.f32 %fa1, %ft1, %fx1, %fa1;\n\
                 mul.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; fma.rn.f32 %fa2, %ft2, %fx2, %fa2;\n\
                 mul.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; fma.rn.f32 %fa3, %ft3, %fx3, %fa3;\n",
        );
    }
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             mul.rn.f32 %fa2, %fa2, 0.25; mul.rn.f32 %fa3, %fa3, 0.25;\n\
             mul.wide.u32 %rd8, %r3, %r0; add.u64 %rd8, %rd8, %rd4; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;\n\
             st.global.v4.f32 [%rd8], {%fa0, %fa1, %fa2, %fa3};\n\
         L_HCG15_EXIT:\n\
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
    out.push_str(&build_mxf4_moe_k128_tiled_body());
    out
}

/// Emit `cp.async` stage load for `sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32`.
/// Uses 0-bank-conflict XOR swizzle `c16_swz = c16 ^ ((row >> 1) & 3)` and zero prefetch regs.
fn emit_moe_gu_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x;  add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gx,  %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3], [%rdt4], 16, %r_szx;\n\
         \x20   mov.u64 %rdt3, s_wg; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwg, %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3], [%rdt4], 16, %r_szw;\n\
         \x20   mov.u64 %rdt3, s_wu; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gwu, %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3], [%rdt4], 16, %r_szw;\n\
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

/// Emit `cp.async` stage load for `sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32`.
fn emit_moe_dn_k128_cp_async(out: &mut String, kb_reg: &str, stg_reg: &str) {
    let _ = writeln!(
        out,
        "    shl.b32 %rt0, {kb_reg}, 6; cvt.u64.u32 %rdt0, %rt0;\n\
         \x20   shl.b32 %rt1, {kb_reg}, 3; cvt.u64.u32 %rdt1, %rt1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 12; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_x; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gx, %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3], [%rdt4], 16, %r_szx;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_w; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   add.u64 %rdt4, %rd_gw0, %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3 +    0], [%rdt4], 16, %r_szw0;\n\
         \x20   add.u64 %rdt4, %rd_gw1, %rdt0;\n\
         \x20   cp.async.cg.shared.global [%rdt3 + 4096], [%rdt4], 16, %r_szw1;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 9;  add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_xs; add.u64 %rdt3, %rdt3, %rdt2; add.u64 %rdt4, %rd_gs, %rdt1;\n\
         \x20   @%p_s0 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   shl.b32 %rt2, {stg_reg}, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt2, %rt2;\n\
         \x20   mov.u64 %rdt3, s_ws; add.u64 %rdt3, %rdt3, %rdt2;\n\
         \x20   @%p_s1 cp.async.ca.shared.global [%rdt3], [%rdt4], 8, %r_szs;\n\
         \x20   cp.async.commit_group;"
    );
}

/// Build native Blackwell (`sm_120a`/`sm_121a`, PTX 8.7) 2-stage `cp.async.cg` K=128
/// 0-bank-conflict XOR-swizzled compact-tiled MoE prefill GU & Down kernels with uniform
/// per-warp `bm` early-skip (0-ULP bit-identical to `fast14` & `fast5`).
fn build_mxf4_moe_k128_tiled_body() -> String {
    let mut out = String::with_capacity(48 * 1024);

    // ========================================================================
    // 10. sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32
    //     Grid: (ceil(I/64), total_tiles_cap, 1), Block: (256, 1, 1)
    //     H % 128 == 0, 2-stage cp.async K=128, 25.5 KiB SMEM, 0-ULP == fast14/fast5
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 10. sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32 (cp.async K=128, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_k128_2s_tiled_f32(\n\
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
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_GU15_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 6;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_GU15_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2; add.u64 %rd1, %rd1, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_GU15_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd1, %rdt0;\n\
             ld.global.nc.u32 %r8, [%rdt0];\n\
             shr.u32 %r9, %r8, 3;\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_m;    add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r9;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
         L_GU15_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_GU15_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_GU15_BOK;\n\
         L_GU15_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_GU15_BOK:\n\
             ld.param.u64 %rd3, [p_scale2];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             mul.lo.u32 %r7, %r3, 3; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.f32 %fs2g, [%rdt0 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rdt0 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 7;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             // Cooperative cp.async data offsets (all 256 threads: ld_row = tid>>2, c16 = tid&3)\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             // Global X ptr for ld_row\n\
             setp.lt.u32 %p1, %r17, %r10;\n\
             selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             ld.param.u64 %rd_gx, [p_xb];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx, %rd_gx, %rdt0;\n\
             // Global WG & WU ptrs for ld_row\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11;\n\
             selp.u32 %r_szw, 16, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r21, %r21, %r22;\n\
             mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1;\n\
             ld.param.u32 %rt0, [p_off_gw]; cvt.u64.u32 %rd_gwg, %rt0; add.u64 %rd_gwg, %rd2, %rd_gwg; add.u64 %rd_gwg, %rd_gwg, %rdt0;\n\
             ld.param.u32 %rt0, [p_off_uw]; cvt.u64.u32 %rd_gwu, %rt0; add.u64 %rd_gwu, %rd2, %rd_gwu; add.u64 %rd_gwu, %rd_gwu, %rdt0;\n\
             // Disjoint-warp scale cp.async setup: [0..63]->xs, [64..127]->wgs, [128..191]->wus\n\
             setp.lt.u32 %p_s0, %r0, 64;\n\
             setp.ge.u32 %p1, %r0, 64;  setp.lt.u32 %p2, %r0, 128; and.pred %p_s1, %p1, %p2;\n\
             setp.ge.u32 %p1, %r0, 128; setp.lt.u32 %p2, %r0, 192; and.pred %p_s2, %p1, %p2;\n\
             and.b32 %r23, %r0, 63; shl.b32 %r_ss_off, %r23, 3;\n\
             mov.u32 %r_szs, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_GU15_SC1;\n\
             setp.lt.u32 %p1, %r23, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_m; cvt.u64.u32 %rdt1, %r23; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_xs]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_GU15_SCDN;\n\
         L_GU15_SC1:\n\
             or.pred %p1, %p_s1, %p_s2; @!%p1 bra L_GU15_SCDN;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             sub.u32 %r22, %r11, 1; min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_gs]; ld.param.u32 %rt1, [p_off_us];\n\
             selp.u32 %rt0, %rt0, %rt1, %p_s1;\n\
             cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_GU15_SCDN:\n\
             // Warp MMA layout (4 N-warps x 2 M-warps, identical to fast14)\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             // Uniform per-warp bm skip predicates (0-ULP)\n\
             setp.gt.u32 %p_bm0, %r10, %r26;\n\
             add.u32 %rt0, %r26, 8;  setp.gt.u32 %p_bm1, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 16; setp.gt.u32 %p_bm2, %r10, %rt0;\n\
             add.u32 %rt0, %r26, 24; setp.gt.u32 %p_bm3, %r10, %rt0;\n\
             // Precompute 4 XOR-swizzled column offsets (%rc0..%rc3) + row base offsets in SMEM\n\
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
    emit_moe_gu_k128_cp_async(&mut out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_GU15_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_GU15_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_moe_gu_k128_cp_async(&mut out, "%r_nk", "%rt3");
    out.push_str(
        "L_GU15_COMP:\n\
             @!%p_bm0 bra L_GU15_NEXT;\n\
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
        // Load B (s_x + s_xs) for active bm tiles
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
        // Gate A + MMAs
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
             \x20   @!%p_bm1 bra L_GU15_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg4, %cg5, %cg6, %cg7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%cg4, %cg5, %cg6, %cg7}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
             \x20   @!%p_bm2 bra L_GU15_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg8, %cg9, %cg10, %cg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%cg8, %cg9, %cg10, %cg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
             \x20   @!%p_bm3 bra L_GU15_U_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg12, %cg13, %cg14, %cg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%cg12, %cg13, %cg14, %cg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
             L_GU15_U_{ks2}:\n\
             \x20   mov.u64 %rdt0, s_wu; add.u32 %rt0, %r35, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
             \x20   add.u32 %rt0, %r35, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
             \x20   mov.u64 %rdt3, s_wus; cvt.u64.u32 %rdt4, %rt2; add.u64 %rdt3, %rdt3, %rdt4;\n\
             \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
             \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
             \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu0, %cu1, %cu2, %cu3}}, {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%cu0, %cu1, %cu2, %cu3}}, %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
             \x20   @!%p_bm1 bra L_GU15_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu4, %cu5, %cu6, %cu7}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%cu4, %cu5, %cu6, %cu7}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
             \x20   @!%p_bm2 bra L_GU15_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu8, %cu9, %cu10, %cu11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%cu8, %cu9, %cu10, %cu11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
             \x20   @!%p_bm3 bra L_GU15_D_{ks2};\n\
             \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu12, %cu13, %cu14, %cu15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%cu12, %cu13, %cu14, %cu15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
             L_GU15_D_{ks2}:"
        );
    }
    out.push_str(
        "L_GU15_NEXT:\n\
             @!%p_hn bra L_GU15_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_GU15_KB;\n\
         L_GU15_EPI:\n\
             @!%p_bm0 bra L_GU15_EXIT;\n\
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
            let _ = writeln!(out, "    @!%p_bm{bm} bra L_GU15_EXIT;");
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
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_GU15_E{bm}_R1;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c2};\n\
             L_GU15_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_GU15_E{bm}_DN;\n\
             \x20   mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r30; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   ld.shared.u32 %rt0, [%rdt0];\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r28; add.u64 %rdt0, %rdt0, %rdt1;\n\
             \x20   shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd5, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %cg{c3};\n\
             L_GU15_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_GU15_EXIT:\n    ret;\n}\n");

    // ========================================================================
    // 11. sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32
    //     Grid: (ceil(H/128), total_tiles_cap, 1), Block: (256, 1, 1)
    //     I % 128 == 0, 2-stage cp.async K=128, 26 KiB SMEM, 0-ULP == fast14/fast5
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 11. sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32 (cp.async K=128, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_k128_2s_tiled_f32(\n\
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
             setp.ge.u32 %p0, %r1, %r2; @%p0 bra L_DN15_EXIT;\n\
             add.u32 %r2, %r1, 1024; cvt.u64.u32 %rdt0, %r2; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r2, [%rdt0];\n\
             shr.u32 %r3, %r2, 16;\n\
             and.b32 %r4, %r2, 65535; shl.b32 %r4, %r4, 6;\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd0, %rdt0;\n\
             ld.global.nc.u32 %r5, [%rdt0];\n\
             setp.ge.u32 %p0, %r4, %r5; @%p0 bra L_DN15_EXIT;\n\
             sub.u32 %r10, %r5, %r4; min.u32 %r10, %r10, 64;\n\
             mov.u32 %r0, %tid.x;\n\
             ld.param.u64 %rd1, [p_pairs];\n\
             ld.param.u64 %rd6, [p_wts];\n\
             ld.param.u32 %r6, [p_max_m];\n\
             mul.wide.u32 %rdt0, %r3, %r6; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rd1, %rd1, %rdt0; add.u64 %rd6, %rd6, %rdt0;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_DN15_MSYNC;\n\
             add.u32 %r7, %r4, %r0; cvt.u64.u32 %rdt0, %r7; shl.b64 %rdt0, %rdt0, 2;\n\
             add.u64 %rdt1, %rd1, %rdt0; ld.global.nc.u32 %r8, [%rdt1];\n\
             add.u64 %rdt1, %rd6, %rdt0; ld.global.nc.f32 %fwt, [%rdt1];\n\
             cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2;\n\
             mov.u64 %rdt0, s_orow; add.u64 %rdt0, %rdt0, %rdt1; st.shared.u32 [%rdt0], %r8;\n\
             mov.u64 %rdt0, s_wt;   add.u64 %rdt0, %rdt0, %rdt1; st.shared.f32 [%rdt0], %fwt;\n\
         L_DN15_MSYNC:\n\
             bar.sync 0;\n\
             ld.param.u64 %rd2, [p_slab];\n\
             ld.param.u64 %rd3, [p_ptrs];\n\
             ld.param.u64 %rd4, [p_stride];\n\
             setp.ne.u64 %p0, %rd3, 0; @%p0 bra L_DN15_PTRS;\n\
             cvt.u64.u32 %rdt0, %r3; mul.lo.u64 %rdt0, %rdt0, %rd4; add.u64 %rd2, %rd2, %rdt0;\n\
             bra L_DN15_BOK;\n\
         L_DN15_PTRS:\n\
             cvt.u64.u32 %rdt0, %r3; shl.b64 %rdt0, %rdt0, 3; add.u64 %rdt0, %rd3, %rdt0;\n\
             ld.global.nc.u64 %rd2, [%rdt0];\n\
         L_DN15_BOK:\n\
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
             // Global X (p_ab) ptr for ld_row\n\
             setp.lt.u32 %p1, %r17, %r10;\n\
             selp.u32 %r_szx, 16, 0, %p1;\n\
             mov.u32 %r20, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r17; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r20, [%rdt0];\n\
             ld.param.u64 %rd_gx, [p_ab];\n\
             mul.wide.u32 %rdt0, %r20, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rdt0, %rdt0, %rdt1; add.u64 %rd_gx, %rd_gx, %rdt0;\n\
             // Global W ptrs for ld_row (0..63) and ld_row+64 (64..127)\n\
             ld.param.u32 %rt0, [p_off_dw]; cvt.u64.u32 %rd7, %rt0; add.u64 %rd7, %rd2, %rd7;\n\
             sub.u32 %r22, %r11, 1;\n\
             add.u32 %r21, %r16, %r17; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw0, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; cvt.u64.u32 %rdt1, %r18; add.u64 %rd_gw0, %rd7, %rdt0; add.u64 %rd_gw0, %rd_gw0, %rdt1;\n\
             add.u32 %r21, %r16, %r17; add.u32 %r21, %r21, 64; setp.lt.u32 %p2, %r21, %r11; selp.u32 %r_szw1, 16, 0, %p2;\n\
             min.u32 %r21, %r21, %r22; mul.wide.u32 %rdt0, %r21, %r13; add.u64 %rd_gw1, %rd7, %rdt0; add.u64 %rd_gw1, %rd_gw1, %rdt1;\n\
             // Disjoint-warp scale cp.async: [0..63]->xs, [128..255]->ws\n\
             setp.lt.u32 %p_s0, %r0, 64;\n\
             setp.ge.u32 %p_s1, %r0, 128;\n\
             mov.u32 %r_szs, 0; mov.u32 %r_ss_off, 0; mov.u64 %rd_gs, 0;\n\
             @!%p_s0 bra L_DN15_SC1;\n\
             shl.b32 %r_ss_off, %r0, 3;\n\
             setp.lt.u32 %p1, %r0, %r10; selp.u32 %r_szs, 8, 0, %p1;\n\
             mov.u32 %r24, 0;\n\
             mov.u64 %rdt0, s_orow; cvt.u64.u32 %rdt1, %r0; shl.b64 %rdt1, %rdt1, 2; add.u64 %rdt0, %rdt0, %rdt1;\n\
             @%p1 ld.shared.u32 %r24, [%rdt0];\n\
             ld.param.u64 %rd_gs, [p_as]; mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
             bra L_DN15_SCDN;\n\
         L_DN15_SC1:\n\
             @!%p_s1 bra L_DN15_SCDN;\n\
             sub.u32 %r23, %r0, 128; shl.b32 %r_ss_off, %r23, 3;\n\
             add.u32 %r24, %r16, %r23; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r22;\n\
             ld.param.u32 %rt0, [p_off_ds]; cvt.u64.u32 %rd_gs, %rt0; add.u64 %rd_gs, %rd2, %rd_gs;\n\
             mul.wide.u32 %rdt0, %r24, %r14; add.u64 %rd_gs, %rd_gs, %rdt0;\n\
         L_DN15_SCDN:\n\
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
    emit_moe_dn_k128_cp_async(&mut out, "%r_kb", "%r_st");
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
         L_DN15_KB:\n\
             add.u32 %r_nk, %r_kb, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             @!%p_hn bra L_DN15_COMP;\n\
             xor.b32 %rt3, %r_st, 1;\n",
    );
    emit_moe_dn_k128_cp_async(&mut out, "%r_nk", "%rt3");
    out.push_str(
        "L_DN15_COMP:\n\
             @!%p_bm0 bra L_DN15_NEXT;\n\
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
                 \x20   @!%p_bm1 bra L_DN15_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c4}, %c{c5}, %c{c6}, %c{c7}}}, {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%c{c4}, %c{c5}, %c{c6}, %c{c7}}}, %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   @!%p_bm2 bra L_DN15_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c8}, %c{c9}, %c{c10}, %c{c11}}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%c{c8}, %c{c9}, %c{c10}, %c{c11}}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   @!%p_bm3 bra L_DN15_A{an}_{ks2};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{c12}, %c{c13}, %c{c14}, %c{c15}}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%c{c12}, %c{c13}, %c{c14}, %c{c15}}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};\n\
                 L_DN15_A{an}_{ks2}:",
                a0 = ao, a1 = ao + 512,
                c0 = cb0, c1 = cb0+1, c2 = cb0+2, c3 = cb0+3,
                c4 = cb0+4, c5 = cb0+5, c6 = cb0+6, c7 = cb0+7,
                c8 = cb0+8, c9 = cb0+9, c10 = cb0+10, c11 = cb0+11,
                c12 = cb0+12, c13 = cb0+13, c14 = cb0+14, c15 = cb0+15
            );
        }
    }
    out.push_str(
        "L_DN15_NEXT:\n\
             @!%p_hn bra L_DN15_EPI;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             mov.u32 %r_kb, %r_nk;\n\
             bra L_DN15_KB;\n\
         L_DN15_EPI:\n\
             @!%p_bm0 bra L_DN15_EXIT;\n\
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
            let lbl = format!("DN15_{an}_{bm}");
            if bm > 0 {
                let _ = writeln!(out, "    @!%p_bm{bm} bra L_DN15_ENDAN_{an};");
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
        let _ = writeln!(out, "L_DN15_ENDAN_{an}:");
    }
    out.push_str("L_DN15_EXIT:\n    ret;\n}\n");

    // ========================================================================
    // 12. sm120_mxf4_hc_up_gate_mix_64x64_k256_f32
    //     Fused Blackwell mxf4nvf4 hc.up ([4*H, 256]) + sigmoid + mean_c(g * xn)
    //     Eliminates d_hc_up (67 MB/layer write+read) and q4_hc_gate_mix_f32 (81 launches!).
    //     Grid: (H/64, ceil(M/64), 1), Block: (256, 1, 1), Static SMEM: 27 KiB.
    //     0-ULP bit-identical to mxf4_prefill_128x128_k128_2s_swz + q4_hc_gate_mix_f32!
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 12. sm120_mxf4_hc_up_gate_mix_64x64_k256_f32 (fused hc.up + gate_mix, 0-ULP)\n\
         // ============================================================================\n\
         .visible .entry sm120_mxf4_hc_up_gate_mix_64x64_k256_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[8192];\n\
             .shared .align 16 .b8  s_w[16384];\n\
             .shared .align 16 .u32 s_xs[256];\n\
             .shared .align 16 .u32 s_ws[512];\n\
             .reg .pred %p<12>, %p_sc, %p_m<4>;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<36>, %rt<4>, %rc<4>, %r_sw_off, %r_ss_off, %r_szx, %r_szxs, %r_szw, %r_szws, %r_st, %r_c;\n\
             .reg .u64  %rd<12>, %rd_gw, %rd_gws, %rd_wc_str, %rd_wsc_str, %rd_xn, %rd_h4, %rdt<6>;\n\
             .reg .f32  %fa<16>, %fg<16>, %fsc2, %fx, %ft;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd_xn, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             mov.u32 %r0, %tid.x;\n\
             mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 6;\n\
             mov.u32 %r15, %ctaid.y; shl.b32 %r15, %r15, 6;\n\
             setp.ge.u32 %p0, %r15, %r10; @%p0 bra L_HCU15_EXIT;\n\
             // Cooperative XOR-swizzle offsets: ld_row = tid>>2 (0..63), c16 = tid&3\n\
             shr.u32 %r17, %r0, 2; and.b32 %r18, %r0, 3;\n\
             shr.u32 %r19, %r17, 1; and.b32 %r19, %r19, 3; xor.b32 %r19, %r18, %r19;\n\
             shl.b32 %r_sw_off, %r17, 6; shl.b32 %rt0, %r19, 4; add.u32 %r_sw_off, %r_sw_off, %rt0;\n\
             shl.b32 %r18, %r18, 4;\n\
             // Load s_x (all K=256 = two 4096B halves) ONCE into SMEM\n\
             add.u32 %r20, %r15, %r17; setp.lt.u32 %p1, %r20, %r10; selp.u32 %r_szx, 16, 0, %p1;\n\
             sub.u32 %r21, %r10, 1; min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd0, %rdt0;\n\
             mov.u64 %rdt1, s_x; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global [%rdt1 +    0], [%rdt0 +  0], 16, %r_szx;\n\
             cp.async.cg.shared.global [%rdt1 + 4096], [%rdt0 + 64], 16, %r_szx;\n\
             // Load s_xs (64 rows x 16B = 1024B) via tid < 128 (half = tid>>6, row = tid&63)\n\
             setp.lt.u32 %p_sc, %r0, 128;\n\
             and.b32 %r22, %r0, 63; shr.u32 %r23, %r0, 6;\n\
             shl.b32 %r_ss_off, %r23, 9; shl.b32 %rt0, %r22, 3; add.u32 %r_ss_off, %r_ss_off, %rt0;\n\
             add.u32 %r24, %r15, %r22; setp.lt.u32 %p2, %r24, %r10; selp.u32 %r_szxs, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rdt0, %rd1, %rdt0;\n\
             mov.u64 %rdt1, s_xs; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rdt0], 8, %r_szxs;\n\
             // Setup W_up global ptrs for c=0 and stream strides\n\
             sub.u32 %r21, %r11, 1;\n\
             add.u32 %r20, %r16, %r17; setp.lt.u32 %p1, %r20, %r11; selp.u32 %r_szw, 16, 0, %p1;\n\
             min.u32 %r20, %r20, %r21;\n\
             shl.b32 %rt0, %r20, 7; add.u32 %rt0, %rt0, %r18; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gw, %rd2, %rdt0;\n\
             add.u32 %r24, %r16, %r22; setp.lt.u32 %p2, %r24, %r11; selp.u32 %r_szws, 8, 0, %p2;\n\
             min.u32 %r24, %r24, %r21;\n\
             shl.b32 %rt0, %r24, 4; shl.b32 %rt1, %r23, 3; add.u32 %rt0, %rt0, %rt1; cvt.u64.u32 %rdt0, %rt0; add.u64 %rd_gws, %rd3, %rdt0;\n\
             cvt.u64.u32 %rd_wc_str, %r11; shl.b64 %rd_wc_str, %rd_wc_str, 7;\n\
             cvt.u64.u32 %rd_wsc_str, %r11; shl.b64 %rd_wsc_str, %rd_wsc_str, 4;\n\
             cvt.u64.u32 %rd_h4, %r11; shl.b64 %rd_h4, %rd_h4, 2;\n\
             // Issue c=0 W_up load into stage 0 alongside s_x!\n\
             mov.u64 %rdt1, s_w; cvt.u64.u32 %rdt2, %r_sw_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             cp.async.cg.shared.global [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             mov.u64 %rdt1, s_ws; cvt.u64.u32 %rdt2, %r_ss_off; add.u64 %rdt1, %rdt1, %rdt2;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
             // Warp MMA layout (4 N-warps x 2 M-warps)\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shr.u32 %r25, %r1, 1; shl.b32 %r25, %r25, 4;\n\
             and.b32 %r26, %r1, 1; shl.b32 %r26, %r26, 5;\n\
             shr.u32 %rt0, %r3, 1; shl.b32 %rt1, %r4, 2;\n\
             xor.b32 %rc0, %rt0, 0; shl.b32 %rc0, %rc0, 4; add.u32 %rc0, %rc0, %rt1;\n\
             xor.b32 %rc1, %rt0, 1; shl.b32 %rc1, %rc1, 4; add.u32 %rc1, %rc1, %rt1;\n\
             xor.b32 %rc2, %rt0, 2; shl.b32 %rc2, %rc2, 4; add.u32 %rc2, %rc2, %rt1;\n\
             xor.b32 %rc3, %rt0, 3; shl.b32 %rc3, %rc3, 4; add.u32 %rc3, %rc3, %rt1;\n\
             add.u32 %r27, %r26, %r3; shl.b32 %r28, %r27, 6; shl.b32 %r29, %r27, 3;\n\
             add.u32 %r30, %r25, %r3; shl.b32 %r31, %r30, 6;\n\
             setp.eq.u32 %p0, %r4, 0; add.u32 %rt0, %r30, 8; selp.u32 %r32, %r30, %rt0, %p0; shl.b32 %r32, %r32, 3;\n\
             // Precompute output N-column (r33 = col0, r34 = col0+8) & M-row base (r35)\n\
             add.u32 %r33, %r16, %r25; add.u32 %r33, %r33, %r3;\n\
             add.u32 %r34, %r33, 8;\n\
             setp.lt.u32 %p4, %r33, %r11; setp.lt.u32 %p5, %r34, %r11;\n\
             shl.b32 %rt0, %r4, 1; add.u32 %r35, %r15, %r26; add.u32 %r35, %r35, %rt0;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             mov.u32 %r_c, 0;\n\
             mov.u32 %r_st, 0;\n\
         L_HCU15_C:\n\
             // Prefetch stream c+1 W_up into stage st^1\n\
             add.u32 %rt0, %r_c, 1;\n\
             setp.lt.u32 %p6, %rt0, 4;\n\
             @!%p6 bra L_HCU15_COMP;\n\
             add.u64 %rd_gw,  %rd_gw,  %rd_wc_str;\n\
             add.u64 %rd_gws, %rd_gws, %rd_wsc_str;\n\
             xor.b32 %rt1, %r_st, 1;\n\
             shl.b32 %rt2, %rt1, 13; add.u32 %rt2, %rt2, %r_sw_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_w; add.u64 %rdt1, %rdt0, %rdt1;\n\
             cp.async.cg.shared.global [%rdt1 +    0], [%rd_gw +  0], 16, %r_szw;\n\
             cp.async.cg.shared.global [%rdt1 + 4096], [%rd_gw + 64], 16, %r_szw;\n\
             shl.b32 %rt2, %rt1, 10; add.u32 %rt2, %rt2, %r_ss_off; cvt.u64.u32 %rdt1, %rt2;\n\
             mov.u64 %rdt0, s_ws; add.u64 %rdt1, %rdt0, %rdt1;\n\
             @%p_sc cp.async.ca.shared.global [%rdt1], [%rd_gws], 8, %r_szws;\n\
             cp.async.commit_group;\n\
         L_HCU15_COMP:\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %fg{i}, 0.0;");
    }
    // 4 K=64 substeps across the two K=128 halves (half=0..2, ks2=0..2)
    for half in 0..2usize {
        let x_half = half * 4096;
        let xs_half = half * 512;
        for ks2 in 0..2usize {
            let (ca, cb) = if ks2 == 0 { ("%rc0", "%rc1") } else { ("%rc2", "%rc3") };
            let s_off = xs_half + ks2 * 4;
            let _ = writeln!(
                out,
                "    mov.u64 %rdt0, s_x; add.u32 %rt0, %r28, {ca}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %r28, {cb}; add.u32 %rt0, %rt0, {x_half}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   mov.u64 %rdt3, s_xs; cvt.u64.u32 %rdt4, %r29; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %b0, [%rdt1 +    0]; ld.shared.b32 %b1, [%rdt2 +    0]; ld.shared.b32 %sfb0, [%rdt3 + {s0}];\n\
                 \x20   ld.shared.b32 %b2, [%rdt1 +  512]; ld.shared.b32 %b3, [%rdt2 +  512]; ld.shared.b32 %sfb1, [%rdt3 + {s1}];\n\
                 \x20   ld.shared.b32 %b4, [%rdt1 + 1024]; ld.shared.b32 %b5, [%rdt2 + 1024]; ld.shared.b32 %sfb2, [%rdt3 + {s2}];\n\
                 \x20   ld.shared.b32 %b6, [%rdt1 + 1536]; ld.shared.b32 %b7, [%rdt2 + 1536]; ld.shared.b32 %sfb3, [%rdt3 + {s3}];\n\
                 \x20   shl.b32 %rt1, %r_st, 13; add.u32 %rt1, %rt1, %r31; add.u32 %rt1, %rt1, {x_half};\n\
                 \x20   mov.u64 %rdt0, s_w; add.u32 %rt0, %rt1, {ca}; cvt.u64.u32 %rdt1, %rt0; add.u64 %rdt1, %rdt0, %rdt1;\n\
                 \x20   add.u32 %rt0, %rt1, {cb}; cvt.u64.u32 %rdt2, %rt0; add.u64 %rdt2, %rdt0, %rdt2;\n\
                 \x20   shl.b32 %rt1, %r_st, 10; add.u32 %rt1, %rt1, %r32; mov.u64 %rdt3, s_ws; cvt.u64.u32 %rdt4, %rt1; add.u64 %rdt3, %rdt3, %rdt4;\n\
                 \x20   ld.shared.b32 %a0, [%rdt1 +   0]; ld.shared.b32 %a2, [%rdt2 +   0];\n\
                 \x20   ld.shared.b32 %a1, [%rdt1 + 512]; ld.shared.b32 %a3, [%rdt2 + 512];\n\
                 \x20   ld.shared.b32 %sfa, [%rdt3 + {s_off}];\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg0,  %fg1,  %fg2,  %fg3}},  {{%a0, %a1, %a2, %a3}}, {{%b0, %b1}}, {{%fg0,  %fg1,  %fg2,  %fg3}},  %sfa, {{0, 0}}, %sfb0, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg4,  %fg5,  %fg6,  %fg7}},  {{%a0, %a1, %a2, %a3}}, {{%b2, %b3}}, {{%fg4,  %fg5,  %fg6,  %fg7}},  %sfa, {{0, 0}}, %sfb1, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg8,  %fg9,  %fg10, %fg11}}, {{%a0, %a1, %a2, %a3}}, {{%b4, %b5}}, {{%fg8,  %fg9,  %fg10, %fg11}}, %sfa, {{0, 0}}, %sfb2, {{0, 0}};\n\
                 \x20   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%fg12, %fg13, %fg14, %fg15}}, {{%a0, %a1, %a2, %a3}}, {{%b6, %b7}}, {{%fg12, %fg13, %fg14, %fg15}}, %sfa, {{0, 0}}, %sfb3, {{0, 0}};",
                s0 = s_off, s1 = s_off + 64, s2 = s_off + 128, s3 = s_off + 192
            );
        }
    }
    // Scale, sigmoid, load xn[m_row, c, n_col], fma into %fa0..%fa15 (0-ULP identical to q4_hc_gate_mix_f32!)
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_HCU15_BM{bm}_R1;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c0}, %fg{c0}, %fsc2; mul.f32 %ft, %fg{c0}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 ld.global.nc.f32 %fx, [%rdt0 +  0]; fma.rn.f32 %fa{c0}, %ft, %fx, %fa{c0};\n\
             \x20   mul.rn.f32 %fg{c2}, %fg{c2}, %fsc2; mul.f32 %ft, %fg{c2}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 ld.global.nc.f32 %fx, [%rdt0 + 32]; fma.rn.f32 %fa{c2}, %ft, %fx, %fa{c2};\n\
             L_HCU15_BM{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_HCU15_BM{bm}_DN;\n\
             \x20   shl.b32 %rt1, %rt0, 2; add.u32 %rt1, %rt1, %r_c;\n\
             \x20   mul.wide.u32 %rdt0, %rt1, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd_xn, %rdt0;\n\
             \x20   mul.rn.f32 %fg{c1}, %fg{c1}, %fsc2; mul.f32 %ft, %fg{c1}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p4 ld.global.nc.f32 %fx, [%rdt0 +  0]; fma.rn.f32 %fa{c1}, %ft, %fx, %fa{c1};\n\
             \x20   mul.rn.f32 %fg{c3}, %fg{c3}, %fsc2; mul.f32 %ft, %fg{c3}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.f32 %ft, %ft, 1.0; rcp.approx.f32 %ft, %ft;\n\
             \x20   mov.f32 %fx, 0.0; @%p5 ld.global.nc.f32 %fx, [%rdt0 + 32]; fma.rn.f32 %fa{c3}, %ft, %fx, %fa{c3};\n\
             L_HCU15_BM{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    @!%p6 bra L_HCU15_STORE;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             add.u32 %r_c, %r_c, 1;\n\
             bra L_HCU15_C;\n\
         L_HCU15_STORE:\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        let _ = writeln!(
            out,
            "    add.u32 %rt0, %r35, {m_off};\n\
             \x20   setp.lt.u32 %p7, %rt0, %r10; @!%p7 bra L_HCU15_ST{bm}_R1;\n\
             \x20   mul.rn.f32 %fa{c0}, %fa{c0}, 0.25; mul.rn.f32 %fa{c2}, %fa{c2}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c0};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c2};\n\
             L_HCU15_ST{bm}_R1:\n\
             \x20   add.u32 %rt0, %rt0, 1;\n\
             \x20   setp.lt.u32 %p8, %rt0, %r10; @!%p8 bra L_HCU15_ST{bm}_DN;\n\
             \x20   mul.rn.f32 %fa{c1}, %fa{c1}, 0.25; mul.rn.f32 %fa{c3}, %fa{c3}, 0.25;\n\
             \x20   mul.wide.u32 %rdt0, %rt0, %r11; cvt.u64.u32 %rdt1, %r33; add.u64 %rdt0, %rdt0, %rdt1; shl.b64 %rdt0, %rdt0, 2; add.u64 %rdt0, %rd4, %rdt0;\n\
             \x20   @%p4 st.global.f32 [%rdt0 +  0], %fa{c1};\n\
             \x20   @%p5 st.global.f32 [%rdt0 + 32], %fa{c3};\n\
             L_HCU15_ST{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str("L_HCU15_EXIT:\n    ret;\n}\n");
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

/// Build low-register `BM=8` native FP8 `m16n8k32` K-tree decode PTX (`sm_89+`, PTX 8.4).
/// Uses 8 accumulator registers (`%fa<4>, %fb<4>`) instead of 64 (`%fa<32>, %fb<32>`) in `tp_fast`,
/// hitting full HBM/GDDR7 bandwidth on large-N `lm_head` (`248,320 x 2,048`) while remaining
/// 100% 0-ULP bit-identical to `sm120_fp8_decode_fast_bm64_bn16_ktree_f32` for `M <= 8`.
pub fn build_sm89_fp8_bm8_ptx() -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_89\n\
         .address_size 64\n\n\
         .extern .shared .align 16 .b8 s_buf[];\n\n\
         // ============================================================================\n\
         // sm120_fp8_decode_bm8_bn16_ktree_f32 (M <= 8, 8 acc regs, 0-ULP == bm64)\n\
         // Grid: (ceil(N/16), 1, 1), Block: (n_chunks * 32, 1, 1)\n\
         // Dynamic SMEM: max(n_chunks * 2304, n_chunks > 1 ? n_chunks * 512 : 0)\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_bm8_bn16_ktree_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<14>, %pr0;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<38>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_sred;\n\
             .reg .f32  %fa<4>, %fb<8>, %fx<8>, %fws, %fws_nxt;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_n_chunks];\n\
             ld.param.u32 %r14, [p_kb_per_chunk];\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             shl.b32 %r26, %r4, 1;\n\
             setp.lt.u32 %pr0, %r3, %r10;\n\
             shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             sub.u32 %r20, %r10, 1; min.u32 %r20, %r3, %r20;\n\
             shl.b32 %r21, %r4, 2;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r22, %r5, 7;\n\
             mul.wide.u32 %rd6, %r22, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             mul.lo.u32 %r25, %r1, %r14;\n\
             add.u32 %r27, %r25, %r14;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             setp.ge.u32 %p1, %r25, %r27; @%p1 bra L_F8M8_RED;\n\
             cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             ld.global.nc.f32 %fws, [%rd10];\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0,  0; mov.u32 %rw1,  0; mov.u32 %rw2,  0; mov.u32 %rw3,  0;\n\
             mov.u32 %rw4,  0; mov.u32 %rw5,  0; mov.u32 %rw6,  0; mov.u32 %rw7,  0;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p9 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             bar.warp.sync 0xffffffff;\n\
         L_F8M8_KB:\n\
             add.u32 %r32, %r25, 1;\n\
             setp.lt.u32 %p10, %r32, %r27;\n\
             and.pred %p11, %p10, %p9;\n\
             mov.u32 %rw0,  0; mov.u32 %rw1,  0; mov.u32 %rw2,  0; mov.u32 %rw3,  0;\n\
             mov.u32 %rw4,  0; mov.u32 %rw5,  0; mov.u32 %rw6,  0; mov.u32 %rw7,  0;\n\
             mov.u32 %rw8,  0; mov.u32 %rw9,  0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             cvt.u64.u32 %rd10, %r32; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             @%p10 ld.global.nc.f32 %fws_nxt, [%rd10];\n\
             shl.b32 %r33, %r32, 7; cvt.u64.u32 %rd20, %r33; add.u64 %rd20, %rd5, %rd20;\n\
             @%p11 ld.global.nc.v4.u32 {%rw0,  %rw1,  %rw2,  %rw3},  [%rd20 +  0];\n\
             @%p11 ld.global.nc.v4.u32 {%rw4,  %rw5,  %rw6,  %rw7},  [%rd20 + 16];\n\
             @%p11 ld.global.nc.v4.u32 {%rw8,  %rw9,  %rw10, %rw11}, [%rd20 + 32];\n\
             @%p11 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd20 + 48];\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.u64 %rd21, %rd_swr;\n\
             mov.u64 %rd22, %rd24;\n\
             mov.u32 %r29, 0;\n\
         L_F8M8_SUB:\n\
             ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
             ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];\n\
             mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             @%pr0 ld.global.nc.b32 %mb0, [%rd22 +  0];\n\
             @%pr0 ld.global.nc.b32 %mb1, [%rd22 + 16];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};\n\
             add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
             add.u32 %r29, %r29, 1; setp.lt.u32 %p2, %r29, 4; @%p2 bra L_F8M8_SUB;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0;\n\
             setp.lt.u32 %p3, %r26, %r10;\n\
             mul.wide.u32 %rd25, %r26, %r15; cvt.u64.u32 %rd26, %r25; add.u64 %rd25, %rd25, %rd26;\n\
             shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
             @%p3 ld.global.nc.f32 %fx0, [%rd25];\n\
             add.u32 %r31, %r26, 1; setp.lt.u32 %p4, %r31, %r10;\n\
             cvt.u64.u32 %rd26, %r15; shl.b64 %rd26, %rd26, 2; add.u64 %rd25, %rd25, %rd26;\n\
             @%p4 ld.global.nc.f32 %fx1, [%rd25];\n\
             mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;\n\
             fma.rn.f32 %fa0, %fb0, %fx0, %fa0; fma.rn.f32 %fa1, %fb1, %fx1, %fa1;\n\
             fma.rn.f32 %fa2, %fb2, %fx0, %fa2; fma.rn.f32 %fa3, %fb3, %fx1, %fa3;\n\
             @!%p10 bra L_F8M8_RED;\n\
             bar.warp.sync 0xffffffff;\n\
             st.shared.v4.u32 [%rd_swl +  0], {%rw0,  %rw1,  %rw2,  %rw3};\n\
             st.shared.v4.u32 [%rd_swl + 16], {%rw4,  %rw5,  %rw6,  %rw7};\n\
             st.shared.v4.u32 [%rd_swl + 32], {%rw8,  %rw9,  %rw10, %rw11};\n\
             st.shared.v4.u32 [%rd_swl + 48], {%rw12, %rw13, %rw14, %rw15};\n\
             mov.f32 %fws, %fws_nxt;\n\
             mov.u32 %r25, %r32;\n\
             bar.warp.sync 0xffffffff;\n\
             bra L_F8M8_KB;\n\
         L_F8M8_RED:\n\
             setp.eq.u32 %p1, %r13, 1; @%p1 bra L_F8M8_STORE;\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
             cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;\n\
             st.shared.v4.f32 [%rd_sred], {%fa0, %fa1, %fa2, %fa3};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p1, %r1, 0; @%p1 bra L_F8M8_EXIT;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_sred +  512];\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             setp.eq.u32 %p3, %r13, 2; @%p3 bra L_F8M8_STORE;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_sred + 1024];\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_sred + 1536];\n\
             add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
             setp.eq.u32 %p3, %r13, 4; @%p3 bra L_F8M8_STORE;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_sred + 2048];\n\
             ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_sred + 2560];\n\
             add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd_sred + 3072];\n\
             ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd_sred + 3584];\n\
             add.rn.f32 %fb0, %fb0, %fb4; add.rn.f32 %fb1, %fb1, %fb5;\n\
             add.rn.f32 %fb2, %fb2, %fb6; add.rn.f32 %fb3, %fb3, %fb7;\n\
             add.rn.f32 %fx0, %fx0, %fb0; add.rn.f32 %fx1, %fx1, %fb1;\n\
             add.rn.f32 %fx2, %fx2, %fb2; add.rn.f32 %fx3, %fx3, %fb3;\n\
             add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;\n\
             add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;\n\
         L_F8M8_STORE:\n\
             add.u32 %r7, %r5, %r3; add.u32 %r8, %r7, 8;\n\
             setp.lt.u32 %p2, %r7, %r11; setp.lt.u32 %p3, %r8, %r11;\n\
             setp.lt.u32 %p5, %r26, %r10; @!%p5 bra L_F8M8_R1;\n\
             mul.wide.u32 %rd25, %r26, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             @%p2 st.global.f32 [%rd25 +  0], %fa0;\n\
             @%p3 st.global.f32 [%rd25 + 32], %fa2;\n\
         L_F8M8_R1:\n\
             add.u32 %r30, %r26, 1;\n\
             setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_F8M8_EXIT;\n\
             mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             @%p2 st.global.f32 [%rd25 +  0], %fa1;\n\
             @%p3 st.global.f32 [%rd25 + 32], %fa3;\n\
         L_F8M8_EXIT:\n\
             ret;\n}\n",
    );
    out
}
