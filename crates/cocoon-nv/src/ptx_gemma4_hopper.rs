//! Work Order #3 (`cycle3-r48`) -- Hopper SM90a Fused Gemma-4 Norm/GeGLU & WGMMA Flash Prefill
//! (`ptx_gemma4_hopper.rs`).
//!
//! Brand-new non-frozen PTX module: leaves every frozen PTX module byte-identical.
//! Contains 3 deterministic zero-atomic kernels for `google/gemma-4-31B-it`:
//! 1. `g4_res_norm_next_norm_bf16_f32`: 1-launch vectorized (`v4.f32`) post-RMSNorm + residual add
//!    + layer_scalar + next pre-RMSNorm -> BF16 (replaces 3 separate launches per sub-block).
//! 2. `g4_geglu_to_bf16_f32`: 1-launch fused `gelu_pytorch_tanh(gate) * up` directly to BF16
//!    (eliminates `d_mlp_mid` F32 writeback and separate `f32_to_bf16` conversion).
//! 3. `g4_wgmma_flash_prefill_d256_bf16`: Hopper SM90a WGMMA FlashAttention-3 (`BQ=64` GQA-packed,
//!    `BKV=32`, `d=256`, `scaling=1.0`, causal + sliding window) for Gemma-4's 50 sliding layers.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_gemma4_hopper.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Build Hopper `sm_90a` PTX for Gemma-4 fused norm/GeGLU and WGMMA Flash Prefill (`d=256`).
pub fn build_gemma4_hopper_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_90a\n\
         .address_size 64\n\n",
    );

    // ------------------------------------------------------------------------
    // 1. g4_res_norm_next_norm_bf16_f32 (Grid: (M, 1, 1), Block: (256, 1, 1))
    //    Vectorized v4.f32 (requires H % 4 == 0, e.g. H=5376):
    //      if sk > 1: x_sum[m] = sum_{s=0..sk-1} x[(s*M + m)*H] (fused Split-K reduce!)
    //      res[m] = (res[m] + rmsnorm(x_sum[m], w_post, eps)) * scalar
    //      if w_next != 0:
    //        out_bf16[m] = bf16(rmsnorm(res[m], w_next, eps))
    //        if out_f32 != 0: out_f32[m] = rmsnorm(res[m], w_next, eps)
    //    For H <= 6144 (Gemma-4 H=5376): register-cached 1-pass (zero re-reads of x/res).
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_res_norm_next_norm_bf16_f32(\n\
             .param .u64 p_res,\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_post,\n\
             .param .u64 p_w_next,\n\
             .param .u64 p_out_bf16,\n\
             .param .u64 p_out_f32,\n\
             .param .u32 p_m,\n\
             .param .u32 p_h,\n\
             .param .u32 p_sk,\n\
             .param .f32 p_eps,\n\
             .param .f32 p_scalar\n\
         )\n\
         {\n\
             .shared .align 4 .f32 smem[8];\n\
             .reg .pred %p<5>, %pc<6>;\n\
             .reg .u32  %tx, %bid, %m, %h, %h4, %sk, %s, %i, %lane, %warp, %mask, %w0, %w1, %bf0, %bf1, %bf2, %bf3;\n\
             .reg .b32  %pk0, %pk1;\n\
             .reg .u64  %pres, %px, %pwp, %pwn, %pob, %pof, %roff, %boff, %addr, %sptr, %soff, %sk_stride, %pxs;\n\
             .reg .f32  %eps, %sc, %ss, %ss2, %o, %inv, %hf;\n\
             .reg .f32  %v0, %v1, %v2, %v3, %r0, %r1, %r2, %r3, %wf0, %wf1, %wf2, %wf3;\n\
             .reg .f32  %cx<24>, %cr<24>;\n\
             ld.param.u64 %pres, [p_res];\n\
             ld.param.u64 %px,   [p_x];\n\
             ld.param.u64 %pwp,  [p_w_post];\n\
             ld.param.u64 %pwn,  [p_w_next];\n\
             ld.param.u64 %pob,  [p_out_bf16];\n\
             ld.param.u64 %pof,  [p_out_f32];\n\
             ld.param.u32 %m,    [p_m];\n\
             ld.param.u32 %h,    [p_h];\n\
             ld.param.u32 %sk,   [p_sk];\n\
             ld.param.f32 %eps,  [p_eps];\n\
             ld.param.f32 %sc,   [p_scalar];\n\
             mov.u32 %tx, %tid.x;\n\
             mov.u32 %bid, %ctaid.x;\n\
             shr.u32 %h4, %h, 2;\n\
             mul.wide.u32 %roff, %bid, %h;\n\
             shl.b64 %boff, %roff, 1;\n\
             shl.b64 %roff, %roff, 2;\n\
             mul.wide.u32 %sk_stride, %m, %h; shl.b64 %sk_stride, %sk_stride, 2;\n\
             add.u64 %pres, %pres, %roff;\n\
             add.u64 %px,   %px,   %roff;\n\
             add.u64 %pob,  %pob,  %boff;\n\
             setp.ne.u64 %p2, %pof, 0;\n\
             @%p2 add.u64 %pof, %pof, %roff;\n\
             setp.ne.u64 %p1, %pwn, 0;\n\
             mov.u32 %mask, 0xffffffff;\n\
             and.b32 %lane, %tx, 31;\n\
             shr.b32 %warp, %tx, 5;\n\
             mov.u64 %sptr, smem; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;\n\
             cvt.rn.f32.u32 %hf, %h;\n\
             griddepcontrol.wait;\n\
             setp.le.u32 %p3, %h4, 1536;\n\
             @!%p3 bra L_RN_SLOW;\n\
             // Fast register-cached path (up to 6 x v4.f32 = 6144 floats)\n\
             mov.f32 %ss, 0f00000000;\n",
    );
    for c in 0..6u32 {
        let base = c * 4;
        let off_i = c * 256;
        let _ = writeln!(
            out,
            "             add.u32 %i, %tx, {off_i}; setp.lt.u32 %pc{c}, %i, %h4;\n\
             @!%pc{c} bra L_RNF_C{c}_END;\n\
             mul.wide.u32 %addr, %i, 16; add.u64 %pxs, %px, %addr;\n\
             ld.global.v4.f32 {{%cx{b0}, %cx{b1}, %cx{b2}, %cx{b3}}}, [%pxs];\n\
             mov.u32 %s, 1;\n\
         L_RNF_C{c}_SK:\n\
             setp.ge.u32 %p0, %s, %sk; @%p0 bra L_RNF_C{c}_SQ;\n\
             add.u64 %pxs, %pxs, %sk_stride;\n\
             ld.global.v4.f32 {{%v0, %v1, %v2, %v3}}, [%pxs];\n\
             add.f32 %cx{b0}, %cx{b0}, %v0; add.f32 %cx{b1}, %cx{b1}, %v1;\n\
             add.f32 %cx{b2}, %cx{b2}, %v2; add.f32 %cx{b3}, %cx{b3}, %v3;\n\
             add.u32 %s, %s, 1; bra L_RNF_C{c}_SK;\n\
         L_RNF_C{c}_SQ:\n\
             fma.rn.f32 %ss, %cx{b0}, %cx{b0}, %ss; fma.rn.f32 %ss, %cx{b1}, %cx{b1}, %ss;\n\
             fma.rn.f32 %ss, %cx{b2}, %cx{b2}, %ss; fma.rn.f32 %ss, %cx{b3}, %cx{b3}, %ss;\n\
         L_RNF_C{c}_END:",
            b0 = base,
            b1 = base + 1,
            b2 = base + 2,
            b3 = base + 3
        );
    }
    out.push_str(
        "             shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;\n\
             setp.eq.u32 %p0, %lane, 0; @%p0 st.shared.f32 [%sptr], %ss;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %tx, 0; @!%p0 bra L_RNF1_BC;\n\
             ld.shared.f32 %ss, [smem + 0];\n\
             ld.shared.f32 %o, [smem +  4]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem +  8]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 12]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 16]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 20]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 24]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 28]; add.f32 %ss, %ss, %o;\n\
             div.rn.f32 %ss, %ss, %hf; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n\
             st.shared.f32 [smem + 0], %inv;\n\
         L_RNF1_BC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %inv, [smem + 0];\n\
             mov.f32 %ss2, 0f00000000;\n",
    );
    for c in 0..6u32 {
        let base = c * 4;
        let off_i = c * 256;
        let _ = writeln!(
            out,
            "             @!%pc{c} bra L_RNF2_C{c}_END;\n\
             add.u32 %i, %tx, {off_i};\n\
             mul.wide.u32 %soff, %i, 8; add.u64 %soff, %pwp, %soff;\n\
             ld.global.nc.v2.u32 {{%w0, %w1}}, [%soff];\n\
             and.b32 %bf0, %w0, 0xFFFF; shl.b32 %bf0, %bf0, 16; mov.b32 %wf0, %bf0;\n\
             and.b32 %bf1, %w0, 0xFFFF0000; mov.b32 %wf1, %bf1;\n\
             and.b32 %bf2, %w1, 0xFFFF; shl.b32 %bf2, %bf2, 16; mov.b32 %wf2, %bf2;\n\
             and.b32 %bf3, %w1, 0xFFFF0000; mov.b32 %wf3, %bf3;\n\
             mul.wide.u32 %addr, %i, 16; add.u64 %soff, %pres, %addr;\n\
             ld.global.v4.f32 {{%cr{b0}, %cr{b1}, %cr{b2}, %cr{b3}}}, [%soff];\n\
             mul.f32 %v0, %cx{b0}, %inv; mul.f32 %v0, %v0, %wf0; add.f32 %cr{b0}, %cr{b0}, %v0; mul.f32 %cr{b0}, %cr{b0}, %sc;\n\
             mul.f32 %v1, %cx{b1}, %inv; mul.f32 %v1, %v1, %wf1; add.f32 %cr{b1}, %cr{b1}, %v1; mul.f32 %cr{b1}, %cr{b1}, %sc;\n\
             mul.f32 %v2, %cx{b2}, %inv; mul.f32 %v2, %v2, %wf2; add.f32 %cr{b2}, %cr{b2}, %v2; mul.f32 %cr{b2}, %cr{b2}, %sc;\n\
             mul.f32 %v3, %cx{b3}, %inv; mul.f32 %v3, %v3, %wf3; add.f32 %cr{b3}, %cr{b3}, %v3; mul.f32 %cr{b3}, %cr{b3}, %sc;\n\
             st.global.v4.f32 [%soff], {{%cr{b0}, %cr{b1}, %cr{b2}, %cr{b3}}};\n\
             fma.rn.f32 %ss2, %cr{b0}, %cr{b0}, %ss2; fma.rn.f32 %ss2, %cr{b1}, %cr{b1}, %ss2;\n\
             fma.rn.f32 %ss2, %cr{b2}, %cr{b2}, %ss2; fma.rn.f32 %ss2, %cr{b3}, %cr{b3}, %ss2;\n\
         L_RNF2_C{c}_END:",
            b0 = base,
            b1 = base + 1,
            b2 = base + 2,
            b3 = base + 3
        );
    }
    out.push_str(
        "             @!%p1 bra L_RN_EXIT;\n\
             shfl.sync.bfly.b32 %o, %ss2, 16, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  8, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  4, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  2, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  1, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %lane, 0; @%p0 st.shared.f32 [%sptr], %ss2;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %tx, 0; @!%p0 bra L_RNF3_BC;\n\
             ld.shared.f32 %ss2, [smem + 0];\n\
             ld.shared.f32 %o, [smem +  4]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem +  8]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 12]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 16]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 20]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 24]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 28]; add.f32 %ss2, %ss2, %o;\n\
             div.rn.f32 %ss2, %ss2, %hf; add.f32 %ss2, %ss2, %eps; rsqrt.approx.f32 %inv, %ss2;\n\
             st.shared.f32 [smem + 0], %inv;\n\
         L_RNF3_BC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %inv, [smem + 0];\n",
    );
    for c in 0..6u32 {
        let base = c * 4;
        let off_i = c * 256;
        let _ = writeln!(
            out,
            "             @!%pc{c} bra L_RNF3_C{c}_END;\n\
             add.u32 %i, %tx, {off_i};\n\
             mul.wide.u32 %soff, %i, 8; add.u64 %addr, %pwn, %soff;\n\
             ld.global.nc.v2.u32 {{%w0, %w1}}, [%addr];\n\
             and.b32 %bf0, %w0, 0xFFFF; shl.b32 %bf0, %bf0, 16; mov.b32 %wf0, %bf0;\n\
             and.b32 %bf1, %w0, 0xFFFF0000; mov.b32 %wf1, %bf1;\n\
             and.b32 %bf2, %w1, 0xFFFF; shl.b32 %bf2, %bf2, 16; mov.b32 %wf2, %bf2;\n\
             and.b32 %bf3, %w1, 0xFFFF0000; mov.b32 %wf3, %bf3;\n\
             mul.f32 %r0, %cr{b0}, %inv; mul.f32 %r0, %r0, %wf0;\n\
             mul.f32 %r1, %cr{b1}, %inv; mul.f32 %r1, %r1, %wf1;\n\
             mul.f32 %r2, %cr{b2}, %inv; mul.f32 %r2, %r2, %wf2;\n\
             mul.f32 %r3, %cr{b3}, %inv; mul.f32 %r3, %r3, %wf3;\n\
             @%p2 mul.wide.u32 %addr, %i, 16; @%p2 add.u64 %addr, %pof, %addr;\n\
             @%p2 st.global.v4.f32 [%addr], {{%r0, %r1, %r2, %r3}};\n\
             cvt.rn.bf16x2.f32 %pk0, %r1, %r0;\n\
             cvt.rn.bf16x2.f32 %pk1, %r3, %r2;\n\
             add.u64 %soff, %pob, %soff;\n\
             st.global.v2.b32 [%soff], {{%pk0, %pk1}};\n\
         L_RNF3_C{c}_END:",
            b0 = base,
            b1 = base + 1,
            b2 = base + 2,
            b3 = base + 3
        );
    }
    out.push_str(
        "             bra L_RN_EXIT;\n\
         L_RN_SLOW:\n\
             // Streaming fallback for H > 6144\n\
             mov.f32 %ss, 0f00000000;\n\
             mov.u32 %i, %tx;\n\
         L_RN1:\n\
             setp.ge.u32 %p0, %i, %h4; @%p0 bra L_RN1_DONE;\n\
             mul.wide.u32 %addr, %i, 16; add.u64 %pxs, %px, %addr;\n\
             ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%pxs];\n\
             mov.u32 %s, 1;\n\
         L_RN1_SK:\n\
             setp.ge.u32 %p0, %s, %sk; @%p0 bra L_RN1_SQ;\n\
             add.u64 %pxs, %pxs, %sk_stride;\n\
             ld.global.v4.f32 {%r0, %r1, %r2, %r3}, [%pxs];\n\
             add.f32 %v0, %v0, %r0; add.f32 %v1, %v1, %r1; add.f32 %v2, %v2, %r2; add.f32 %v3, %v3, %r3;\n\
             add.u32 %s, %s, 1; bra L_RN1_SK;\n\
         L_RN1_SQ:\n\
             fma.rn.f32 %ss, %v0, %v0, %ss;\n\
             fma.rn.f32 %ss, %v1, %v1, %ss;\n\
             fma.rn.f32 %ss, %v2, %v2, %ss;\n\
             fma.rn.f32 %ss, %v3, %v3, %ss;\n\
             add.u32 %i, %i, 256; bra L_RN1;\n\
         L_RN1_DONE:\n\
             shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;\n\
             shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;\n\
             setp.eq.u32 %p0, %lane, 0; @%p0 st.shared.f32 [%sptr], %ss;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %tx, 0; @!%p0 bra L_RN1_BC;\n\
             ld.shared.f32 %ss, [smem + 0];\n\
             ld.shared.f32 %o, [smem +  4]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem +  8]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 12]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 16]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 20]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 24]; add.f32 %ss, %ss, %o;\n\
             ld.shared.f32 %o, [smem + 28]; add.f32 %ss, %ss, %o;\n\
             div.rn.f32 %ss, %ss, %hf; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;\n\
             st.shared.f32 [smem + 0], %inv;\n\
         L_RN1_BC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %inv, [smem + 0];\n\
             mov.f32 %ss2, 0f00000000;\n\
             mov.u32 %i, %tx;\n\
         L_RN2:\n\
             setp.ge.u32 %p0, %i, %h4; @%p0 bra L_RN2_DONE;\n\
             mul.wide.u32 %addr, %i, 16;\n\
             add.u64 %pxs, %px, %addr;\n\
             ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%pxs];\n\
             mov.u32 %s, 1;\n\
         L_RN2_SK:\n\
             setp.ge.u32 %p0, %s, %sk; @%p0 bra L_RN2_UP;\n\
             add.u64 %pxs, %pxs, %sk_stride;\n\
             ld.global.v4.f32 {%r0, %r1, %r2, %r3}, [%pxs];\n\
             add.f32 %v0, %v0, %r0; add.f32 %v1, %v1, %r1; add.f32 %v2, %v2, %r2; add.f32 %v3, %v3, %r3;\n\
             add.u32 %s, %s, 1; bra L_RN2_SK;\n\
         L_RN2_UP:\n\
             mul.wide.u32 %soff, %i, 8; add.u64 %soff, %pwp, %soff;\n\
             ld.global.nc.v2.u32 {%w0, %w1}, [%soff];\n\
             and.b32 %bf0, %w0, 0xFFFF; shl.b32 %bf0, %bf0, 16; mov.b32 %wf0, %bf0;\n\
             and.b32 %bf1, %w0, 0xFFFF0000; mov.b32 %wf1, %bf1;\n\
             and.b32 %bf2, %w1, 0xFFFF; shl.b32 %bf2, %bf2, 16; mov.b32 %wf2, %bf2;\n\
             and.b32 %bf3, %w1, 0xFFFF0000; mov.b32 %wf3, %bf3;\n\
             add.u64 %soff, %pres, %addr;\n\
             ld.global.v4.f32 {%r0, %r1, %r2, %r3}, [%soff];\n\
             mul.f32 %v0, %v0, %inv; mul.f32 %v0, %v0, %wf0; add.f32 %r0, %r0, %v0; mul.f32 %r0, %r0, %sc;\n\
             mul.f32 %v1, %v1, %inv; mul.f32 %v1, %v1, %wf1; add.f32 %r1, %r1, %v1; mul.f32 %r1, %r1, %sc;\n\
             mul.f32 %v2, %v2, %inv; mul.f32 %v2, %v2, %wf2; add.f32 %r2, %r2, %v2; mul.f32 %r2, %r2, %sc;\n\
             mul.f32 %v3, %v3, %inv; mul.f32 %v3, %v3, %wf3; add.f32 %r3, %r3, %v3; mul.f32 %r3, %r3, %sc;\n\
             st.global.v4.f32 [%soff], {%r0, %r1, %r2, %r3};\n\
             fma.rn.f32 %ss2, %r0, %r0, %ss2;\n\
             fma.rn.f32 %ss2, %r1, %r1, %ss2;\n\
             fma.rn.f32 %ss2, %r2, %r2, %ss2;\n\
             fma.rn.f32 %ss2, %r3, %r3, %ss2;\n\
             add.u32 %i, %i, 256; bra L_RN2;\n\
         L_RN2_DONE:\n\
             @!%p1 bra L_RN_EXIT;\n\
             shfl.sync.bfly.b32 %o, %ss2, 16, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  8, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  4, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  2, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             shfl.sync.bfly.b32 %o, %ss2,  1, 31, %mask; add.f32 %ss2, %ss2, %o;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %lane, 0; @%p0 st.shared.f32 [%sptr], %ss2;\n\
             bar.sync 0;\n\
             setp.eq.u32 %p0, %tx, 0; @!%p0 bra L_RN3_BC;\n\
             ld.shared.f32 %ss2, [smem + 0];\n\
             ld.shared.f32 %o, [smem +  4]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem +  8]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 12]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 16]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 20]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 24]; add.f32 %ss2, %ss2, %o;\n\
             ld.shared.f32 %o, [smem + 28]; add.f32 %ss2, %ss2, %o;\n\
             div.rn.f32 %ss2, %ss2, %hf; add.f32 %ss2, %ss2, %eps; rsqrt.approx.f32 %inv, %ss2;\n\
             st.shared.f32 [smem + 0], %inv;\n\
         L_RN3_BC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %inv, [smem + 0];\n\
             mov.u32 %i, %tx;\n\
         L_RN3:\n\
             setp.ge.u32 %p0, %i, %h4; @%p0 bra L_RN_EXIT;\n\
             mul.wide.u32 %addr, %i, 16; add.u64 %soff, %pres, %addr;\n\
             ld.global.v4.f32 {%r0, %r1, %r2, %r3}, [%soff];\n\
             mul.wide.u32 %soff, %i, 8; add.u64 %soff, %pwn, %soff;\n\
             ld.global.nc.v2.u32 {%w0, %w1}, [%soff];\n\
             and.b32 %bf0, %w0, 0xFFFF; shl.b32 %bf0, %bf0, 16; mov.b32 %wf0, %bf0;\n\
             and.b32 %bf1, %w0, 0xFFFF0000; mov.b32 %wf1, %bf1;\n\
             and.b32 %bf2, %w1, 0xFFFF; shl.b32 %bf2, %bf2, 16; mov.b32 %wf2, %bf2;\n\
             and.b32 %bf3, %w1, 0xFFFF0000; mov.b32 %wf3, %bf3;\n\
             mul.f32 %r0, %r0, %inv; mul.f32 %r0, %r0, %wf0;\n\
             mul.f32 %r1, %r1, %inv; mul.f32 %r1, %r1, %wf1;\n\
             mul.f32 %r2, %r2, %inv; mul.f32 %r2, %r2, %wf2;\n\
             mul.f32 %r3, %r3, %inv; mul.f32 %r3, %r3, %wf3;\n\
             @%p2 add.u64 %soff, %pof, %addr;\n\
             @%p2 st.global.v4.f32 [%soff], {%r0, %r1, %r2, %r3};\n\
             cvt.rn.bf16x2.f32 %pk0, %r1, %r0;\n\
             cvt.rn.bf16x2.f32 %pk1, %r3, %r2;\n\
             mul.wide.u32 %soff, %i, 8; add.u64 %soff, %pob, %soff;\n\
             st.global.v2.b32 [%soff], {%pk0, %pk1};\n\
             add.u32 %i, %i, 256; bra L_RN3;\n\
         L_RN_EXIT:\n\
             griddepcontrol.launch_dependents;\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 2. g4_geglu_to_bf16_f32 (Grid: (ceil(N/512), 1, 1), Block: (256, 1, 1))
    //    Processes 2 contiguous elements per thread -> cvt.rn.bf16x2.f32 -> u32 store.
    //    Supports fused Split-K reduction when p_sk > 1 (zero extra launch for Gate+Up).
    //    Requires N % 2 == 0 (inter = 21504).
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_geglu_to_bf16_f32(\n\
             .param .u64 p_gate,\n\
             .param .u64 p_up,\n\
             .param .u64 p_out_bf16,\n\
             .param .u32 p_n2,\n\
             .param .u32 p_sk\n\
         )\n\
         {\n\
             .reg .pred %p0, %pneg;\n\
             .reg .u32  %idx, %n2, %bid, %tx, %sk, %s;\n\
             .reg .b32  %pk;\n\
             .reg .u64  %pg, %pu, %po, %off, %boff, %sk_stride;\n\
             .reg .f32  %g0, %g1, %u0, %u1, %tg0, %tg1, %tu0, %tu1, %g3, %z, %az, %e, %num, %den, %t, %nt, %y0, %y1;\n\
             ld.param.u64 %pg, [p_gate];\n\
             ld.param.u64 %pu, [p_up];\n\
             ld.param.u64 %po, [p_out_bf16];\n\
             ld.param.u32 %n2, [p_n2];\n\
             ld.param.u32 %sk, [p_sk];\n\
             mov.u32 %bid, %ctaid.x; mov.u32 %tx, %tid.x;\n\
             mad.lo.u32 %idx, %bid, 256, %tx;\n\
             setp.ge.u32 %p0, %idx, %n2; @%p0 bra L_GB_EXIT;\n\
             mul.wide.u32 %off, %idx, 8;\n\
             add.u64 %pg, %pg, %off; add.u64 %pu, %pu, %off;\n\
             mul.wide.u32 %sk_stride, %n2, 8;\n\
             griddepcontrol.wait;\n\
             ld.global.v2.f32 {%g0, %g1}, [%pg];\n\
             ld.global.v2.f32 {%u0, %u1}, [%pu];\n\
             mov.u32 %s, 1;\n\
         L_GB_SK:\n\
             setp.ge.u32 %p0, %s, %sk; @%p0 bra L_GB_ACT;\n\
             add.u64 %pg, %pg, %sk_stride; add.u64 %pu, %pu, %sk_stride;\n\
             ld.global.v2.f32 {%tg0, %tg1}, [%pg];\n\
             ld.global.v2.f32 {%tu0, %tu1}, [%pu];\n\
             add.f32 %g0, %g0, %tg0; add.f32 %g1, %g1, %tg1;\n\
             add.f32 %u0, %u0, %tu0; add.f32 %u1, %u1, %tu1;\n\
             add.u32 %s, %s, 1; bra L_GB_SK;\n\
         L_GB_ACT:\n\
             // elem 0\n\
             mul.f32 %g3, %g0, %g0; mul.f32 %g3, %g3, %g0;\n\
             fma.rn.f32 %z, 0f3d372713, %g3, %g0; mul.f32 %z, %z, 0f3f4c422a;\n\
             abs.f32 %az, %z; mul.f32 %e, %az, 0fc038aa3b; ex2.approx.f32 %e, %e;\n\
             sub.f32 %num, 0f3f800000, %e; add.f32 %den, 0f3f800000, %e; div.rn.f32 %t, %num, %den;\n\
             setp.lt.f32 %pneg, %z, 0f00000000; neg.f32 %nt, %t; selp.f32 %t, %nt, %t, %pneg;\n\
             add.f32 %t, %t, 0f3f800000; mul.f32 %t, %t, 0f3f000000; mul.f32 %y0, %g0, %t; mul.f32 %y0, %y0, %u0;\n\
             // elem 1\n\
             mul.f32 %g3, %g1, %g1; mul.f32 %g3, %g3, %g1;\n\
             fma.rn.f32 %z, 0f3d372713, %g3, %g1; mul.f32 %z, %z, 0f3f4c422a;\n\
             abs.f32 %az, %z; mul.f32 %e, %az, 0fc038aa3b; ex2.approx.f32 %e, %e;\n\
             sub.f32 %num, 0f3f800000, %e; add.f32 %den, 0f3f800000, %e; div.rn.f32 %t, %num, %den;\n\
             setp.lt.f32 %pneg, %z, 0f00000000; neg.f32 %nt, %t; selp.f32 %t, %nt, %t, %pneg;\n\
             add.f32 %t, %t, 0f3f800000; mul.f32 %t, %t, 0f3f000000; mul.f32 %y1, %g1, %t; mul.f32 %y1, %y1, %u1;\n\
             cvt.rn.bf16x2.f32 %pk, %y1, %y0;\n\
             mul.wide.u32 %boff, %idx, 4; add.u64 %po, %po, %boff;\n\
             st.global.b32 [%po], %pk;\n\
         L_GB_EXIT:\n\
             griddepcontrol.launch_dependents;\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 3. g4_wgmma_flash_prefill_d256_bf16
    //    Hopper SM90a WGMMA FlashAttention-3 for Gemma-4 sliding/causal layers:
    //    BQ=64 GQA-packed, BKV=32, d=256, scaling=1.0, contiguous BF16 KV cache.
    //    Grid: (nkv, ceil(M / (64 / gqa_ratio)), 1), Block: (128, 1, 1), SMEM: 48 KiB.
    //    Writes F32 output to p_out AND optionally BF16 output to p_out_bf16 (if != 0).
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_wgmma_flash_prefill_d256_bf16(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k_cache_bf16,\n\
             .param .u64 p_v_cache_bf16,\n\
             .param .u64 p_out,\n\
             .param .u64 p_out_bf16,\n\
             .param .u64 p_pos_ptr,\n\
             .param .u32 p_M,\n\
             .param .u32 p_nq,\n\
             .param .u32 p_nkv,\n\
             .param .u32 p_window\n\
         )\n\
         {\n\
             .shared .align 1024 .b8 s_q[32768];\n\
             .shared .align 1024 .b8 s_kv[16384];\n\
             .reg .pred %p<12>;\n\
             .reg .u32  %r<48>;\n\
             .reg .u64  %rd<28>, %rd_qa0, %rd_kv0, %rd_ta, %rd_tb, %rd_ta2, %rd_tb2, %rd_skv, %rd_o0, %rd_o1, %rd_ob0, %rd_ob1;\n\
             .reg .f32  %fo<128>, %fs<16>, %fx<16>, %fm0, %fm1, %fl0, %fl1;\n\
             .reg .b32  %pa<8>, %hb<4>;\n\
             ld.param.u64 %rd0, [p_q];\n\
             ld.param.u64 %rd2, [p_k_cache_bf16];\n\
             ld.param.u64 %rd3, [p_v_cache_bf16];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd1, [p_out_bf16];\n\
             ld.param.u64 %rd5, [p_pos_ptr];\n\
             ld.global.u32 %r10, [%rd5];\n\
             ld.param.u32 %r11, [p_M];\n\
             ld.param.u32 %r12, [p_nq];\n\
             ld.param.u32 %r13, [p_nkv];\n\
             ld.param.u32 %r45, [p_window];\n\
             setp.ne.u64 %p11, %rd1, 0;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             mov.u32 %r6, %ctaid.x;\n\
             div.u32 %r15, %r12, %r13;\n\
             mov.u32 %r30, 64;\n\
             div.u32 %r31, %r30, %r15;\n\
             mul.lo.u32 %r32, %r31, %r15;\n\
             mov.u32 %r7, %ctaid.y; mul.lo.u32 %r7, %r7, %r31;\n\
             add.u32 %r16, %r7, %r31; min.u32 %r16, %r16, %r11; add.u32 %r16, %r10, %r16;\n\
             sub.u32 %r33, %r16, 1;\n\
             shl.b32 %r17, %r12, 8;\n\
             shl.b32 %r18, %r13, 9;\n\
             cvt.u64.u32 %rd6, %r18;\n\
             and.b32 %r19, %r0, 7;\n\
             shr.u32 %r20, %r0, 3;\n\
             and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;\n\
             shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;\n\
             shl.b32 %r23, %r19, 3;\n\
             shl.b32 %r24, %r19, 4;\n\
             // 1. Load Q[64, 256] (scaling = 1.0) -> s_q[4 chunks x 64 x 64 BF16]\n\
             mov.u64 %rd7, s_q; cvt.u64.u32 %rd8, %r22; add.u64 %rd8, %rd7, %rd8;\n\
             mul.lo.u32 %r29, %r6, %r15;\n\
             mov.u32 %r26, 0;\n\
         L_G4FA_LDQ:\n\
             shl.b32 %r27, %r26, 4; add.u32 %r27, %r27, %r20;\n\
             div.u32 %r28, %r27, %r15;\n\
             rem.u32 %r36, %r27, %r15;\n\
             add.u32 %r28, %r7, %r28;\n\
             add.u32 %r36, %r29, %r36;\n\
             setp.lt.u32 %p2, %r27, %r32;\n\
             setp.lt.u32 %p3, %r28, %r11;\n\
             and.pred %p2, %p2, %p3;\n\
             mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r23;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             mov.u32 %r39, 0;\n\
         L_G4FA_LDQ_CH:\n\
             mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;\n\
             @!%p2 bra L_G4FA_LDQ_ST;\n\
             ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n\
             cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0;\n\
             cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;\n\
             cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4;\n\
             cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;\n\
         L_G4FA_LDQ_ST:\n\
             shl.b32 %r42, %r39, 13; cvt.u64.u32 %rd10, %r42; add.u64 %rd10, %rd8, %rd10;\n\
             st.shared.v4.b32 [%rd10], {%hb0, %hb1, %hb2, %hb3};\n\
             add.u64 %rd9, %rd9, 256; add.u32 %r39, %r39, 1;\n\
             setp.lt.u32 %p3, %r39, 4; @%p3 bra L_G4FA_LDQ_CH;\n\
             add.u64 %rd8, %rd8, 2048; add.u32 %r26, %r26, 1;\n\
             setp.lt.u32 %p3, %r26, 4; @%p3 bra L_G4FA_LDQ;\n\
             and.b64 %rd_qa0, %rd7, 0x3FFFF; shr.b64 %rd_qa0, %rd_qa0, 4; or.b64 %rd_qa0, %rd_qa0, 0x4000004000010000;\n\
             mov.u64 %rd11, s_kv; cvt.u64.u32 %rd12, %r22; add.u64 %rd_skv, %rd11, %rd12;\n\
             and.b64 %rd_kv0, %rd11, 0x3FFFF; shr.b64 %rd_kv0, %rd_kv0, 4; or.b64 %rd_kv0, %rd_kv0, 0x4000004000010000;\n\
             shl.b32 %r26, %r6, 9; add.u32 %r26, %r26, %r24; cvt.u64.u32 %rd13, %r26;\n\
             add.u64 %rd14, %rd2, %rd13;\n\
             add.u64 %rd15, %rd3, %rd13;\n\
             // Row0/Row1 metadata and sliding-window lower bounds q_lo0 (%r46), q_lo1 (%r47)\n\
             shl.b32 %r26, %r1, 4; add.u32 %r26, %r26, %r3;\n\
             add.u32 %r27, %r26, 8;\n\
             div.u32 %r28, %r26, %r15; rem.u32 %r36, %r26, %r15; add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;\n\
             setp.lt.u32 %p0, %r26, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p0, %p0, %p2;\n\
             add.u32 %r34, %r10, %r28;\n\
             mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd_o0, %rd4, %rd9; add.u64 %rd_ob0, %rd1, %rd10;\n\
             mov.u32 %r46, 0;\n\
             setp.gt.u32 %p2, %r45, 0;\n\
             add.u32 %r38, %r34, 1; setp.gt.u32 %p3, %r38, %r45; and.pred %p2, %p2, %p3;\n\
             @%p2 sub.u32 %r46, %r38, %r45;\n\
             div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15; add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;\n\
             setp.lt.u32 %p1, %r27, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p1, %p1, %p2;\n\
             add.u32 %r35, %r10, %r28;\n\
             mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
             cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
             add.u64 %rd_o1, %rd4, %rd9; add.u64 %rd_ob1, %rd1, %rd10;\n\
             mov.u32 %r47, 0;\n\
             setp.gt.u32 %p2, %r45, 0;\n\
             add.u32 %r38, %r35, 1; setp.gt.u32 %p3, %r38, %r45; and.pred %p2, %p2, %p3;\n\
             @%p2 sub.u32 %r47, %r38, %r45;\n\
             mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA;\n\
             mov.f32 %fl0, 0.0;        mov.f32 %fl1, 0.0;\n",
    );
    for i in 0..128 {
        let _ = writeln!(out, "             mov.f32 %fo{i}, 0.0;");
    }
    out.push_str(
        "             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             // Loop start aligned to 32 for sliding window: kv_start = max(0, pos + m_base + 1 - window) & ~31\n\
             mov.u32 %r25, 0;\n\
             setp.gt.u32 %p2, %r45, 0;\n\
             add.u32 %r38, %r10, %r7; add.u32 %r38, %r38, 1;\n\
             setp.gt.u32 %p3, %r38, %r45; and.pred %p2, %p2, %p3;\n\
             @%p2 sub.u32 %r25, %r38, %r45;\n\
             and.b32 %r25, %r25, 0xFFFFFFE0;\n\
         L_G4FA_KV:\n\
             setp.ge.u32 %p2, %r25, %r16; @%p2 bra L_G4FA_EPI;\n\
             sub.u32 %r42, %r33, %r25;\n\
             min.u32 %r43, %r20, %r42;\n\
             add.u32 %r44, %r20, 16; min.u32 %r44, %r44, %r42;\n\
             cvt.u64.u32 %rd9, %r25; mul.lo.u64 %rd9, %rd9, %rd6;\n\
             add.u64 %rd24, %rd14, %rd9;\n\
             add.u64 %rd25, %rd15, %rd9;\n\
             cvt.u64.u32 %rd16, %r43; mul.lo.u64 %rd16, %rd16, %rd6;\n\
             cvt.u64.u32 %rd17, %r44; mul.lo.u64 %rd17, %rd17, %rd6;\n\
             add.u64 %rd18, %rd24, %rd16; add.u64 %rd19, %rd24, %rd17;\n\
             cp.async.cg.shared.global [%rd_skv +     0], [%rd18 +   0], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  4096], [%rd18 + 128], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  8192], [%rd18 + 256], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 12288], [%rd18 + 384], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  2048], [%rd19 +   0], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  6144], [%rd19 + 128], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 10240], [%rd19 + 256], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 14336], [%rd19 + 384], 16;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             wgmma.fence.sync.aligned;\n",
    );
    let fs_list = "{%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}";
    for ch in 0..4u32 {
        let a_off = ch * 512;
        let b_off = ch * 256;
        if ch == 0 {
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {fs_list}, %rd_qa0, %rd_kv0, 0, 1, 1, 0, 0;");
            for step in [2u32, 4, 6] {
                let _ = writeln!(out, "             add.u64 %rd_ta2, %rd_qa0, {step}; add.u64 %rd_tb2, %rd_kv0, {step};");
                let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {fs_list}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;");
            }
        } else {
            let _ = writeln!(out, "             add.u64 %rd_ta, %rd_qa0, {a_off}; add.u64 %rd_tb, %rd_kv0, {b_off};");
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {fs_list}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;");
            for step in [2u32, 4, 6] {
                let _ = writeln!(out, "             add.u64 %rd_ta2, %rd_ta, {step}; add.u64 %rd_tb2, %rd_tb, {step};");
                let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {fs_list}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;");
            }
        }
    }
    out.push_str(
        "             wgmma.commit_group.sync.aligned;\n\
             wgmma.wait_group.sync.aligned 0;\n\
             bar.sync 0;\n\
             add.u64 %rd18, %rd25, %rd16; add.u64 %rd19, %rd25, %rd17;\n\
             cp.async.cg.shared.global [%rd_skv +     0], [%rd18 +   0], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  4096], [%rd18 + 128], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  8192], [%rd18 + 256], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 12288], [%rd18 + 384], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  2048], [%rd19 +   0], 16;\n\
             cp.async.cg.shared.global [%rd_skv +  6144], [%rd19 + 128], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 10240], [%rd19 + 256], 16;\n\
             cp.async.cg.shared.global [%rd_skv + 14336], [%rd19 + 384], 16;\n\
             cp.async.commit_group;\n\
             // Causal + sliding-window mask\n\
             add.u32 %r40, %r25, %r14;\n\
             mov.f32 %fx15, 0fF149F2CA;\n",
    );
    let mask_pairs = [
        (0u32, 0u32, 2u32),
        (1, 1, 3),
        (8, 4, 6),
        (9, 5, 7),
        (16, 8, 10),
        (17, 9, 11),
        (24, 12, 14),
        (25, 13, 15),
    ];
    for &(off, f0, f1) in &mask_pairs {
        if off == 0 {
            let _ = writeln!(out, "             mov.u32 %r41, %r40;");
        } else {
            let _ = writeln!(out, "             add.u32 %r41, %r40, {off};");
        }
        let _ = writeln!(
            out,
            "             setp.gt.u32 %p4, %r41, %r34; setp.lt.u32 %p6, %r41, %r46; or.pred %p4, %p4, %p6; selp.f32 %fs{f0}, %fx15, %fs{f0}, %p4;\n\
             setp.gt.u32 %p5, %r41, %r35; setp.lt.u32 %p7, %r41, %r47; or.pred %p5, %p5, %p7; selp.f32 %fs{f1}, %fx15, %fs{f1}, %p5;"
        );
    }
    out.push_str(
        "             max.f32 %fx0, %fs0, %fs1; max.f32 %fx1, %fs4, %fs5; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx1, %fs8, %fs9; max.f32 %fx2, %fs12, %fs13; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx2, %fm0, %fx0;\n\
             setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
             sub.f32 %fx4, %fm0, %fx2; mul.f32 %fx4, %fx4, 0f3FB8AA3B; ex2.approx.f32 %fx4, %fx4;\n\
             selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
             max.f32 %fx0, %fs2, %fs3; max.f32 %fx1, %fs6, %fs7; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx1, %fs10, %fs11; max.f32 %fx2, %fs14, %fs15; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx3, %fm1, %fx0;\n\
             setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
             sub.f32 %fx5, %fm1, %fx3; mul.f32 %fx5, %fx5, 0f3FB8AA3B; ex2.approx.f32 %fx5, %fx5;\n\
             selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n",
    );
    for &i in &[0u32, 1, 4, 5, 8, 9, 12, 13] {
        let _ = writeln!(out, "             setp.le.f32 %p6, %fs{i}, 0fEF9A209B; sub.f32 %fs{i}, %fs{i}, %fm0; mul.f32 %fs{i}, %fs{i}, 0f3FB8AA3B; ex2.approx.f32 %fs{i}, %fs{i}; selp.f32 %fs{i}, 0.0, %fs{i}, %p6; selp.f32 %fs{i}, 0.0, %fs{i}, %p4;");
    }
    for &i in &[2u32, 3, 6, 7, 10, 11, 14, 15] {
        let _ = writeln!(out, "             setp.le.f32 %p6, %fs{i}, 0fEF9A209B; sub.f32 %fs{i}, %fs{i}, %fm1; mul.f32 %fs{i}, %fs{i}, 0f3FB8AA3B; ex2.approx.f32 %fs{i}, %fs{i}; selp.f32 %fs{i}, 0.0, %fs{i}, %p6; selp.f32 %fs{i}, 0.0, %fs{i}, %p5;");
    }
    out.push_str(
        "             add.f32 %fx0, %fs0, %fs1; add.f32 %fx1, %fs4, %fs5; add.f32 %fx0, %fx0, %fx1;\n\
             add.f32 %fx1, %fs8, %fs9; add.f32 %fx2, %fs12, %fs13; add.f32 %fx1, %fx1, %fx2; add.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
             fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
             add.f32 %fx0, %fs2, %fs3; add.f32 %fx1, %fs6, %fs7; add.f32 %fx0, %fx0, %fx1;\n\
             add.f32 %fx1, %fs10, %fs11; add.f32 %fx2, %fs14, %fs15; add.f32 %fx1, %fx1, %fx2; add.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.f32 %fx0, %fx0, %fx1;\n\
             fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n\
             cvt.rn.bf16x2.f32 %pa0, %fs1,  %fs0;  cvt.rn.bf16x2.f32 %pa1, %fs3,  %fs2;\n\
             cvt.rn.bf16x2.f32 %pa2, %fs5,  %fs4;  cvt.rn.bf16x2.f32 %pa3, %fs7,  %fs6;\n\
             cvt.rn.bf16x2.f32 %pa4, %fs9,  %fs8;  cvt.rn.bf16x2.f32 %pa5, %fs11, %fs10;\n\
             cvt.rn.bf16x2.f32 %pa6, %fs13, %fs12; cvt.rn.bf16x2.f32 %pa7, %fs15, %fs14;\n",
    );
    for g in 0..32u32 {
        let a = g * 4;
        let _ = writeln!(
            out,
            "             mul.f32 %fo{}, %fo{}, %fx4; mul.f32 %fo{}, %fo{}, %fx4; mul.f32 %fo{}, %fo{}, %fx5; mul.f32 %fo{}, %fo{}, %fx5;",
            a, a, a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    out.push_str(
        "             cp.async.wait_group 0;\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             wgmma.fence.sync.aligned;\n",
    );
    for chunk in 0..4u32 {
        let base = chunk * 32;
        let mut fo = String::from("{");
        for j in 0..32u32 {
            if j > 0 {
                fo.push(',');
            }
            let _ = write!(fo, "%fo{}", base + j);
        }
        fo.push('}');
        if chunk == 0 {
            let _ = writeln!(out, "             add.u64 %rd_tb2, %rd_kv0, 128;");
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {fo}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_kv0, 1, 1, 1, 1;");
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {fo}, {{%pa4,%pa5,%pa6,%pa7}}, %rd_tb2, 1, 1, 1, 1;");
        } else {
            let off = chunk * 256;
            let _ = writeln!(out, "             add.u64 %rd_tb, %rd_kv0, {off}; add.u64 %rd_tb2, %rd_tb, 128;");
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {fo}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_tb, 1, 1, 1, 1;");
            let _ = writeln!(out, "             wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {fo}, {{%pa4,%pa5,%pa6,%pa7}}, %rd_tb2, 1, 1, 1, 1;");
        }
    }
    out.push_str(
        "             wgmma.commit_group.sync.aligned;\n\
             wgmma.wait_group.sync.aligned 0;\n\
             bar.sync 0;\n\
             add.u32 %r25, %r25, 32;\n\
             bra L_G4FA_KV;\n\
         L_G4FA_EPI:\n\
             rcp.approx.f32 %fx0, %fl0;\n\
             rcp.approx.f32 %fx1, %fl1;\n",
    );
    for g in 0..32u32 {
        let a = g * 4;
        let off_f32 = g * 32;
        let off_bf16 = g * 16;
        let _ = writeln!(
            out,
            "             @%p0 mul.f32 %fo{a0}, %fo{a0}, %fx0; @%p0 mul.f32 %fo{a1}, %fo{a1}, %fx0; @%p0 st.global.v2.f32 [%rd_o0 + {off_f32}], {{%fo{a0}, %fo{a1}}};\n\
             @%p1 mul.f32 %fo{a2}, %fo{a2}, %fx1; @%p1 mul.f32 %fo{a3}, %fo{a3}, %fx1; @%p1 st.global.v2.f32 [%rd_o1 + {off_f32}], {{%fo{a2}, %fo{a3}}};\n\
             @%p11 cvt.rn.bf16x2.f32 %hb0, %fo{a1}, %fo{a0}; @%p11 cvt.rn.bf16x2.f32 %hb1, %fo{a3}, %fo{a2};\n\
             and.pred %p6, %p0, %p11; @%p6 st.global.b32 [%rd_ob0 + {off_bf16}], %hb0;\n\
             and.pred %p7, %p1, %p11; @%p7 st.global.b32 [%rd_ob1 + {off_bf16}], %hb1;",
            a0 = a,
            a1 = a + 1,
            a2 = a + 2,
            a3 = a + 3,
        );
    }
    out.push_str(
        "             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 4. g4_wgmma_bf16_m64n8_4s_f32
    //    Hopper SM90a 4-stage transposed WGMMA BF16 decode GEMM / multi-GEMM:
    //    A = W[64, 64] (8 KB/stage x 4 = 32 KB), B = X[8, 64] (1 KB/stage x 4 = 4 KB).
    //    Total SMEM = 36 KiB -> 6 CTAs/SM (2x occupancy of m64n64 65.5 KiB), only 4 acc regs,
    //    128B coalesced cp.async.cg for W, 1 KB cp.async for X, 0-ULP BI across B=1..=8.
    //    Grid: (total_n / 64, ceil(M / 8), sk), Block: (128, 1, 1).
    //    Requires ni % 64 == 0 and K % (64 * sk) == 0, k_tiles / sk >= 4.
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_wgmma_bf16_m64n8_4s_f32(\n\
             .param .u64 p_x_bf16,\n\
             .param .u64 p_w0,\n\
             .param .u64 p_o0,\n\
             .param .u32 p_n0,\n\
             .param .u64 p_w1,\n\
             .param .u64 p_o1,\n\
             .param .u32 p_n1,\n\
             .param .u64 p_w2,\n\
             .param .u64 p_o2,\n\
             .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K,\n\
             .param .u32 p_sk\n\
         )\n\
         {\n\
             .shared .align 1024 .b8 s_w[32768];\n\
             .shared .align 1024 .b8 s_x[4096];\n\
             .reg .pred %p<10>, %px;\n\
             .reg .u32  %r<44>;\n\
             .reg .u64  %rd<24>, %rd_w0, %rd_ws16, %rd_x0;\n\
             .reg .u64  %rd_da0, %rd_da1, %rd_da2, %rd_da3, %rd_db0, %rd_db1, %rd_db2, %rd_db3;\n\
             .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb;\n\
             .reg .u64  %rd_sw0, %rd_sw1, %rd_sw2, %rd_sw3, %rd_sx0, %rd_sx1, %rd_sx2, %rd_sx3;\n\
             .reg .u64  %rd_kbb, %rd_kbb0, %rd_o0, %rd_o1;\n\
             .reg .f32  %fa<4>;\n\
             ld.param.u64 %rd0, [p_x_bf16];\n\
             ld.param.u32 %r0,  [p_n0];\n\
             ld.param.u32 %r1,  [p_n1];\n\
             ld.param.u32 %r2,  [p_n2];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r35, [p_sk];\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             setp.lt.u32 %p0, %r6, %r0; @%p0 bra L_W8_M0;\n\
             sub.u32 %r6, %r6, %r0;\n\
             setp.lt.u32 %p0, %r6, %r1; @%p0 bra L_W8_M1;\n\
             sub.u32 %r6, %r6, %r1;\n\
             setp.lt.u32 %p0, %r6, %r2; @!%p0 bra L_W8_EXIT;\n\
             ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd4, [p_o2]; mov.u32 %r11, %r2; bra L_W8_GO;\n\
         L_W8_M0:\n\
             ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd4, [p_o0]; mov.u32 %r11, %r0; bra L_W8_GO;\n\
         L_W8_M1:\n\
             ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd4, [p_o1]; mov.u32 %r11, %r1;\n\
         L_W8_GO:\n\
             mov.u32 %r3, %tid.x;\n\
             shr.u32 %r4, %r3, 5;\n\
             and.b32 %r5, %r3, 31;\n\
             shr.u32 %r7, %r5, 2;\n\
             and.b32 %r8, %r5, 3;\n\
             mov.u32 %r34, %ctaid.z;\n\
             shr.u32 %r15, %r12, 6;\n\
             mul.lo.u32 %r37, %r15, %r34;\n\
             div.u32 %r37, %r37, %r35;\n\
             add.u32 %r36, %r34, 1;\n\
             mul.lo.u32 %r36, %r15, %r36;\n\
             div.u32 %r36, %r36, %r35;\n\
             sub.u32 %r36, %r36, %r37;\n\
             cvt.u64.u32 %rd_kbb0, %r37; shl.b64 %rd_kbb0, %rd_kbb0, 7;\n\
             and.b32 %r16, %r3, 7;\n\
             shr.u32 %r17, %r3, 3;\n\
             and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;\n\
             shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;\n\
             shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;\n\
             // W pointers (4 rows per thread, stride 16 rows)\n\
             add.u32 %r22, %r6, %r17; mul.wide.u32 %rd_w0, %r22, %r12; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd2, %rd_w0;\n\
             cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 5;\n\
             // X pointer (only r17 < 8 loads 8 rows = 1 KB into s_x)\n\
             mov.u32 %r25, %ctaid.y; shl.b32 %r25, %r25, 3;\n\
             sub.u32 %r31, %r10, 1;\n\
             add.u32 %r21, %r25, %r17;\n\
             setp.lt.u32 %px, %r17, 8;\n\
             min.u32 %r21, %r21, %r31;\n\
             mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             // SMEM bases & descriptors\n\
             mov.u64 %rd9, s_w; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd_sw0, %rd9, %rd10; add.u64 %rd_sw1, %rd_sw0, 8192;\n\
             add.u64 %rd_sw2, %rd_sw1, 8192; add.u64 %rd_sw3, %rd_sw2, 8192;\n\
             and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024; add.u64 %rd_da3, %rd_da0, 1536;\n\
             mov.u64 %rd11, s_x;\n\
             add.u64 %rd_sx0, %rd11, %rd10; add.u64 %rd_sx1, %rd_sx0, 1024;\n\
             add.u64 %rd_sx2, %rd_sx1, 1024; add.u64 %rd_sx3, %rd_sx2, 1024;\n\
             and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             add.u64 %rd_db1, %rd_db0, 64; add.u64 %rd_db2, %rd_db0, 128; add.u64 %rd_db3, %rd_db0, 192;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             // Prologue: start fetching stage-0 read-only W BEFORE PDL wait!
             mov.u64 %rd_kbb, %rd_kbb0;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw0 +    0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd18], 16;\n\
             griddepcontrol.wait;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd_sx0], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             add.u64 %rd_kbb, %rd_kbb, 128;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw1 +    0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 6144], [%rd18], 16;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd_sx1], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             add.u64 %rd_kbb, %rd_kbb, 128;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw2 +    0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw2 + 2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw2 + 4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw2 + 6144], [%rd18], 16;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd_sx2], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 2;\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             wgmma.fence.sync.aligned;\n\
             mov.u32 %r28, 0;\n\
         L_W8_KB:\n\
             and.b32 %r30, %r28, 3;\n\
             setp.eq.u32 %p7, %r30, 0; selp.u64 %rd_da, %rd_da0, %rd_da1, %p7; selp.u64 %rd_db, %rd_db0, %rd_db1, %p7;\n\
             setp.eq.u32 %p7, %r30, 2; selp.u64 %rd_da, %rd_da2, %rd_da,  %p7; selp.u64 %rd_db, %rd_db2, %rd_db,  %p7;\n\
             setp.eq.u32 %p7, %r30, 3; selp.u64 %rd_da, %rd_da3, %rd_da,  %p7; selp.u64 %rd_db, %rd_db3, %rd_db,  %p7;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_da, %rd_db, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.commit_group.sync.aligned;\n\
             add.u32 %r41, %r28, 3;\n\
             setp.lt.u32 %p7, %r41, %r36;\n\
             @!%p7 bra L_W8_WAIT;\n\
             wgmma.wait_group.sync.aligned 1;\n\
             and.b32 %r42, %r41, 3;\n\
             setp.eq.u32 %p8, %r42, 0; selp.u64 %rd21, %rd_sx0, %rd_sx1, %p8; selp.u64 %rd22, %rd_sw0, %rd_sw1, %p8;\n\
             setp.eq.u32 %p8, %r42, 2; selp.u64 %rd21, %rd_sx2, %rd21,   %p8; selp.u64 %rd22, %rd_sw2, %rd22,   %p8;\n\
             setp.eq.u32 %p8, %r42, 3; selp.u64 %rd21, %rd_sx3, %rd21,   %p8; selp.u64 %rd22, %rd_sw3, %rd22,   %p8;\n\
             add.u64 %rd_kbb, %rd_kbb, 128;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +    0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 6144], [%rd18], 16;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd21], [%rd18], 16;\n\
             cp.async.commit_group;\n\
         L_W8_WAIT:\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p2, %r28, %r36;\n\
             @!%p2 bra L_W8_ST;\n\
             sub.u32 %r41, %r36, %r28;\n\
             setp.ge.u32 %p7, %r41, 3; @%p7 bra L_W8_LW2;\n\
             setp.eq.u32 %p7, %r41, 2; @%p7 bra L_W8_LW1;\n\
             cp.async.wait_group 0; bra L_W8_LWSYNC;\n\
         L_W8_LW1:\n\
             cp.async.wait_group 1; bra L_W8_LWSYNC;\n\
         L_W8_LW2:\n\
             cp.async.wait_group 2;\n\
         L_W8_LWSYNC:\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             bra L_W8_KB;\n\
         L_W8_ST:\n\
             wgmma.wait_group.sync.aligned 0;\n\
             griddepcontrol.launch_dependents;\n\
             // D[n0, m0]=%fa0, D[n0, m1]=%fa1, D[n1, m0]=%fa2, D[n1, m1]=%fa3\n\
             shl.b32 %r23, %r4, 4; add.u32 %r23, %r23, %r7; add.u32 %r23, %r6, %r23;\n\
             shl.b32 %r26, %r8, 1; add.u32 %r26, %r25, %r26;\n\
             add.u32 %r27, %r26, 1;\n\
             mul.lo.u32 %r38, %r34, %r10;\n\
             setp.lt.u32 %p0, %r26, %r10;\n\
             @!%p0 bra L_W8_ST1;\n\
             add.u32 %r39, %r38, %r26;\n\
             mul.wide.u32 %rd_o0, %r39, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;\n\
             st.global.f32 [%rd_o0 +  0], %fa0;\n\
             st.global.f32 [%rd_o0 + 32], %fa2;\n\
         L_W8_ST1:\n\
             setp.lt.u32 %p1, %r27, %r10;\n\
             @!%p1 bra L_W8_EXIT;\n\
             add.u32 %r40, %r38, %r27;\n\
             mul.wide.u32 %rd_o1, %r40, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;\n\
             st.global.f32 [%rd_o1 +  0], %fa1;\n\
             st.global.f32 [%rd_o1 + 32], %fa3;\n\
         L_W8_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 5. g4_gqa_attn_dec_splitkv_f32 (Grid: (nq, M, 4), Block: (128, 1, 1))
    //    Fixed-order S=16 strided Split-KV decode attention for hd in {256, 512},
    //    scaling=1.0, causal + sliding window. Eliminates the 1-warp L=2K cliff.
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_gqa_attn_dec_splitkv_f32(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k_cache,\n\
             .param .u64 p_v_cache,\n\
             .param .u64 p_part_ml,\n\
             .param .u64 p_part_o,\n\
             .param .u64 p_meta,\n\
             .param .u32 p_nq,\n\
             .param .u32 p_nkv,\n\
             .param .u32 p_hd,\n\
             .param .u32 p_window,\n\
             .param .u64 p_kv_stride,\n\
             .param .u32 p_batched,\n\
             .param .u32 p_meta_stride_bytes\n\
         )\n\
         {\n\
             .reg .pred %p<4>, %p_bat, %p_d512, %p_win;\n\
             .reg .u32  %r<28>, %kraw<8>, %vraw<8>, %u<8>;\n\
             .reg .u64  %rd<18>;\n\
             .reg .f32  %q<16>, %acc<16>, %k<8>, %v<8>, %f<10>;\n\
             ld.param.u64 %rd0, [p_q];\n\
             ld.param.u64 %rd1, [p_k_cache];\n\
             ld.param.u64 %rd2, [p_v_cache];\n\
             ld.param.u64 %rd3, [p_part_ml];\n\
             ld.param.u64 %rd16, [p_part_o];\n\
             ld.param.u64 %rd4, [p_meta];\n\
             ld.param.u32 %r0, [p_nq];\n\
             ld.param.u32 %r1, [p_nkv];\n\
             ld.param.u32 %r2, [p_hd];\n\
             ld.param.u32 %r3, [p_window];\n\
             ld.param.u64 %rd5, [p_kv_stride];\n\
             ld.param.u32 %r4, [p_batched];\n\
             ld.param.u32 %r25, [p_meta_stride_bytes];\n\
             mov.u32 %r5, %tid.x;\n\
             shr.u32 %r6, %r5, 5;\n\
             and.b32 %r7, %r5, 31;\n\
             mov.u32 %r9, %ctaid.x;\n\
             mov.u32 %r10, %ctaid.y;\n\
             mov.u32 %r26, %ctaid.z; shl.b32 %r26, %r26, 2; add.u32 %r26, %r26, %r6;\n\
             setp.ne.u32 %p_bat, %r4, 0;\n\
             @%p_bat bra L_SK_BAT;\n\
             mov.u32 %r11, 0;\n\
             ld.global.u32 %r12, [%rd4];\n\
             add.u32 %r12, %r12, %r10;\n\
             bra L_SK_META_OK;\n\
         L_SK_BAT:\n\
             cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;\n\
             ld.global.u32 %r11, [%rd6];\n\
             cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7;\n\
             ld.global.u32 %r12, [%rd6];\n\
         L_SK_META_OK:\n\
             div.u32 %r13, %r0, %r1;\n\
             div.u32 %r14, %r9, %r13;\n\
             setp.eq.u32 %p_d512, %r2, 512;\n\
             mul.lo.u32 %r15, %r0, %r2;\n\
             mul.lo.u32 %r16, %r10, %r15;\n\
             mad.lo.u32 %r16, %r9, %r2, %r16;\n\
             shl.b32 %r17, %r7, 3;\n\
             add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd6, %r16, 4; add.u64 %rd7, %rd0, %rd6;\n\
             griddepcontrol.wait;\n\
             ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd7 + 0];\n\
             ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%rd7 + 16];\n\
             @%p_d512 ld.global.v4.f32 {%q8, %q9, %q10, %q11}, [%rd7 + 1024];\n\
             @%p_d512 ld.global.v4.f32 {%q12, %q13, %q14, %q15}, [%rd7 + 1040];\n\
             cvt.u64.u32 %rd9, %r11; mul.lo.u64 %rd9, %rd9, %rd5;\n\
             mul.lo.u32 %r18, %r1, %r2; shl.b32 %r19, %r18, 1;\n\
             mul.lo.u32 %r20, %r14, %r2; add.u32 %r20, %r20, %r17;\n\
             mul.wide.u32 %rd10, %r20, 2;\n\
             add.u64 %rd11, %rd1, %rd9; add.u64 %rd11, %rd11, %rd10;\n\
             add.u64 %rd12, %rd2, %rd9; add.u64 %rd12, %rd12, %rd10;\n\
             add.u32 %r22, %r12, 1;\n\
             mov.u32 %r21, 0;\n\
             setp.gt.u32 %p_win, %r3, 0;\n\
             @!%p_win bra L_SK_NW;\n\
             setp.gt.u32 %p0, %r22, %r3;\n\
             @%p0 sub.u32 %r21, %r22, %r3;\n\
         L_SK_NW:\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "             mov.f32 %acc{i}, 0.0;");
    }
    out.push_str(
        "             mov.f32 %f0, 0ff149f2ca;\n\
             mov.f32 %f1, 0.0;\n\
             add.u32 %r23, %r21, %r26;\n\
             cvt.u64.u32 %rd13, %r19;\n\
             mul.wide.u32 %rd14, %r23, %r19;\n\
             add.u64 %rd11, %rd11, %rd14;\n\
             add.u64 %rd12, %rd12, %rd14;\n\
             shl.b64 %rd15, %rd13, 4;\n\
         L_SK_LOOP:\n\
             setp.ge.u32 %p0, %r23, %r22; @%p0 bra L_SK_DONE;\n\
             ld.global.nc.v4.u32 {%kraw0, %kraw1, %kraw2, %kraw3}, [%rd11 + 0];\n\
             ld.global.nc.v4.u32 {%vraw0, %vraw1, %vraw2, %vraw3}, [%rd12 + 0];\n\
             mov.f32 %f2, 0.0;\n",
    );
    for j in 0..4 {
        let e0 = j * 2;
        let e1 = j * 2 + 1;
        let _ = writeln!(
            out,
            "             and.b32 %u0, %kraw{j}, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k{e0}, %u0;\n\
             and.b32 %u1, %kraw{j}, 0xFFFF0000; mov.b32 %k{e1}, %u1;\n\
             fma.rn.f32 %f2, %q{e0}, %k{e0}, %f2; fma.rn.f32 %f2, %q{e1}, %k{e1}, %f2;"
        );
    }
    out.push_str(
        "             @!%p_d512 bra L_SK_REDUCE;\n\
             ld.global.nc.v4.u32 {%kraw4, %kraw5, %kraw6, %kraw7}, [%rd11 + 512];\n\
             ld.global.nc.v4.u32 {%vraw4, %vraw5, %vraw6, %vraw7}, [%rd12 + 512];\n",
    );
    for j in 0..4 {
        let e0 = 8 + j * 2;
        let e1 = 8 + j * 2 + 1;
        let kreg = 4 + j;
        let _ = writeln!(
            out,
            "             and.b32 %u0, %kraw{kreg}, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;\n\
             and.b32 %u1, %kraw{kreg}, 0xFFFF0000; mov.b32 %k1, %u1;\n\
             fma.rn.f32 %f2, %q{e0}, %k0, %f2; fma.rn.f32 %f2, %q{e1}, %k1, %f2;"
        );
    }
    out.push_str(
        "         L_SK_REDUCE:\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 31, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 31, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 31, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 31, 0xffffffff; add.f32 %f2, %f2, %f3;\n\
             max.f32 %f4, %f0, %f2;\n\
             sub.f32 %f5, %f0, %f4; mul.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f5, %f5;\n\
             sub.f32 %f6, %f2, %f4; mul.f32 %f6, %f6, 0f3fb8aa3b; ex2.approx.f32 %f6, %f6;\n\
             fma.rn.f32 %f1, %f1, %f5, %f6;\n\
             mov.f32 %f0, %f4;\n",
    );
    for j in 0..4 {
        let e0 = j * 2;
        let e1 = j * 2 + 1;
        let _ = writeln!(
            out,
            "             and.b32 %u0, %vraw{j}, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v{e0}, %u0;\n\
             and.b32 %u1, %vraw{j}, 0xFFFF0000; mov.b32 %v{e1}, %u1;\n\
             mul.f32 %acc{e0}, %acc{e0}, %f5; fma.rn.f32 %acc{e0}, %f6, %v{e0}, %acc{e0};\n\
             mul.f32 %acc{e1}, %acc{e1}, %f5; fma.rn.f32 %acc{e1}, %f6, %v{e1}, %acc{e1};"
        );
    }
    out.push_str("             @!%p_d512 bra L_SK_NEXT;\n");
    for j in 0..4 {
        let e0 = 8 + j * 2;
        let e1 = 8 + j * 2 + 1;
        let vreg = 4 + j;
        let _ = writeln!(
            out,
            "             and.b32 %u0, %vraw{vreg}, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;\n\
             and.b32 %u1, %vraw{vreg}, 0xFFFF0000; mov.b32 %v1, %u1;\n\
             mul.f32 %acc{e0}, %acc{e0}, %f5; fma.rn.f32 %acc{e0}, %f6, %v0, %acc{e0};\n\
             mul.f32 %acc{e1}, %acc{e1}, %f5; fma.rn.f32 %acc{e1}, %f6, %v1, %acc{e1};"
        );
    }
    out.push_str(
        "         L_SK_NEXT:\n\
             add.u64 %rd11, %rd11, %rd15;\n\
             add.u64 %rd12, %rd12, %rd15;\n\
             add.u32 %r23, %r23, 16;\n\
             bra L_SK_LOOP;\n\
         L_SK_DONE:\n\
             // slot_idx = (m * nq + hq) * 16 + split_id\n\
             mad.lo.u32 %r27, %r10, %r0, %r9;\n\
             shl.b32 %r27, %r27, 4; add.u32 %r27, %r27, %r26;\n\
             setp.eq.u32 %p0, %r7, 0;\n\
             @!%p0 bra L_SK_STO;\n\
             cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd3, %rd8;\n\
             st.global.v2.f32 [%rd8], {%f0, %f1};\n\
         L_SK_STO:\n\
             mul.wide.u32 %rd8, %r27, %r2; cvt.u64.u32 %rd17, %r17; add.u64 %rd8, %rd8, %rd17; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd16, %rd8;\n\
             st.global.v4.f32 [%rd8 +    0], {%acc0, %acc1, %acc2, %acc3};\n\
             st.global.v4.f32 [%rd8 +   16], {%acc4, %acc5, %acc6, %acc7};\n\
             @%p_d512 st.global.v4.f32 [%rd8 + 1024], {%acc8, %acc9, %acc10, %acc11};\n\
             @%p_d512 st.global.v4.f32 [%rd8 + 1040], {%acc12, %acc13, %acc14, %acc15};\n\
             griddepcontrol.launch_dependents;\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 6. g4_gqa_attn_dec_merge_f32 (Grid: (nq, M, 1), Block: (128, 1, 1))
    //    Fixed-order s=0..15 reduction of Split-KV partials -> F32 p_out + BF16 p_out_bf16.
    //    Each thread owns contiguous pair (2*tid, 2*tid+1) (+256 if hd == 512).
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_gqa_attn_dec_merge_f32(\n\
             .param .u64 p_part_ml,\n\
             .param .u64 p_part_o,\n\
             .param .u64 p_out,\n\
             .param .u64 p_out_bf16,\n\
             .param .u32 p_nq,\n\
             .param .u32 p_hd\n\
         )\n\
         {\n\
             .shared .align 4 .f32 sm_w[17];\n\
             .reg .pred %p<4>, %p_d512, %p_bf;\n\
             .reg .u32  %r<12>;\n\
             .reg .b32  %hb0, %hb1;\n\
             .reg .u64  %rd<12>;\n\
             .reg .f32  %m<16>, %l<16>, %w, %mall, %lall, %invl, %a0, %a1, %a2, %a3, %v0, %v1, %v2, %v3;\n\
             ld.param.u64 %rd0, [p_part_ml];\n\
             ld.param.u64 %rd1, [p_part_o];\n\
             ld.param.u64 %rd2, [p_out];\n\
             ld.param.u64 %rd3, [p_out_bf16];\n\
             ld.param.u32 %r0, [p_nq];\n\
             ld.param.u32 %r1, [p_hd];\n\
             mov.u32 %r2, %tid.x;\n\
             mov.u32 %r3, %ctaid.x;\n\
             mov.u32 %r4, %ctaid.y;\n\
             setp.eq.u32 %p_d512, %r1, 512;\n\
             setp.ne.u64 %p_bf, %rd3, 0;\n\
             mad.lo.u32 %r5, %r4, %r0, %r3;\n\
             shl.b32 %r6, %r5, 4;\n\
             setp.eq.u32 %p0, %r2, 0;\n\
             griddepcontrol.wait;\n\
             @!%p0 bra L_MG_SYNC;\n\
             cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 3; add.u64 %rd4, %rd0, %rd4;\n\
             mov.f32 %mall, 0ff149f2ca;\n",
    );
    for s in 0..16 {
        let off = s * 8;
        let _ = writeln!(
            out,
            "             ld.global.v2.f32 {{%m{s}, %l{s}}}, [%rd4 + {off}];\n\
             setp.gt.f32 %p1, %l{s}, 0.0; selp.f32 %v0, %m{s}, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;"
        );
    }
    out.push_str("             mov.f32 %lall, 0.0;\n");
    for s in 0..16 {
        let off = s * 4;
        let _ = writeln!(
            out,
            "             setp.gt.f32 %p1, %l{s}, 0.0; sub.f32 %w, %m{s}, %mall; mul.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;\n\
             st.shared.f32 [sm_w + {off}], %w; fma.rn.f32 %lall, %l{s}, %w, %lall;"
        );
    }
    out.push_str(
        "             rcp.approx.f32 %invl, %lall;\n\
             st.shared.f32 [sm_w + 64], %invl;\n\
         L_MG_SYNC:\n\
             bar.sync 0;\n\
             ld.shared.f32 %invl, [sm_w + 64];\n\
             shl.b32 %r7, %r2, 1;\n\
             mul.wide.u32 %rd5, %r6, %r1; cvt.u64.u32 %rd6, %r7; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;\n\
             cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;\n\
             mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;\n\
             mov.u32 %r8, 0;\n\
             mov.u64 %rd8, sm_w;\n\
         L_MG_LOOP:\n\
             setp.ge.u32 %p0, %r8, 16; @%p0 bra L_MG_STORE;\n\
             ld.shared.f32 %w, [%rd8];\n\
             setp.eq.f32 %p1, %w, 0.0; @%p1 bra L_MG_SKIP;\n\
             ld.global.v2.f32 {%v0, %v1}, [%rd5 + 0];\n\
             fma.rn.f32 %a0, %v0, %w, %a0; fma.rn.f32 %a1, %v1, %w, %a1;\n\
             @!%p_d512 bra L_MG_SKIP;\n\
             ld.global.v2.f32 {%v2, %v3}, [%rd5 + 1024];\n\
             fma.rn.f32 %a2, %v2, %w, %a2; fma.rn.f32 %a3, %v3, %w, %a3;\n\
         L_MG_SKIP:\n\
             add.u64 %rd5, %rd5, %rd7; add.u64 %rd8, %rd8, 4; add.u32 %r8, %r8, 1; bra L_MG_LOOP;\n\
         L_MG_STORE:\n\
             mul.f32 %a0, %a0, %invl; mul.f32 %a1, %a1, %invl;\n\
             mul.wide.u32 %rd9, %r5, %r1; add.u64 %rd9, %rd9, %rd6;\n\
             shl.b64 %rd10, %rd9, 2; add.u64 %rd10, %rd2, %rd10;\n\
             st.global.v2.f32 [%rd10 + 0], {%a0, %a1};\n\
             @%p_d512 mul.f32 %a2, %a2, %invl; @%p_d512 mul.f32 %a3, %a3, %invl;\n\
             @%p_d512 st.global.v2.f32 [%rd10 + 1024], {%a2, %a3};\n\
             @!%p_bf bra L_MG_EXIT;\n\
             shl.b64 %rd11, %rd9, 1; add.u64 %rd11, %rd3, %rd11;\n\
             cvt.rn.bf16x2.f32 %hb0, %a1, %a0;\n\
             st.global.b32 [%rd11 + 0], %hb0;\n\
             @%p_d512 cvt.rn.bf16x2.f32 %hb1, %a3, %a2;\n\
             @%p_d512 st.global.b32 [%rd11 + 512], %hb1;\n\
         L_MG_EXIT:\n\
             griddepcontrol.launch_dependents;\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 7. g4_sk_reduce_multi3_f32 (Grid: (ceil(total_n / 256), M, 1), Block: (256, 1, 1))
    //    1-launch PDL Split-K reducer for up to 3 matrices (e.g. Q+K+V with sk=3).
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_sk_reduce_multi3_f32(\n\
             .param .u64 p_part0, .param .u64 p_o0, .param .u32 p_n0,\n\
             .param .u64 p_part1, .param .u64 p_o1, .param .u32 p_n1,\n\
             .param .u64 p_part2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_sk\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32  %r<12>;\n\
             .reg .u64  %rd<8>;\n\
             .reg .f32  %sum, %v;\n\
             ld.param.u32 %r0, [p_n0];\n\
             ld.param.u32 %r1, [p_n1];\n\
             ld.param.u32 %r2, [p_n2];\n\
             ld.param.u32 %r3, [p_M];\n\
             ld.param.u32 %r4, [p_sk];\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 8; mov.u32 %r6, %tid.x; add.u32 %r5, %r5, %r6;\n\
             mov.u32 %r7, %ctaid.y;\n\
             setp.lt.u32 %p0, %r5, %r0; @%p0 bra L_RM3_0;\n\
             sub.u32 %r5, %r5, %r0;\n\
             setp.lt.u32 %p0, %r5, %r1; @%p0 bra L_RM3_1;\n\
             sub.u32 %r5, %r5, %r1;\n\
             setp.lt.u32 %p0, %r5, %r2; @!%p0 bra L_RM3_EXIT;\n\
             ld.param.u64 %rd0, [p_part2]; ld.param.u64 %rd1, [p_o2]; mov.u32 %r8, %r2; bra L_RM3_GO;\n\
         L_RM3_0:\n\
             ld.param.u64 %rd0, [p_part0]; ld.param.u64 %rd1, [p_o0]; mov.u32 %r8, %r0; bra L_RM3_GO;\n\
         L_RM3_1:\n\
             ld.param.u64 %rd0, [p_part1]; ld.param.u64 %rd1, [p_o1]; mov.u32 %r8, %r1;\n\
         L_RM3_GO:\n\
             mul.wide.u32 %rd2, %r7, %r8; cvt.u64.u32 %rd3, %r5; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2;\n\
             add.u64 %rd4, %rd0, %rd2; add.u64 %rd5, %rd1, %rd2;\n\
             mul.wide.u32 %rd6, %r3, %r8; shl.b64 %rd6, %rd6, 2;\n\
             griddepcontrol.wait;\n\
             ld.global.f32 %sum, [%rd4];\n\
             mov.u32 %r9, 1;\n\
         L_RM3_LP:\n\
             setp.ge.u32 %p0, %r9, %r4; @%p0 bra L_RM3_ST;\n\
             add.u64 %rd4, %rd4, %rd6;\n\
             ld.global.f32 %v, [%rd4];\n\
             add.f32 %sum, %sum, %v;\n\
             add.u32 %r9, %r9, 1; bra L_RM3_LP;\n\
         L_RM3_ST:\n\
             st.global.f32 [%rd5], %sum;\n\
         L_RM3_EXIT:\n\
             griddepcontrol.launch_dependents;\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 8. g4_wgmma_bf16_m128n8_3s_f32
    //    Hopper SM90a 3-stage BN=128 transposed WGMMA BF16 decode GEMM / multi-GEMM:
    //    A = W[128, 64] (16 KB/stage x 3 = 48 KB), B = X[8, 64] (1 KB/stage x 3 = 3 KB).
    //    Total SMEM = 51 KiB -> 4 CTAs/SM, 2x HBM3e bytes per sync, 1/2 X traffic,
    //    L1-cached X (cp.async.ca), balanced arbitrary Split-K, 0-ULP BI across B=1..=8.
    //    Grid: (total_n / 128, ceil(M / 8), sk), Block: (128, 1, 1).
    //    Requires ni % 128 == 0, K % 64 == 0, (K / 64) / sk >= 2.
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_wgmma_bf16_m128n8_3s_f32(\n\
             .param .u64 p_x_bf16,\n\
             .param .u64 p_w0,\n\
             .param .u64 p_o0,\n\
             .param .u32 p_n0,\n\
             .param .u64 p_w1,\n\
             .param .u64 p_o1,\n\
             .param .u32 p_n1,\n\
             .param .u64 p_w2,\n\
             .param .u64 p_o2,\n\
             .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K,\n\
             .param .u32 p_sk\n\
         )\n\
         {\n\
             .shared .align 1024 .b8 s_w[49152];\n\
             .shared .align 1024 .b8 s_x[3072];\n\
             .reg .pred %p<10>, %px;\n\
             .reg .u32  %r<46>;\n\
             .reg .u64  %rd<24>, %rd_w0, %rd_ws16, %rd_x0;\n\
             .reg .u64  %rd_da0, %rd_da1, %rd_da2, %rd_db0, %rd_db1, %rd_db2;\n\
             .reg .u64  %rd_da, %rd_dab, %rd_db, %rd_ta, %rd_tab, %rd_tb;\n\
             .reg .u64  %rd_sw0, %rd_sw1, %rd_sw2, %rd_sx0, %rd_sx1, %rd_sx2;\n\
             .reg .u64  %rd_kbb, %rd_kbb0, %rd_o0, %rd_o1;\n\
             .reg .f32  %fa<4>, %fb<4>;\n\
             ld.param.u64 %rd0, [p_x_bf16];\n\
             ld.param.u32 %r0,  [p_n0];\n\
             ld.param.u32 %r1,  [p_n1];\n\
             ld.param.u32 %r2,  [p_n2];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r35, [p_sk];\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;\n\
             setp.lt.u32 %p0, %r6, %r0; @%p0 bra L_W128_M0;\n\
             sub.u32 %r6, %r6, %r0;\n\
             setp.lt.u32 %p0, %r6, %r1; @%p0 bra L_W128_M1;\n\
             sub.u32 %r6, %r6, %r1;\n\
             setp.lt.u32 %p0, %r6, %r2; @!%p0 bra L_W128_EXIT;\n\
             ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd4, [p_o2]; mov.u32 %r11, %r2; bra L_W128_GO;\n\
         L_W128_M0:\n\
             ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd4, [p_o0]; mov.u32 %r11, %r0; bra L_W128_GO;\n\
         L_W128_M1:\n\
             ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd4, [p_o1]; mov.u32 %r11, %r1;\n\
         L_W128_GO:\n\
             mov.u32 %r3, %tid.x;\n\
             shr.u32 %r4, %r3, 5;\n\
             and.b32 %r5, %r3, 31;\n\
             shr.u32 %r7, %r5, 2;\n\
             and.b32 %r8, %r5, 3;\n\
             mov.u32 %r34, %ctaid.z;\n\
             shr.u32 %r15, %r12, 6;\n\
             mul.lo.u32 %r37, %r15, %r34;\n\
             div.u32 %r37, %r37, %r35;\n\
             add.u32 %r36, %r34, 1;\n\
             mul.lo.u32 %r36, %r15, %r36;\n\
             div.u32 %r36, %r36, %r35;\n\
             sub.u32 %r36, %r36, %r37;\n\
             cvt.u64.u32 %rd_kbb0, %r37; shl.b64 %rd_kbb0, %rd_kbb0, 7;\n\
             and.b32 %r16, %r3, 7;\n\
             shr.u32 %r17, %r3, 3;\n\
             and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;\n\
             shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;\n\
             shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;\n\
             add.u32 %r22, %r6, %r17; mul.wide.u32 %rd_w0, %r22, %r12; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd2, %rd_w0;\n\
             cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 5;\n\
             mov.u32 %r25, %ctaid.y; shl.b32 %r25, %r25, 3;\n\
             sub.u32 %r31, %r10, 1;\n\
             add.u32 %r21, %r25, %r17;\n\
             setp.lt.u32 %px, %r17, 8;\n\
             min.u32 %r21, %r21, %r31;\n\
             mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             mov.u64 %rd9, s_w; cvt.u64.u32 %rd10, %r19;\n\
             add.u64 %rd_sw0, %rd9, %rd10; add.u64 %rd_sw1, %rd_sw0, 16384; add.u64 %rd_sw2, %rd_sw1, 16384;\n\
             and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             add.u64 %rd_da1, %rd_da0, 1024; add.u64 %rd_da2, %rd_da0, 2048;\n\
             mov.u64 %rd11, s_x;\n\
             add.u64 %rd_sx0, %rd11, %rd10; add.u64 %rd_sx1, %rd_sx0, 1024; add.u64 %rd_sx2, %rd_sx1, 1024;\n\
             and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             add.u64 %rd_db1, %rd_db0, 64; add.u64 %rd_db2, %rd_db0, 128;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;\n\
             mov.u64 %rd_kbb, %rd_kbb0;\n\
             // Stage 0 W before PDL wait\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;\n\
             griddepcontrol.wait;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd_sx0], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             // Stage 1\n\
             add.u64 %rd_kbb, %rd_kbb, 128;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw1 +     0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  6144], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 +  8192], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 10240], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 12288], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw1 + 14336], [%rd18], 16;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd_sx1], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             cp.async.wait_group 1;\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             wgmma.fence.sync.aligned;\n\
             mov.u32 %r28, 0;\n\
             mov.u32 %r30, 0;\n\
             mov.u32 %r42, 2;\n\
         L_W128_KB:\n\
             setp.eq.u32 %p7, %r30, 0; selp.u64 %rd_da, %rd_da0, %rd_da1, %p7; selp.u64 %rd_db, %rd_db0, %rd_db1, %p7;\n\
             setp.eq.u32 %p7, %r30, 2; selp.u64 %rd_da, %rd_da2, %rd_da,  %p7; selp.u64 %rd_db, %rd_db2, %rd_db,  %p7;\n\
             add.u64 %rd_dab, %rd_da, 512;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_da,  %rd_db, 1, 1, 1, 0, 0;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3}, %rd_dab, %rd_db, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tab, %rd_dab, 2; add.u64 %rd_tb, %rd_db, 2;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta,  %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3}, %rd_tab, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tab, %rd_dab, 4; add.u64 %rd_tb, %rd_db, 4;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta,  %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3}, %rd_tab, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tab, %rd_dab, 6; add.u64 %rd_tb, %rd_db, 6;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta,  %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3}, %rd_tab, %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.commit_group.sync.aligned;\n\
             add.u32 %r41, %r28, 2;\n\
             setp.lt.u32 %p7, %r41, %r36;\n\
             @!%p7 bra L_W128_WAIT;\n\
             wgmma.wait_group.sync.aligned 1;\n\
             setp.eq.u32 %p8, %r42, 0; selp.u64 %rd21, %rd_sx0, %rd_sx1, %p8; selp.u64 %rd22, %rd_sw0, %rd_sw1, %p8;\n\
             setp.eq.u32 %p8, %r42, 2; selp.u64 %rd21, %rd_sx2, %rd21,   %p8; selp.u64 %rd22, %rd_sw2, %rd22,   %p8;\n\
             add.u64 %rd_kbb, %rd_kbb, 128;\n\
             add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;\n\
             add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;\n\
             @%px add.u64 %rd18, %rd_x0, %rd_kbb; @%px cp.async.ca.shared.global [%rd21], [%rd18], 16;\n\
             cp.async.commit_group;\n\
             add.u32 %r42, %r42, 1; setp.eq.u32 %p8, %r42, 3; selp.u32 %r42, 0, %r42, %p8;\n\
         L_W128_WAIT:\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p2, %r28, %r36;\n\
             @!%p2 bra L_W128_ST;\n\
             add.u32 %r30, %r30, 1; setp.eq.u32 %p8, %r30, 3; selp.u32 %r30, 0, %r30, %p8;\n\
             sub.u32 %r41, %r36, %r28;\n\
             setp.ge.u32 %p7, %r41, 2; @%p7 bra L_W128_LW1;\n\
             cp.async.wait_group 0; bra L_W128_SYNC;\n\
         L_W128_LW1:\n\
             cp.async.wait_group 1;\n\
         L_W128_SYNC:\n\
             bar.sync 0;\n\
             fence.proxy.async.shared::cta;\n\
             bra L_W128_KB;\n\
         L_W128_ST:\n\
             wgmma.wait_group.sync.aligned 0;\n\
             griddepcontrol.launch_dependents;\n\
             shl.b32 %r23, %r4, 4; add.u32 %r23, %r23, %r7; add.u32 %r23, %r6, %r23;\n\
             shl.b32 %r26, %r8, 1; add.u32 %r26, %r25, %r26;\n\
             add.u32 %r27, %r26, 1;\n\
             mul.lo.u32 %r38, %r34, %r10;\n\
             setp.lt.u32 %p0, %r26, %r10;\n\
             @!%p0 bra L_W128_ST1;\n\
             add.u32 %r39, %r38, %r26;\n\
             mul.wide.u32 %rd_o0, %r39, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;\n\
             st.global.f32 [%rd_o0 +   0], %fa0;\n\
             st.global.f32 [%rd_o0 +  32], %fa2;\n\
             st.global.f32 [%rd_o0 + 256], %fb0;\n\
             st.global.f32 [%rd_o0 + 288], %fb2;\n\
         L_W128_ST1:\n\
             setp.lt.u32 %p1, %r27, %r10;\n\
             @!%p1 bra L_W128_EXIT;\n\
             add.u32 %r40, %r38, %r27;\n\
             mul.wide.u32 %rd_o1, %r40, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;\n\
             st.global.f32 [%rd_o1 +   0], %fa1;\n\
             st.global.f32 [%rd_o1 +  32], %fa3;\n\
             st.global.f32 [%rd_o1 + 256], %fb1;\n\
             st.global.f32 [%rd_o1 + 288], %fb3;\n\
         L_W128_EXIT:\n\
             ret;\n\
         }\n\n",
    );

    // ------------------------------------------------------------------------
    // 9. g4_wgmma_bf16_m64n8_4s_tma_f32
    //    Hopper SM90a 4-stage 2D-TMA transposed WGMMA BF16 decode GEMM / multi-GEMM:
    //    A = W[64, 64] (8 KB/stage x 4 = 32 KB), B = X[8, 64] (1 KB/stage x 4 = 4 KB),
    //    mbar[4] (32 B). Total SMEM = 36.03 KiB -> 6 CTAs/SM.
    //    Thread 0 issues 2D TMA with 128B swizzle + 256B L2 promotion + hardware OOB zero-fill
    //    (0-ULP BI across M=1..=8, zero LSU stall, stage-0 W fetch before PDL wait).
    //    Grid: (total_n / 64, ceil(M / 8), sk), Block: (128, 1, 1).
    //    Requires ni % 64 == 0, K % 64 == 0, (K / 64) / sk >= 3, 16B-aligned pointers.
    // ------------------------------------------------------------------------
    out.push_str(
        ".visible .entry g4_wgmma_bf16_m64n8_4s_tma_f32(\n\
             .param .align 64 .b8 p_tma_x[128],\n\
             .param .align 64 .b8 p_tma_w0[128],\n\
             .param .u64 p_o0,\n\
             .param .u32 p_n0,\n\
             .param .align 64 .b8 p_tma_w1[128],\n\
             .param .u64 p_o1,\n\
             .param .u32 p_n1,\n\
             .param .align 64 .b8 p_tma_w2[128],\n\
             .param .u64 p_o2,\n\
             .param .u32 p_n2,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K,\n\
             .param .u32 p_sk\n\
         )\n\
         {\n\
             .shared .align 1024 .b8 s_w[32768];\n\
             .shared .align 1024 .b8 s_x[4096];\n\
             .shared .align 8 .u64 mbar[4];\n\
             .reg .pred %p<10>, %pt0;\n\
             .reg .u32  %r<48>, %r_sw, %r_sx, %r_mb, %r_kcol, %r_par, %r_mbc, %r_mbn, %r_swn, %r_sxn;\n\
             .reg .u64  %rd<16>, %rd_tx, %rd_tw, %rd_da0, %rd_da1, %rd_da2, %rd_da3, %rd_db0, %rd_db1, %rd_db2, %rd_db3;\n\
             .reg .u64  %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_o0, %rd_o1;\n\
             .reg .f32  %fa<4>;\n\
             ld.param.u32 %r0,  [p_n0];\n\
             ld.param.u32 %r1,  [p_n1];\n\
             ld.param.u32 %r2,  [p_n2];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r35, [p_sk];\n\
             mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             setp.lt.u32 %p0, %r6, %r0; @%p0 bra L_TMA_M0;\n\
             sub.u32 %r6, %r6, %r0;\n\
             setp.lt.u32 %p0, %r6, %r1; @%p0 bra L_TMA_M1;\n\
             sub.u32 %r6, %r6, %r1;\n\
             setp.lt.u32 %p0, %r6, %r2; @!%p0 bra L_TMA_EXIT;\n\
             cvta.param.u64 %rd_tw, p_tma_w2; ld.param.u64 %rd4, [p_o2]; mov.u32 %r11, %r2; bra L_TMA_GO;\n\
         L_TMA_M0:\n\
             cvta.param.u64 %rd_tw, p_tma_w0; ld.param.u64 %rd4, [p_o0]; mov.u32 %r11, %r0; bra L_TMA_GO;\n\
         L_TMA_M1:\n\
             cvta.param.u64 %rd_tw, p_tma_w1; ld.param.u64 %rd4, [p_o1]; mov.u32 %r11, %r1;\n\
         L_TMA_GO:\n\
             cvta.param.u64 %rd_tx, p_tma_x;\n\
             mov.u32 %r3, %tid.x;\n\
             shr.u32 %r4, %r3, 5;\n\
             and.b32 %r5, %r3, 31;\n\
             shr.u32 %r7, %r5, 2;\n\
             and.b32 %r8, %r5, 3;\n\
             setp.eq.u32 %pt0, %r3, 0;\n\
             mov.u32 %r34, %ctaid.z;\n\
             shr.u32 %r15, %r12, 6;\n\
             mul.lo.u32 %r37, %r15, %r34;\n\
             div.u32 %r37, %r37, %r35;\n\
             add.u32 %r36, %r34, 1;\n\
             mul.lo.u32 %r36, %r15, %r36;\n\
             div.u32 %r36, %r36, %r35;\n\
             sub.u32 %r36, %r36, %r37;\n\
             shl.b32 %r_kcol, %r37, 7;\n\
             mov.u32 %r25, %ctaid.y; shl.b32 %r25, %r25, 3;\n\
             mov.u32 %r_sw, s_w; mov.u32 %r_sx, s_x; mov.u32 %r_mb, mbar;\n\
             @!%pt0 bra L_TMA_MBD;\n\
             mbarrier.init.shared::cta.b64 [%r_mb +  0], 1;\n\
             mbarrier.init.shared::cta.b64 [%r_mb +  8], 1;\n\
             mbarrier.init.shared::cta.b64 [%r_mb + 16], 1;\n\
             mbarrier.init.shared::cta.b64 [%r_mb + 24], 1;\n\
         L_TMA_MBD:\n\
             bar.sync 0;\n\
             mov.u64 %rd9, s_w;\n\
             and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024; add.u64 %rd_da3, %rd_da0, 1536;\n\
             mov.u64 %rd11, s_x;\n\
             and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             add.u64 %rd_db1, %rd_db0, 64; add.u64 %rd_db2, %rd_db0, 128; add.u64 %rd_db3, %rd_db0, 192;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             // Stage 0 W TMA BEFORE PDL wait, then X TMA after PDL wait\n\
             @%pt0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mb + 0], 9216;\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sw + 0], [%rd_tw, {%r_kcol, %r6}], [%r_mb + 0];\n\
             griddepcontrol.wait;\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sx + 0], [%rd_tx, {%r_kcol, %r25}], [%r_mb + 0];\n\
             add.u32 %r_kcol, %r_kcol, 128;\n\
             @%pt0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mb + 8], 9216;\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sw + 8192], [%rd_tw, {%r_kcol, %r6}], [%r_mb + 8];\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sx + 1024], [%rd_tx, {%r_kcol, %r25}], [%r_mb + 8];\n\
             add.u32 %r_kcol, %r_kcol, 128;\n\
             @%pt0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mb + 16], 9216;\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sw + 16384], [%rd_tw, {%r_kcol, %r6}], [%r_mb + 16];\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sx + 2048], [%rd_tx, {%r_kcol, %r25}], [%r_mb + 16];\n\
             wgmma.fence.sync.aligned;\n\
             mov.u32 %r28, 0;\n\
         L_TMA_KB:\n\
             and.b32 %r30, %r28, 3;\n\
             shr.u32 %r_par, %r28, 2; and.b32 %r_par, %r_par, 1;\n\
             shl.b32 %r_mbc, %r30, 3; add.u32 %r_mbc, %r_mb, %r_mbc;\n\
         L_TMA_CW:\n\
             mbarrier.try_wait.parity.shared::cta.b64 %p9, [%r_mbc], %r_par;\n\
             @!%p9 bra L_TMA_CW;\n\
             setp.eq.u32 %p7, %r30, 0; selp.u64 %rd_da, %rd_da0, %rd_da1, %p7; selp.u64 %rd_db, %rd_db0, %rd_db1, %p7;\n\
             setp.eq.u32 %p7, %r30, 2; selp.u64 %rd_da, %rd_da2, %rd_da,  %p7; selp.u64 %rd_db, %rd_db2, %rd_db,  %p7;\n\
             setp.eq.u32 %p7, %r30, 3; selp.u64 %rd_da, %rd_da3, %rd_da,  %p7; selp.u64 %rd_db, %rd_db3, %rd_db,  %p7;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_da, %rd_db, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;\n\
             wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;\n\
             wgmma.commit_group.sync.aligned;\n\
             add.u32 %r41, %r28, 3;\n\
             setp.lt.u32 %p7, %r41, %r36;\n\
             @!%p7 bra L_TMA_NEXT;\n\
             wgmma.wait_group.sync.aligned 1;\n\
             and.b32 %r42, %r41, 3;\n\
             shl.b32 %r_mbn, %r42, 3;  add.u32 %r_mbn, %r_mb, %r_mbn;\n\
             shl.b32 %r_swn, %r42, 13; add.u32 %r_swn, %r_sw, %r_swn;\n\
             shl.b32 %r_sxn, %r42, 10; add.u32 %r_sxn, %r_sx, %r_sxn;\n\
             add.u32 %r_kcol, %r_kcol, 128;\n\
             @%pt0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mbn], 9216;\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_swn], [%rd_tw, {%r_kcol, %r6}], [%r_mbn];\n\
             @%pt0 cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r_sxn], [%rd_tx, {%r_kcol, %r25}], [%r_mbn];\n\
         L_TMA_NEXT:\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p2, %r28, %r36;\n\
             @%p2 bra L_TMA_KB;\n\
             wgmma.wait_group.sync.aligned 0;\n\
             griddepcontrol.launch_dependents;\n\
             shl.b32 %r23, %r4, 4; add.u32 %r23, %r23, %r7; add.u32 %r23, %r6, %r23;\n\
             shl.b32 %r26, %r8, 1; add.u32 %r26, %r25, %r26;\n\
             add.u32 %r27, %r26, 1;\n\
             mul.lo.u32 %r38, %r34, %r10;\n\
             setp.lt.u32 %p0, %r26, %r10;\n\
             @!%p0 bra L_TMA_ST1;\n\
             add.u32 %r39, %r38, %r26;\n\
             mul.wide.u32 %rd_o0, %r39, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;\n\
             st.global.f32 [%rd_o0 +  0], %fa0;\n\
             st.global.f32 [%rd_o0 + 32], %fa2;\n\
         L_TMA_ST1:\n\
             setp.lt.u32 %p1, %r27, %r10;\n\
             @!%p1 bra L_TMA_EXIT;\n\
             add.u32 %r40, %r38, %r27;\n\
             mul.wide.u32 %rd_o1, %r40, %r11; cvt.u64.u32 %rd9, %r23; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;\n\
             st.global.f32 [%rd_o1 +  0], %fa1;\n\
             st.global.f32 [%rd_o1 + 32], %fa3;\n\
         L_TMA_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}
