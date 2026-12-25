//! Work Order #3 (`cycle3-r45`) -- Vectorized Warp-per-Head Zero-Atomic Gemma-4 GQA Attention
//! & GPU BF16 Embedding Gather (`ptx_gemma4_fast.rs`).
//!
//! Brand-new PTX module: leaves frozen `ptx_gemma4.rs` and all other PTX modules byte-identical.
//!
//! Replaces the scalar 1-KV-token `ld.global.u16` + 2x `bar.sync 0` attention loop in
//! `ptx_gemma4.rs` with a zero-barrier warp-per-query-head kernel using 128-bit `ld.global.nc.v4.u32`
//! coalesced KV loads (8 BF16 elements per thread = 512 B/warp transaction), 2-instruction BF16->F32
//! bit unpack, and 5-step warp butterfly reduction (`head_dim in {256, 512}`, `scaling = 1.0`,
//! causal + sliding window, 0-ULP batch-invariant across `B = 1..=64`).
//! Also adds `g4_embed_gather_bf16_f32` to eliminate host CPU BF16->F32 conversion and 44 MB PCIe
//! embedding uploads during 2K prefill.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_gemma4_fast.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Build portable `sm_80` PTX for fast Gemma-4 GQA attention (`hd=256/512`) and BF16 embed gather.
pub fn build_gemma4_fast_ptx() -> String {
    let mut out = String::with_capacity(32 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. g4_embed_gather_bf16_f32 (Grid: ceil(H/256), M; Block: 256)\n\
         //    Gathers BF16 embeddings on GPU and scales by sqrt(H) into F32 [M, H].\n\
         // ============================================================================\n\
         .visible .entry g4_embed_gather_bf16_f32(\n\
             .param .u64 p_embed_bf16,\n\
             .param .u64 p_toks,\n\
             .param .u64 p_out,\n\
             .param .u32 p_H,\n\
             .param .u32 p_vocab,\n\
             .param .f32 p_scale\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32  %r<8>;\n\
             .reg .u16  %u16;\n\
             .reg .u64  %rd<6>;\n\
             .reg .f32  %f<3>;\n\
             ld.param.u64 %rd0, [p_embed_bf16];\n\
             ld.param.u64 %rd1, [p_toks];\n\
             ld.param.u64 %rd2, [p_out];\n\
             ld.param.u32 %r0, [p_H];\n\
             ld.param.u32 %r1, [p_vocab];\n\
             ld.param.f32 %f0, [p_scale];\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r0; @!%p0 bra L_GE_EXIT;\n\
             mov.u32 %r4, %ctaid.y;\n\
             cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;\n\
             ld.global.nc.u32 %r5, [%rd3];\n\
             sub.u32 %r6, %r1, 1;\n\
             min.u32 %r5, %r5, %r6;\n\
             mul.wide.u32 %rd4, %r5, %r0; cvt.u64.u32 %rd5, %r2; add.u64 %rd4, %rd4, %rd5;\n\
             shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd0, %rd4;\n\
             ld.global.nc.u16 %u16, [%rd4];\n\
             cvt.u32.u16 %r7, %u16; shl.b32 %r7, %r7, 16; mov.b32 %f1, %r7;\n\
             mul.rn.f32 %f2, %f1, %f0;\n\
             mul.wide.u32 %rd4, %r4, %r0; add.u64 %rd4, %rd4, %rd5;\n\
             shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd2, %rd4;\n\
             st.global.f32 [%rd4], %f2;\n\
         L_GE_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 2. g4_gqa_attn_fast_f32 (Grid: ceil(nq / warps_per_cta), M; Block: 32*W)\n\
         //    Zero-barrier vectorized warp-per-Q-head Gemma-4 GQA Attention (hd=256|512,\n\
         //    scaling=1.0, sliding window or full causal, 0-ULP batch-invariant).\n\
         // ============================================================================\n\
         .visible .entry g4_gqa_attn_fast_f32(\n\
             .param .u64 p_q,\n\
             .param .u64 p_k_cache,\n\
             .param .u64 p_v_cache,\n\
             .param .u64 p_out,\n\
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
             .reg .u32  %r<26>, %kraw<8>, %vraw<8>, %u<8>;\n\
             .reg .u64  %rd<16>;\n\
             .reg .f32  %q<16>, %acc<16>, %k<8>, %v<8>, %f<10>;\n\
             ld.param.u64 %rd0, [p_q];\n\
             ld.param.u64 %rd1, [p_k_cache];\n\
             ld.param.u64 %rd2, [p_v_cache];\n\
             ld.param.u64 %rd3, [p_out];\n\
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
             mov.u32 %r8, %ntid.x; shr.u32 %r8, %r8, 5;\n\
             mov.u32 %r9, %ctaid.x; mad.lo.u32 %r9, %r9, %r8, %r6;\n\
             setp.lt.u32 %p0, %r9, %r0; @!%p0 bra L_GF_EXIT;\n\
             mov.u32 %r10, %ctaid.y;\n\
             setp.ne.u32 %p_bat, %r4, 0;\n\
             @%p_bat bra L_GF_BAT;\n\
             mov.u32 %r11, 0;\n\
             ld.global.u32 %r12, [%rd4];\n\
             add.u32 %r12, %r12, %r10;\n\
             bra L_GF_META_OK;\n\
         L_GF_BAT:\n\
             cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;\n\
             ld.global.u32 %r11, [%rd6];\n\
             cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7;\n\
             ld.global.u32 %r12, [%rd6];\n\
         L_GF_META_OK:\n\
             div.u32 %r13, %r0, %r1;\n\
             div.u32 %r14, %r9, %r13;\n\
             setp.eq.u32 %p_d512, %r2, 512;\n\
             // Q & Out base for (m=%r10, hq=%r9), lane owns 8 contiguous elems [lane*8..lane*8+7] (+256 if hd==512)\n\
             mul.lo.u32 %r15, %r0, %r2;\n\
             mul.lo.u32 %r16, %r10, %r15;\n\
             mad.lo.u32 %r16, %r9, %r2, %r16;\n\
             shl.b32 %r17, %r7, 3;\n\
             add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd6, %r16, 4;\n\
             add.u64 %rd7, %rd0, %rd6;\n\
             add.u64 %rd8, %rd3, %rd6;\n\
             ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd7 + 0];\n\
             ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%rd7 + 16];\n\
             @%p_d512 ld.global.v4.f32 {%q8, %q9, %q10, %q11}, [%rd7 + 1024];\n\
             @%p_d512 ld.global.v4.f32 {%q12, %q13, %q14, %q15}, [%rd7 + 1040];\n\
             // KV slot & head base: [sid=%r11, 0, hkv=%r14, lane*8]\n\
             cvt.u64.u32 %rd9, %r11; mul.lo.u64 %rd9, %rd9, %rd5;\n\
             mul.lo.u32 %r18, %r1, %r2;\n\
             shl.b32 %r19, %r18, 1;\n\
             mul.lo.u32 %r20, %r14, %r2; add.u32 %r20, %r20, %r17;\n\
             mul.wide.u32 %rd10, %r20, 2;\n\
             add.u64 %rd11, %rd1, %rd9; add.u64 %rd11, %rd11, %rd10;\n\
             add.u64 %rd12, %rd2, %rd9; add.u64 %rd12, %rd12, %rd10;\n\
             // Causal + sliding window [t_start=%r21, t_end=%r22)\n\
             add.u32 %r22, %r12, 1;\n\
             mov.u32 %r21, 0;\n\
             setp.gt.u32 %p_win, %r3, 0;\n\
             @!%p_win bra L_GF_NW;\n\
             setp.gt.u32 %p0, %r22, %r3;\n\
             @%p0 sub.u32 %r21, %r22, %r3;\n\
         L_GF_NW:\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %acc{i}, 0.0;");
    }
    out.push_str(
        "    mov.f32 %f0, 0ff149f2ca; // m_cur = -1e30\n\
             mov.f32 %f1, 0.0;        // l_cur = 0.0\n\
             mov.u32 %r23, %r21;\n\
             cvt.u64.u32 %rd15, %r19;\n\
             mul.wide.u32 %rd13, %r23, %r19;\n\
             add.u64 %rd11, %rd11, %rd13;\n\
             add.u64 %rd12, %rd12, %rd13;\n\
         L_GF_LOOP:\n\
             setp.ge.u32 %p0, %r23, %r22; @%p0 bra L_GF_DONE;\n\
             ld.global.nc.v4.u32 {%kraw0, %kraw1, %kraw2, %kraw3}, [%rd11 + 0];\n\
             shl.b32 %u0, %kraw0, 16; mov.b32 %k0, %u0; and.b32 %u1, %kraw0, 0xffff0000; mov.b32 %k1, %u1;\n\
             shl.b32 %u2, %kraw1, 16; mov.b32 %k2, %u2; and.b32 %u3, %kraw1, 0xffff0000; mov.b32 %k3, %u3;\n\
             shl.b32 %u4, %kraw2, 16; mov.b32 %k4, %u4; and.b32 %u5, %kraw2, 0xffff0000; mov.b32 %k5, %u5;\n\
             shl.b32 %u6, %kraw3, 16; mov.b32 %k6, %u6; and.b32 %u7, %kraw3, 0xffff0000; mov.b32 %k7, %u7;\n\
             mul.rn.f32 %f2, %q0, %k0;\n\
             fma.rn.f32 %f2, %q1, %k1, %f2;\n\
             fma.rn.f32 %f2, %q2, %k2, %f2;\n\
             fma.rn.f32 %f2, %q3, %k3, %f2;\n\
             fma.rn.f32 %f2, %q4, %k4, %f2;\n\
             fma.rn.f32 %f2, %q5, %k5, %f2;\n\
             fma.rn.f32 %f2, %q6, %k6, %f2;\n\
             fma.rn.f32 %f2, %q7, %k7, %f2;\n\
             @!%p_d512 bra L_GF_REDUCE;\n\
             ld.global.nc.v4.u32 {%kraw4, %kraw5, %kraw6, %kraw7}, [%rd11 + 512];\n\
             shl.b32 %u0, %kraw4, 16; mov.b32 %k0, %u0; and.b32 %u1, %kraw4, 0xffff0000; mov.b32 %k1, %u1;\n\
             shl.b32 %u2, %kraw5, 16; mov.b32 %k2, %u2; and.b32 %u3, %kraw5, 0xffff0000; mov.b32 %k3, %u3;\n\
             shl.b32 %u4, %kraw6, 16; mov.b32 %k4, %u4; and.b32 %u5, %kraw6, 0xffff0000; mov.b32 %k5, %u5;\n\
             shl.b32 %u6, %kraw7, 16; mov.b32 %k6, %u6; and.b32 %u7, %kraw7, 0xffff0000; mov.b32 %k7, %u7;\n\
             fma.rn.f32 %f2, %q8,  %k0, %f2;\n\
             fma.rn.f32 %f2, %q9,  %k1, %f2;\n\
             fma.rn.f32 %f2, %q10, %k2, %f2;\n\
             fma.rn.f32 %f2, %q11, %k3, %f2;\n\
             fma.rn.f32 %f2, %q12, %k4, %f2;\n\
             fma.rn.f32 %f2, %q13, %k5, %f2;\n\
             fma.rn.f32 %f2, %q14, %k6, %f2;\n\
             fma.rn.f32 %f2, %q15, %k7, %f2;\n\
         L_GF_REDUCE:\n\
             shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  8, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  4, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  2, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             shfl.sync.bfly.b32 %f3, %f2,  1, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;\n\
             // Online softmax (scaling = 1.0)\n\
             max.f32 %f4, %f0, %f2;\n\
             sub.rn.f32 %f5, %f0, %f4; mul.rn.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f6, %f5;\n\
             sub.rn.f32 %f5, %f2, %f4; mul.rn.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f7, %f5;\n\
             fma.rn.f32 %f1, %f1, %f6, %f7;\n\
             mov.f32 %f0, %f4;\n\
             // Load V BF16 & update acc0..7 (+ acc8..15 if hd==512)\n\
             ld.global.nc.v4.u32 {%vraw0, %vraw1, %vraw2, %vraw3}, [%rd12 + 0];\n\
             shl.b32 %u0, %vraw0, 16; mov.b32 %v0, %u0; and.b32 %u1, %vraw0, 0xffff0000; mov.b32 %v1, %u1;\n\
             shl.b32 %u2, %vraw1, 16; mov.b32 %v2, %u2; and.b32 %u3, %vraw1, 0xffff0000; mov.b32 %v3, %u3;\n\
             shl.b32 %u4, %vraw2, 16; mov.b32 %v4, %u4; and.b32 %u5, %vraw2, 0xffff0000; mov.b32 %v5, %u5;\n\
             shl.b32 %u6, %vraw3, 16; mov.b32 %v6, %u6; and.b32 %u7, %vraw3, 0xffff0000; mov.b32 %v7, %u7;\n",
    );
    for i in 0..8 {
        let _ = writeln!(
            out,
            "    mul.rn.f32 %acc{i}, %acc{i}, %f6; fma.rn.f32 %acc{i}, %f7, %v{i}, %acc{i};"
        );
    }
    out.push_str(
        "    @!%p_d512 bra L_GF_NEXT;\n\
             ld.global.nc.v4.u32 {%vraw4, %vraw5, %vraw6, %vraw7}, [%rd12 + 512];\n\
             shl.b32 %u0, %vraw4, 16; mov.b32 %v0, %u0; and.b32 %u1, %vraw4, 0xffff0000; mov.b32 %v1, %u1;\n\
             shl.b32 %u2, %vraw5, 16; mov.b32 %v2, %u2; and.b32 %u3, %vraw5, 0xffff0000; mov.b32 %v3, %u3;\n\
             shl.b32 %u4, %vraw6, 16; mov.b32 %v4, %u4; and.b32 %u5, %vraw6, 0xffff0000; mov.b32 %v5, %u5;\n\
             shl.b32 %u6, %vraw7, 16; mov.b32 %v6, %u6; and.b32 %u7, %vraw7, 0xffff0000; mov.b32 %v7, %u7;\n",
    );
    for i in 0..8 {
        let a = i + 8;
        let _ = writeln!(
            out,
            "    mul.rn.f32 %acc{a}, %acc{a}, %f6; fma.rn.f32 %acc{a}, %f7, %v{i}, %acc{a};"
        );
    }
    out.push_str(
        "L_GF_NEXT:\n\
             add.u64 %rd11, %rd11, %rd15;\n\
             add.u64 %rd12, %rd12, %rd15;\n\
             add.u32 %r23, %r23, 1;\n\
             bra L_GF_LOOP;\n\
         L_GF_DONE:\n\
             div.rn.f32 %f8, 0f3f800000, %f1;\n",
    );
    for i in 0..8 {
        let _ = writeln!(out, "    mul.rn.f32 %acc{i}, %acc{i}, %f8;");
    }
    out.push_str(
        "    st.global.v4.f32 [%rd8 + 0], {%acc0, %acc1, %acc2, %acc3};\n\
             st.global.v4.f32 [%rd8 + 16], {%acc4, %acc5, %acc6, %acc7};\n\
             @!%p_d512 bra L_GF_EXIT;\n",
    );
    for i in 8..16 {
        let _ = writeln!(out, "    mul.rn.f32 %acc{i}, %acc{i}, %f8;");
    }
    out.push_str(
        "    st.global.v4.f32 [%rd8 + 1024], {%acc8, %acc9, %acc10, %acc11};\n\
             st.global.v4.f32 [%rd8 + 1040], {%acc12, %acc13, %acc14, %acc15};\n\
         L_GF_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}
