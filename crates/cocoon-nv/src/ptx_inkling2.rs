//! Hand-crafted strictly-ASCII PTX 8.0/8.1 kernels for Thinking Machines Inkling-2-Mini
//! (`Inkling2LoopForConditionalGeneration`: Looped Block-AttnRes + Dynamic/Static ShortConv +
//! Relative-Bias Per-Token Sink GQA + Native NVFP4 Softcapped-SwiGLU MoE).
//!
//! All reductions are zero-atomic and fixed-order so continuous batching (`B=1..=8`) is 100% bit-exact (`0.0%` drift).

pub fn build_inkling2_ptx(cc_major: u32, cc_minor: u32) -> String {
    crate::ptx_qwen4::expand_fp8_fp4_ptx(PTX_INKLING2, cc_major, cc_minor)
}

pub const PTX_INKLING2: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. i2_vec_add_f32: out[i] = a[i] + b[i]  (out may alias a or b)
//    Grid = ((N + 255) / 256, 1, 1), Block = (256, 1, 1)
// ============================================================================
.visible .entry i2_vec_add_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .u64 %pa, %pb, %po, %off;
    .reg .u32 %bid, %tx, %idx, %n;
    .reg .f32 %va, %vb, %vc;
    .reg .pred %p;

    ld.param.u64 %pa, [p_a];
    ld.param.u64 %pb, [p_b];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %n, [p_n];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %bid, 256, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_VA_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %pa, %pa, %off;
    add.u64 %pb, %pb, %off;
    add.u64 %po, %po, %off;
    ld.global.f32 %va, [%pa];
    ld.global.f32 %vb, [%pb];
    add.f32 %vc, %va, %vb;
    st.global.f32 [%po], %vc;
L_VA_EXIT:
    ret;
}

// ============================================================================
// 2. i2_attn_res_mix_f32
//    Exact Block Attention Residuals & Cross-Pass Message Residuals:
//      norm_k[m] = UnweightedRMSNorm(s_k[m], eps)       for k in 0..K (1 <= K <= 6)
//      score[qi, k] = dot(q[qi], norm_k[m]) / sqrt(H)   for qi in 0..nq (1 <= nq <= 4)
//      w[qi, k] = softmax_k(score[qi, k])
//      out[(qi * M + m) * H + i] = sum_k w[qi, k] * norm_k[m, i]
//    Grid = (M, 1, 1), Block = (256, 1, 1)
// ============================================================================
.visible .entry i2_attn_res_mix_f32(
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u64 p_s2,
    .param .u64 p_s3,
    .param .u64 p_s4,
    .param .u64 p_s5,
    .param .u64 p_q,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_nq,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .f32 p_eps
) {
    .shared .align 8 .u64 s_ptrs[6];
    .shared .align 4 .f32 s_red[40];    // 5 reductions x 8 warps: [0..8]=ss, [8..40]=d0..d3
    .shared .align 4 .f32 s_inv[6];
    .shared .align 4 .f32 s_sc[24];     // [qi * 6 + k]: scores -> softmax_w * inv[k]

    .reg .u64 %ps, %pq, %pout, %row_off, %h_bytes, %m_bytes, %addr, %sptr, %soff, %tmp64;
    .reg .u32 %tx, %m, %K, %nq, %M, %H, %k, %i, %lane, %warp, %mask, %qi, %idx;
    .reg .f32 %eps, %hf, %inv_sqrt_h, %v, %ss, %d0, %d1, %d2, %d3, %q0, %q1, %q2, %q3;
    .reg .f32 %o, %inv, %mx, %sm, %e, %w0, %w1, %w2, %w3;
    .reg .pred %p, %pq1, %pq2, %pq3;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %K, [p_k];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %M, [p_m];
    ld.param.u32 %H, [p_h];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %tx, %tid.x;
    mov.u32 %m, %ctaid.x;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    mov.u32 %mask, 0xffffffff;

    mul.wide.u32 %row_off, %m, %H;
    shl.b64 %row_off, %row_off, 2;      // m * H * 4
    cvt.u64.u32 %h_bytes, %H;
    shl.b64 %h_bytes, %h_bytes, 2;      // H * 4
    mul.wide.u32 %m_bytes, %M, %H;
    shl.b64 %m_bytes, %m_bytes, 2;      // M * H * 4

    // Thread 0 stores the 6 state row pointers into s_ptrs[0..6]
    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_ARM_PTRS_SYNC;
    ld.param.u64 %tmp64, [p_s0]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 0],  %tmp64;
    ld.param.u64 %tmp64, [p_s1]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 8],  %tmp64;
    ld.param.u64 %tmp64, [p_s2]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 16], %tmp64;
    ld.param.u64 %tmp64, [p_s3]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 24], %tmp64;
    ld.param.u64 %tmp64, [p_s4]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 32], %tmp64;
    ld.param.u64 %tmp64, [p_s5]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 40], %tmp64;
L_ARM_PTRS_SYNC:
    bar.sync 0;

    setp.gt.u32 %pq1, %nq, 1;
    setp.gt.u32 %pq2, %nq, 2;
    setp.gt.u32 %pq3, %nq, 3;

    // Pass 1: for each state k in 0..K, compute sum(s_k^2) and dot(q[qi], s_k)
    mov.u32 %k, 0;
L_ARM_KLOOP:
    setp.ge.u32 %p, %k, %K;
    @%p bra L_ARM_SOFTMAX;

    mov.u64 %sptr, s_ptrs;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 3; add.u64 %sptr, %sptr, %soff;
    ld.shared.u64 %ps, [%sptr];

    mov.f32 %ss, 0.0;
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.u32 %i, %tx;
L_ARM_DOT:
    setp.ge.u32 %p, %i, %H;
    @%p bra L_ARM_DOT_RED;
    mul.wide.u32 %soff, %i, 4;
    add.u64 %addr, %ps, %soff;
    ld.global.nc.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;

    add.u64 %addr, %pq, %soff;
    ld.global.nc.f32 %q0, [%addr];
    fma.rn.f32 %d0, %q0, %v, %d0;
    @!%pq1 bra L_ARM_DOT_NEXT;
    add.u64 %addr, %addr, %h_bytes;
    ld.global.nc.f32 %q1, [%addr];
    fma.rn.f32 %d1, %q1, %v, %d1;
    @!%pq2 bra L_ARM_DOT_NEXT;
    add.u64 %addr, %addr, %h_bytes;
    ld.global.nc.f32 %q2, [%addr];
    fma.rn.f32 %d2, %q2, %v, %d2;
    @!%pq3 bra L_ARM_DOT_NEXT;
    add.u64 %addr, %addr, %h_bytes;
    ld.global.nc.f32 %q3, [%addr];
    fma.rn.f32 %d3, %q3, %v, %d3;
L_ARM_DOT_NEXT:
    add.u32 %i, %i, 256;
    bra L_ARM_DOT;

L_ARM_DOT_RED:
    // Warp butterfly reduce ss, d0..d3
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;

    shfl.sync.bfly.b32 %o, %d0, 16, 31, %mask; add.f32 %d0, %d0, %o;
    shfl.sync.bfly.b32 %o, %d0,  8, 31, %mask; add.f32 %d0, %d0, %o;
    shfl.sync.bfly.b32 %o, %d0,  4, 31, %mask; add.f32 %d0, %d0, %o;
    shfl.sync.bfly.b32 %o, %d0,  2, 31, %mask; add.f32 %d0, %d0, %o;
    shfl.sync.bfly.b32 %o, %d0,  1, 31, %mask; add.f32 %d0, %d0, %o;

    @!%pq1 bra L_ARM_ST_RED;
    shfl.sync.bfly.b32 %o, %d1, 16, 31, %mask; add.f32 %d1, %d1, %o;
    shfl.sync.bfly.b32 %o, %d1,  8, 31, %mask; add.f32 %d1, %d1, %o;
    shfl.sync.bfly.b32 %o, %d1,  4, 31, %mask; add.f32 %d1, %d1, %o;
    shfl.sync.bfly.b32 %o, %d1,  2, 31, %mask; add.f32 %d1, %d1, %o;
    shfl.sync.bfly.b32 %o, %d1,  1, 31, %mask; add.f32 %d1, %d1, %o;

    @!%pq2 bra L_ARM_ST_RED;
    shfl.sync.bfly.b32 %o, %d2, 16, 31, %mask; add.f32 %d2, %d2, %o;
    shfl.sync.bfly.b32 %o, %d2,  8, 31, %mask; add.f32 %d2, %d2, %o;
    shfl.sync.bfly.b32 %o, %d2,  4, 31, %mask; add.f32 %d2, %d2, %o;
    shfl.sync.bfly.b32 %o, %d2,  2, 31, %mask; add.f32 %d2, %d2, %o;
    shfl.sync.bfly.b32 %o, %d2,  1, 31, %mask; add.f32 %d2, %d2, %o;

    @!%pq3 bra L_ARM_ST_RED;
    shfl.sync.bfly.b32 %o, %d3, 16, 31, %mask; add.f32 %d3, %d3, %o;
    shfl.sync.bfly.b32 %o, %d3,  8, 31, %mask; add.f32 %d3, %d3, %o;
    shfl.sync.bfly.b32 %o, %d3,  4, 31, %mask; add.f32 %d3, %d3, %o;
    shfl.sync.bfly.b32 %o, %d3,  2, 31, %mask; add.f32 %d3, %d3, %o;
    shfl.sync.bfly.b32 %o, %d3,  1, 31, %mask; add.f32 %d3, %d3, %o;

L_ARM_ST_RED:
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, s_red;
    cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr +   0], %ss;
    @%p st.shared.f32 [%sptr +  32], %d0;
    @%p st.shared.f32 [%sptr +  64], %d1;
    @%p st.shared.f32 [%sptr +  96], %d2;
    @%p st.shared.f32 [%sptr + 128], %d3;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_ARM_KNEXT;
    // Sum 8 warps for ss
    ld.shared.f32 %ss, [s_red +  0];
    ld.shared.f32 %o,  [s_red +  4]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red +  8]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red + 12]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red + 16]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red + 20]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red + 24]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_red + 28]; add.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %H;
    div.rn.f32 %ss, %ss, %hf;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;
    mov.u64 %sptr, s_inv;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr], %inv;

    rsqrt.approx.f32 %inv_sqrt_h, %hf;
    mul.f32 %inv, %inv, %inv_sqrt_h;

    // Finalize score[qi, k] for qi in 0..nq
    mov.u32 %qi, 0;
L_ARM_QSC:
    setp.ge.u32 %p, %qi, %nq;
    @%p bra L_ARM_KNEXT;
    add.u32 %idx, %qi, 1;
    shl.b32 %idx, %idx, 5;              // (qi + 1) * 32 bytes
    mov.u64 %sptr, s_red;
    cvt.u64.u32 %soff, %idx; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %d0, [%sptr +  0];
    ld.shared.f32 %o,  [%sptr +  4]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr +  8]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr + 12]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr + 16]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr + 20]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr + 24]; add.f32 %d0, %d0, %o;
    ld.shared.f32 %o,  [%sptr + 28]; add.f32 %d0, %d0, %o;
    mul.f32 %d0, %d0, %inv;
    mul.lo.u32 %idx, %qi, 6;
    add.u32 %idx, %idx, %k;
    mov.u64 %sptr, s_sc;
    cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr], %d0;
    add.u32 %qi, %qi, 1;
    bra L_ARM_QSC;

L_ARM_KNEXT:
    bar.sync 0;
    add.u32 %k, %k, 1;
    bra L_ARM_KLOOP;

L_ARM_SOFTMAX:
    // Thread 0 computes softmax(s_sc[qi, 0..K]) * s_inv[k]
    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_ARM_COMBINE;
    mov.u32 %qi, 0;
L_ARM_SM_Q:
    setp.ge.u32 %p, %qi, %nq;
    @%p bra L_ARM_COMBINE;
    mul.lo.u32 %idx, %qi, 6;
    mov.u64 %sptr, s_sc;
    cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;

    ld.shared.f32 %mx, [%sptr];
    mov.u32 %k, 1;
L_ARM_SM_MAX:
    setp.ge.u32 %p, %k, %K;
    @%p bra L_ARM_SM_EXP;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff;
    ld.shared.f32 %v, [%addr];
    max.f32 %mx, %mx, %v;
    add.u32 %k, %k, 1;
    bra L_ARM_SM_MAX;

L_ARM_SM_EXP:
    mov.f32 %sm, 0.0;
    mov.u32 %k, 0;
L_ARM_SM_E:
    setp.ge.u32 %p, %k, %K;
    @%p bra L_ARM_SM_NORM;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff;
    ld.shared.f32 %v, [%addr];
    sub.f32 %v, %v, %mx;
    mul.f32 %v, %v, 0f3FB8AA3B;         // log2(e)
    ex2.approx.f32 %e, %v;
    st.shared.f32 [%addr], %e;
    add.f32 %sm, %sm, %e;
    add.u32 %k, %k, 1;
    bra L_ARM_SM_E;

L_ARM_SM_NORM:
    mov.u32 %k, 0;
L_ARM_SM_N:
    setp.ge.u32 %p, %k, %K;
    @%p bra L_ARM_SM_QNEXT;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2;
    add.u64 %addr, %sptr, %soff;
    ld.shared.f32 %e, [%addr];
    div.rn.f32 %e, %e, %sm;
    mov.u64 %tmp64, s_inv; add.u64 %tmp64, %tmp64, %soff;
    ld.shared.f32 %inv, [%tmp64];
    mul.f32 %e, %e, %inv;               // w[qi, k] * inv_rms[k]
    st.shared.f32 [%addr], %e;
    add.u32 %k, %k, 1;
    bra L_ARM_SM_N;

L_ARM_SM_QNEXT:
    add.u32 %qi, %qi, 1;
    bra L_ARM_SM_Q;

L_ARM_COMBINE:
    bar.sync 0;
    mov.u32 %i, %tx;
L_ARM_OUT:
    setp.ge.u32 %p, %i, %H;
    @%p bra L_ARM_EXIT;
    mul.wide.u32 %soff, %i, 4;
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.u32 %k, 0;
L_ARM_OUT_K:
    setp.ge.u32 %p, %k, %K;
    @%p bra L_ARM_OUT_ST;
    mov.u64 %sptr, s_ptrs;
    cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 3; add.u64 %sptr, %sptr, %tmp64;
    ld.shared.u64 %ps, [%sptr];
    add.u64 %addr, %ps, %soff;
    ld.global.nc.f32 %v, [%addr];

    mov.u64 %sptr, s_sc;
    cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 2; add.u64 %sptr, %sptr, %tmp64;
    ld.shared.f32 %w0, [%sptr +  0]; fma.rn.f32 %d0, %w0, %v, %d0;
    @%pq1 ld.shared.f32 %w1, [%sptr + 24]; @%pq1 fma.rn.f32 %d1, %w1, %v, %d1;
    @%pq2 ld.shared.f32 %w2, [%sptr + 48]; @%pq2 fma.rn.f32 %d2, %w2, %v, %d2;
    @%pq3 ld.shared.f32 %w3, [%sptr + 72]; @%pq3 fma.rn.f32 %d3, %w3, %v, %d3;
    add.u32 %k, %k, 1;
    bra L_ARM_OUT_K;

L_ARM_OUT_ST:
    add.u64 %addr, %pout, %row_off;
    add.u64 %addr, %addr, %soff;
    st.global.f32 [%addr], %d0;
    @!%pq1 bra L_ARM_OUT_NEXT;
    add.u64 %addr, %addr, %m_bytes; st.global.f32 [%addr], %d1;
    @!%pq2 bra L_ARM_OUT_NEXT;
    add.u64 %addr, %addr, %m_bytes; st.global.f32 [%addr], %d2;
    @!%pq3 bra L_ARM_OUT_NEXT;
    add.u64 %addr, %addr, %m_bytes; st.global.f32 [%addr], %d3;
L_ARM_OUT_NEXT:
    add.u32 %i, %i, 256;
    bra L_ARM_OUT;

L_ARM_EXIT:
    ret;
}

// ============================================================================
// 3. i2_msg_gate_prep_f32
//    cat[m, 0..H] = UnweightedRMSNorm(x[m], eps)
//    cat[m, H..2H] = UnweightedRMSNorm(msg[m], eps)
//    Grid = (M, 2, 1), Block = (256, 1, 1)
// ============================================================================
.visible .entry i2_msg_gate_prep_f32(
    .param .u64 p_x,
    .param .u64 p_msg,
    .param .u64 p_cat,
    .param .u32 p_h,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %psrc, %pcat, %off, %addr, %sptr, %soff;
    .reg .u32 %tx, %m, %which, %H, %i, %lane, %warp, %mask;
    .reg .f32 %eps, %ss, %v, %o, %inv, %hf;
    .reg .pred %p;

    ld.param.u32 %H, [p_h];
    ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x;
    mov.u32 %m, %ctaid.x;
    mov.u32 %which, %ctaid.y;

    setp.eq.u32 %p, %which, 0;
    @%p ld.param.u64 %psrc, [p_x];
    @!%p ld.param.u64 %psrc, [p_msg];
    ld.param.u64 %pcat, [p_cat];

    mul.wide.u32 %off, %m, %H;
    shl.b64 %off, %off, 2;
    add.u64 %psrc, %psrc, %off;

    // cat row = (m * 2 + which) * H * 4
    shl.b32 %i, %m, 1;
    add.u32 %i, %i, %which;
    mul.wide.u32 %off, %i, %H;
    shl.b64 %off, %off, 2;
    add.u64 %pcat, %pcat, %off;

    mov.f32 %ss, 0.0;
    mov.u32 %i, %tx;
L_MGP_SUM:
    setp.ge.u32 %p, %i, %H;
    @%p bra L_MGP_RED;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %psrc, %off;
    ld.global.nc.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra L_MGP_SUM;

L_MGP_RED:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, smem; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_MGP_BCAST;
    ld.shared.f32 %ss, [smem +  0];
    ld.shared.f32 %o,  [smem +  4]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem +  8]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem + 12]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem + 16]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem + 20]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem + 24]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [smem + 28]; add.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %H;
    div.rn.f32 %ss, %ss, %hf;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;
    st.shared.f32 [smem + 0], %inv;
L_MGP_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [smem + 0];

    mov.u32 %i, %tx;
L_MGP_OUT:
    setp.ge.u32 %p, %i, %H;
    @%p bra L_MGP_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %psrc, %off; ld.global.nc.f32 %v, [%addr];
    mul.f32 %v, %v, %inv;
    add.u64 %addr, %pcat, %off; st.global.f32 [%addr], %v;
    add.u32 %i, %i, 256;
    bra L_MGP_OUT;
L_MGP_EXIT:
    ret;
}

// ============================================================================
// 4. i2_msg_gate_apply_f32
//    out[i] = (1 - tanh(forget_raw[i])) * x[i] + tanh(gain_raw[i]) * msg[i]
//    Grid = ((N + 255) / 256, 1, 1), Block = (256, 1, 1)
// ============================================================================
.visible .entry i2_msg_gate_apply_f32(
    .param .u64 p_x,
    .param .u64 p_msg,
    .param .u64 p_fraw,
    .param .u64 p_graw,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .u64 %px, %pm, %pf, %pg, %po, %off;
    .reg .u32 %bid, %tx, %idx, %n;
    .reg .f32 %x, %msg, %z, %az, %e, %num, %den, %ft, %gt, %nt, %res;
    .reg .pred %p, %pneg;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %pm, [p_msg];
    ld.param.u64 %pf, [p_fraw];
    ld.param.u64 %pg, [p_graw];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %n, [p_n];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %bid, 256, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_MGA_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %px, %px, %off; ld.global.f32 %x, [%px];
    add.u64 %pm, %pm, %off; ld.global.f32 %msg, [%pm];
    add.u64 %pf, %pf, %off; ld.global.f32 %z, [%pf];

    // ft = tanh(forget_raw)
    abs.f32 %az, %z;
    mul.f32 %e, %az, 0fc038aa3b;        // -2 * log2(e)
    ex2.approx.f32 %e, %e;
    sub.f32 %num, 0f3f800000, %e;
    add.f32 %den, 0f3f800000, %e;
    div.rn.f32 %ft, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %ft;
    selp.f32 %ft, %nt, %ft, %pneg;

    // gt = tanh(gain_raw)
    add.u64 %pg, %pg, %off; ld.global.f32 %z, [%pg];
    abs.f32 %az, %z;
    mul.f32 %e, %az, 0fc038aa3b;
    ex2.approx.f32 %e, %e;
    sub.f32 %num, 0f3f800000, %e;
    add.f32 %den, 0f3f800000, %e;
    div.rn.f32 %gt, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %gt;
    selp.f32 %gt, %nt, %gt, %pneg;

    sub.f32 %ft, 0f3f800000, %ft;       // 1 - ft
    mul.f32 %res, %ft, %x;
    fma.rn.f32 %res, %gt, %msg, %res;
    add.u64 %po, %po, %off;
    st.global.f32 [%po], %res;
L_MGA_EXIT:
    ret;
}

// ============================================================================
// 5. i2_sconv_static_f32
//    Causal depthwise short convolution (k=4, NO SiLU) + residual + / sqrt(5):
//      w_bf16 layout: [C, 4] BF16 (w[0]=t-3 oldest, w[1]=t-2, w[2]=t-1, w[3]=t current)
//      state layout:  [MAX_BATCH, 3, C] F32 (s0=t-3, s1=t-2, s2=t-1)
//      y[t, c] = (x[t, c] + s0*w0 + s1*w1 + s2*w2 + x[t, c]*w3) * (1/sqrt(5))
//    Supports is_batched=0 (Grid ((C+127)/128, 1), M sequential tokens)
//         AND is_batched=1 (Grid ((C+127)/128, B), 1 token per batch slot sid=meta[b]).
// ============================================================================
.visible .entry i2_sconv_static_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_meta,
    .param .u32 p_m,
    .param .u32 p_c,
    .param .u64 p_slot_stride,
    .param .u32 p_batched
) {
    .reg .pred %p0, %p1, %pbat;
    .reg .u32 %c, %C, %M, %m, %b, %sid, %bat, %r0, %r1, %r2;
    .reg .u64 %pin, %pst, %pw, %pout, %pmeta, %stride, %c_u64, %off, %row_bytes;
    .reg .u64 %ps0, %ps1, %ps2, %pi, %po;
    .reg .f32 %w0, %w1, %w2, %w3, %s0, %s1, %s2, %xt, %y;

    ld.param.u64 %pin, [p_in];
    ld.param.u64 %pst, [p_state];
    ld.param.u64 %pw, [p_w_bf16];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %M, [p_m];
    ld.param.u32 %C, [p_c];
    ld.param.u64 %stride, [p_slot_stride];
    ld.param.u32 %bat, [p_batched];

    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7;
    mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C;
    @%p0 bra L_SCS_EXIT;

    // Load 4 BF16 weights w[c, 0..3]
    cvt.u64.u32 %c_u64, %c;
    shl.b64 %off, %c_u64, 3;
    add.u64 %off, %pw, %off;
    ld.global.nc.v2.u32 {%r0, %r1}, [%off];
    shl.b32 %r2, %r0, 16;          mov.b32 %w0, %r2;
    and.b32 %r2, %r0, 0xFFFF0000;  mov.b32 %w1, %r2;
    shl.b32 %r2, %r1, 16;          mov.b32 %w2, %r2;
    and.b32 %r2, %r1, 0xFFFF0000;  mov.b32 %w3, %r2;

    cvt.u64.u32 %row_bytes, %C; shl.b64 %row_bytes, %row_bytes, 2;
    shl.b64 %off, %c_u64, 2;

    setp.ne.u32 %pbat, %bat, 0;
    @%pbat bra L_SCS_BATCHED;

    // Single-sequence path: M sequential tokens on state base p_state
    add.u64 %ps0, %pst, %off;
    add.u64 %ps1, %ps0, %row_bytes;
    add.u64 %ps2, %ps1, %row_bytes;
    ld.global.f32 %s0, [%ps0];
    ld.global.f32 %s1, [%ps1];
    ld.global.f32 %s2, [%ps2];
    add.u64 %pi, %pin, %off;
    add.u64 %po, %pout, %off;

    mov.u32 %m, 0;
L_SCS_LOOP:
    setp.ge.u32 %p1, %m, %M;
    @%p1 bra L_SCS_STORE;
    ld.global.f32 %xt, [%pi];
    mul.f32 %y, %s0, %w0;
    fma.rn.f32 %y, %s1, %w1, %y;
    fma.rn.f32 %y, %s2, %w2, %y;
    fma.rn.f32 %y, %xt, %w3, %y;
    add.f32 %y, %y, %xt;
    mul.f32 %y, %y, 0f3EE4F92E;         // 1 / sqrt(5.0) = 0.4472135955f
    st.global.f32 [%po], %y;

    mov.f32 %s0, %s1;
    mov.f32 %s1, %s2;
    mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %row_bytes;
    add.u64 %po, %po, %row_bytes;
    add.u32 %m, %m, 1;
    bra L_SCS_LOOP;

L_SCS_STORE:
    st.global.f32 [%ps0], %s0;
    st.global.f32 [%ps1], %s1;
    st.global.f32 [%ps2], %s2;
    ret;

L_SCS_BATCHED:
    mov.u32 %b, %ctaid.y;
    mul.wide.u32 %pi, %b, 4; add.u64 %pi, %pmeta, %pi;
    ld.global.nc.u32 %sid, [%pi];
    cvt.u64.u32 %po, %sid; mul.lo.u64 %po, %po, %stride; add.u64 %pst, %pst, %po;

    add.u64 %ps0, %pst, %off;
    add.u64 %ps1, %ps0, %row_bytes;
    add.u64 %ps2, %ps1, %row_bytes;
    ld.global.f32 %s0, [%ps0];
    ld.global.f32 %s1, [%ps1];
    ld.global.f32 %s2, [%ps2];

    mul.wide.u32 %pi, %b, %C; shl.b64 %pi, %pi, 2; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi;
    add.u64 %pi, %pin, %pi;
    ld.global.f32 %xt, [%pi];

    mul.f32 %y, %s0, %w0;
    fma.rn.f32 %y, %s1, %w1, %y;
    fma.rn.f32 %y, %s2, %w2, %y;
    fma.rn.f32 %y, %xt, %w3, %y;
    add.f32 %y, %y, %xt;
    mul.f32 %y, %y, 0f3EE4F92E;
    st.global.f32 [%po], %y;

    st.global.f32 [%ps0], %s1;
    st.global.f32 [%ps1], %s2;
    st.global.f32 [%ps2], %xt;

L_SCS_EXIT:
    ret;
}

// ============================================================================
// 6. i2_sconv_dynamic_f32
//    Dynamic causal depthwise short convolution (k=4, full-attention layers K & V):
//      static_w_bf16 layout: [4, C] BF16  (lag=0 current, lag=1 t-1, lag=2 t-2, lag=3 t-3!)
//      dyn_w layout:         [M, nkv, 4] F32 (lag=0 current .. lag=3 t-3, head = c / hd)
//      state layout:         [MAX_BATCH, 3, C] F32 (s0=t-3, s1=t-2, s2=t-1)
//      y[t, c] = (x_t + x_t*w0 + s2*w1 + s1*w2 + s0*w3) / 3.0
// ============================================================================
.visible .entry i2_sconv_dynamic_f32(
    .param .u64 p_in,
    .param .u64 p_dyn,
    .param .u64 p_state,
    .param .u64 p_sw_bf16,
    .param .u64 p_out,
    .param .u64 p_meta,
    .param .u32 p_m,
    .param .u32 p_c,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u64 p_slot_stride,
    .param .u32 p_batched
) {
    .reg .pred %p0, %p1, %pbat;
    .reg .u32 %c, %C, %M, %nkv, %hd, %head, %m, %b, %sid, %bat, %r0, %r1, %bf;
    .reg .u16 %u16;
    .reg .u64 %pin, %pdyn, %pst, %psw, %pout, %pmeta, %stride, %c_u64, %off, %row_bytes, %c2_bytes, %dyn_row;
    .reg .u64 %ps0, %ps1, %ps2, %pi, %po, %pd;
    .reg .f32 %sw0, %sw1, %sw2, %sw3, %dw0, %dw1, %dw2, %dw3, %w0, %w1, %w2, %w3;
    .reg .f32 %s0, %s1, %s2, %xt, %y;

    ld.param.u64 %pin, [p_in];
    ld.param.u64 %pdyn, [p_dyn];
    ld.param.u64 %pst, [p_state];
    ld.param.u64 %psw, [p_sw_bf16];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %M, [p_m];
    ld.param.u32 %C, [p_c];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u64 %stride, [p_slot_stride];
    ld.param.u32 %bat, [p_batched];

    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7;
    mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C;
    @%p0 bra L_SCD_EXIT;

    div.u32 %head, %c, %hd;

    // Load 4 BF16 static weights from [4, C]: lag 0..3 at psw + lag*C*2 + c*2
    cvt.u64.u32 %c_u64, %c;
    cvt.u64.u32 %c2_bytes, %C; shl.b64 %c2_bytes, %c2_bytes, 1;
    shl.b64 %off, %c_u64, 1; add.u64 %off, %psw, %off;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw0, %bf; add.u64 %off, %off, %c2_bytes;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw1, %bf; add.u64 %off, %off, %c2_bytes;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw2, %bf; add.u64 %off, %off, %c2_bytes;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw3, %bf;

    cvt.u64.u32 %row_bytes, %C; shl.b64 %row_bytes, %row_bytes, 2;
    cvt.u64.u32 %dyn_row, %nkv; shl.b64 %dyn_row, %dyn_row, 4; // nkv * 4 * 4 bytes
    shl.b64 %off, %c_u64, 2;

    setp.ne.u32 %pbat, %bat, 0;
    @%pbat bra L_SCD_BATCHED;

    add.u64 %ps0, %pst, %off;
    add.u64 %ps1, %ps0, %row_bytes;
    add.u64 %ps2, %ps1, %row_bytes;
    ld.global.f32 %s0, [%ps0];
    ld.global.f32 %s1, [%ps1];
    ld.global.f32 %s2, [%ps2];
    add.u64 %pi, %pin, %off;
    add.u64 %po, %pout, %off;
    mul.wide.u32 %pd, %head, 16; add.u64 %pd, %pdyn, %pd;

    mov.u32 %m, 0;
L_SCD_LOOP:
    setp.ge.u32 %p1, %m, %M;
    @%p1 bra L_SCD_STORE;
    ld.global.f32 %xt, [%pi];
    ld.global.nc.v4.f32 {%dw0, %dw1, %dw2, %dw3}, [%pd];
    add.f32 %w0, %sw0, %dw0;
    add.f32 %w1, %sw1, %dw1;
    add.f32 %w2, %sw2, %dw2;
    add.f32 %w3, %sw3, %dw3;

    mul.f32 %y, %xt, %w0;
    fma.rn.f32 %y, %s2, %w1, %y;
    fma.rn.f32 %y, %s1, %w2, %y;
    fma.rn.f32 %y, %s0, %w3, %y;
    add.f32 %y, %y, %xt;
    mul.f32 %y, %y, 0f3EAAAAAB;         // 1 / 3.0 = 0.333333343f
    st.global.f32 [%po], %y;

    mov.f32 %s0, %s1;
    mov.f32 %s1, %s2;
    mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %row_bytes;
    add.u64 %po, %po, %row_bytes;
    add.u64 %pd, %pd, %dyn_row;
    add.u32 %m, %m, 1;
    bra L_SCD_LOOP;

L_SCD_STORE:
    st.global.f32 [%ps0], %s0;
    st.global.f32 [%ps1], %s1;
    st.global.f32 [%ps2], %s2;
    ret;

L_SCD_BATCHED:
    mov.u32 %b, %ctaid.y;
    mul.wide.u32 %pi, %b, 4; add.u64 %pi, %pmeta, %pi;
    ld.global.nc.u32 %sid, [%pi];
    cvt.u64.u32 %po, %sid; mul.lo.u64 %po, %po, %stride; add.u64 %pst, %pst, %po;

    add.u64 %ps0, %pst, %off;
    add.u64 %ps1, %ps0, %row_bytes;
    add.u64 %ps2, %ps1, %row_bytes;
    ld.global.f32 %s0, [%ps0];
    ld.global.f32 %s1, [%ps1];
    ld.global.f32 %s2, [%ps2];

    mul.wide.u32 %pi, %b, %C; shl.b64 %pi, %pi, 2; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi;
    add.u64 %pi, %pin, %pi;
    ld.global.f32 %xt, [%pi];

    mul.lo.u32 %r0, %b, %nkv; add.u32 %r0, %r0, %head;
    mul.wide.u32 %pd, %r0, 16; add.u64 %pd, %pdyn, %pd;
    ld.global.nc.v4.f32 {%dw0, %dw1, %dw2, %dw3}, [%pd];
    add.f32 %w0, %sw0, %dw0;
    add.f32 %w1, %sw1, %dw1;
    add.f32 %w2, %sw2, %dw2;
    add.f32 %w3, %sw3, %dw3;

    mul.f32 %y, %xt, %w0;
    fma.rn.f32 %y, %s2, %w1, %y;
    fma.rn.f32 %y, %s1, %w2, %y;
    fma.rn.f32 %y, %s0, %w3, %y;
    add.f32 %y, %y, %xt;
    mul.f32 %y, %y, 0f3EAAAAAB;
    st.global.f32 [%po], %y;

    st.global.f32 [%ps0], %s1;
    st.global.f32 [%ps1], %s2;
    st.global.f32 [%ps2], %xt;

L_SCD_EXIT:
    ret;
}

// ============================================================================
// 7. i2_qkvr_prep_f32
//    Single-launch fused Q/K/V/R normalization, L2-clip, optional log-scale tau(pos),
//    and BF16 KV cache store! (hd = 128, d_rel = 16).
//    Grid = (2*nq + 2*nkv, M, 1), Block = (128, 1, 1)
//      blk in [0, nq):                 Q head h -> scale -> L2-clip(qk_thresh) -> *tau -> F32 q_out
//      blk in [nq, nq+nkv):            K head h -> L2-clip(qk_thresh) -> BF16 k_cache
//      blk in [nq+nkv, nq+2*nkv):      V head h -> UnweightedRMSNorm(eps) -> BF16 v_cache
//      blk in [nq+2*nkv, 2*nq+2*nkv):  R head h (tx<16) -> scale -> L2-clip(rel_thresh) -> *tau -> F32 r_out
// ============================================================================
.visible .entry i2_qkvr_prep_f32(
    .param .u64 p_q_in,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_r_in,
    .param .u64 p_q_scale,
    .param .u64 p_r_scale,
    .param .u64 p_q_out,
    .param .u64 p_r_out,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_meta,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .f32 p_qk_thresh,
    .param .f32 p_rel_thresh,
    .param .f32 p_eps,
    .param .u32 p_is_full,
    .param .u32 p_log_floor,
    .param .f32 p_log_alpha,
    .param .u64 p_kv_stride,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 s_wsum[4];
    .reg .u64 %pqi, %pki, %pvi, %pri, %pqs, %prs, %pqo, %pro, %pkc, %pvc, %pmeta, %kv_stride;
    .reg .u64 %addr, %off, %sptr, %soff, %slot_off;
    .reg .u32 %tx, %blk, %m, %nq, %nkv, %is_full, %log_floor, %batched, %sid, %pos, %hidx, %ridx;
    .reg .u32 %lane, %warp, %mask, %bf, %u0, %lsb, %t1, %t2;
    .reg .u16 %w16, %b16;
    .reg .f32 %qk_th, %rel_th, %eps, %log_a, %v, %sc, %ss, %o, %norm, %clip, %tau, %ratio;
    .reg .pred %p, %pbat, %pfull;

    ld.param.u64 %pqi, [p_q_in];
    ld.param.u64 %pki, [p_k_in];
    ld.param.u64 %pvi, [p_v_in];
    ld.param.u64 %pri, [p_r_in];
    ld.param.u64 %pqs, [p_q_scale];
    ld.param.u64 %prs, [p_r_scale];
    ld.param.u64 %pqo, [p_q_out];
    ld.param.u64 %pro, [p_r_out];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %qk_th, [p_qk_thresh];
    ld.param.f32 %rel_th, [p_rel_thresh];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %is_full, [p_is_full];
    ld.param.u32 %log_floor, [p_log_floor];
    ld.param.f32 %log_a, [p_log_alpha];
    ld.param.u64 %kv_stride, [p_kv_stride];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    mov.u32 %mask, 0xffffffff;

    setp.ne.u32 %pbat, %batched, 0;
    @%pbat bra L_QP2_BAT;
    mov.u32 %sid, 0;
    ld.global.u32 %pos, [%pmeta];
    add.u32 %pos, %pos, %m;
    bra L_QP2_META_OK;
L_QP2_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %addr, 32;
    ld.global.u32 %pos, [%addr];
L_QP2_META_OK:

    // Compute tau = 1.0 + alpha * ln(max(1.0, (pos + 1) / log_floor)) if is_full
    mov.f32 %tau, 1.0;
    setp.ne.u32 %pfull, %is_full, 0;
    @!%pfull bra L_QP2_DISPATCH;
    add.u32 %t1, %pos, 1;
    setp.le.u32 %p, %t1, %log_floor;
    @%p bra L_QP2_DISPATCH;
    cvt.rn.f32.u32 %ratio, %t1;
    cvt.rn.f32.u32 %o, %log_floor;
    div.rn.f32 %ratio, %ratio, %o;
    lg2.approx.f32 %ratio, %ratio;
    mul.f32 %ratio, %ratio, 0f3F317218; // * ln(2)
    fma.rn.f32 %tau, %log_a, %ratio, 1.0;

L_QP2_DISPATCH:
    setp.lt.u32 %p, %blk, %nq;
    @%p bra L_QP2_Q;
    sub.u32 %hidx, %blk, %nq;
    setp.lt.u32 %p, %hidx, %nkv;
    @%p bra L_QP2_K;
    sub.u32 %hidx, %hidx, %nkv;
    setp.lt.u32 %p, %hidx, %nkv;
    @%p bra L_QP2_V;
    // R block (d_rel = 16)
    sub.u32 %hidx, %hidx, %nkv;
    setp.ge.u32 %p, %tx, 16;
    @%p bra L_QP2_EXIT;
    mul.lo.u32 %ridx, %m, %nq; add.u32 %ridx, %ridx, %hidx;
    shl.b32 %ridx, %ridx, 4; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pri, %off; ld.global.nc.f32 %v, [%addr];
    shl.b32 %t1, %hidx, 4; add.u32 %t1, %t1, %tx;
    mul.wide.u32 %soff, %t1, 2; add.u64 %addr, %prs, %soff;
    ld.global.nc.u16 %w16, [%addr]; cvt.u32.u16 %bf, %w16; shl.b32 %bf, %bf, 16; mov.b32 %sc, %bf;
    mul.f32 %v, %v, %sc;

    mul.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, 0x0000ffff; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, 0x0000ffff; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, 0x0000ffff; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, 0x0000ffff; add.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss;
    add.f32 %norm, %norm, 0f358637BD;   // + 1e-6
    div.rn.f32 %clip, %rel_th, %norm;
    min.f32 %clip, %clip, 1.0;
    mul.f32 %v, %v, %clip;
    mul.f32 %v, %v, %tau;
    add.u64 %addr, %pro, %off;
    st.global.f32 [%addr], %v;
    ret;

L_QP2_Q:
    mov.u32 %hidx, %blk;
    mul.lo.u32 %ridx, %m, %nq; add.u32 %ridx, %ridx, %hidx;
    shl.b32 %ridx, %ridx, 7; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pqi, %off; ld.global.nc.f32 %v, [%addr];
    shl.b32 %t1, %hidx, 7; add.u32 %t1, %t1, %tx;
    mul.wide.u32 %soff, %t1, 2; add.u64 %addr, %pqs, %soff;
    ld.global.nc.u16 %w16, [%addr]; cvt.u32.u16 %bf, %w16; shl.b32 %bf, %bf, 16; mov.b32 %sc, %bf;
    mul.f32 %v, %v, %sc;

    mul.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, s_wsum; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;
    ld.shared.f32 %ss, [s_wsum + 0]; ld.shared.f32 %o, [s_wsum + 4]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 8]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 12]; add.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss;
    add.f32 %norm, %norm, 0f358637BD;
    div.rn.f32 %clip, %qk_th, %norm;
    min.f32 %clip, %clip, 1.0;
    mul.f32 %v, %v, %clip;
    mul.f32 %v, %v, %tau;
    add.u64 %addr, %pqo, %off;
    st.global.f32 [%addr], %v;
    ret;

L_QP2_K:
    mul.lo.u32 %ridx, %m, %nkv; add.u32 %ridx, %ridx, %hidx;
    shl.b32 %ridx, %ridx, 7; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pki, %off; ld.global.nc.f32 %v, [%addr];

    mul.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, s_wsum; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;
    ld.shared.f32 %ss, [s_wsum + 0]; ld.shared.f32 %o, [s_wsum + 4]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 8]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 12]; add.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss;
    add.f32 %norm, %norm, 0f358637BD;
    div.rn.f32 %clip, %qk_th, %norm;
    min.f32 %clip, %clip, 1.0;
    mul.f32 %v, %v, %clip;

    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    add.u64 %addr, %pkc, %slot_off;
    bra L_QP2_STORE_KV;

L_QP2_V:
    mul.lo.u32 %ridx, %m, %nkv; add.u32 %ridx, %ridx, %hidx;
    shl.b32 %ridx, %ridx, 7; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pvi, %off; ld.global.nc.f32 %v, [%addr];

    mul.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, %mask; add.f32 %ss, %ss, %o;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, s_wsum; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;
    ld.shared.f32 %ss, [s_wsum + 0]; ld.shared.f32 %o, [s_wsum + 4]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 8]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o,  [s_wsum + 12]; add.f32 %ss, %ss, %o;
    mul.f32 %ss, %ss, 0f3C000000;       // / 128.0
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %clip, %ss;
    mul.f32 %v, %v, %clip;

    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    add.u64 %addr, %pvc, %slot_off;

L_QP2_STORE_KV:
    mul.lo.u32 %t2, %pos, %nkv; add.u32 %t2, %t2, %hidx;
    shl.b32 %t2, %t2, 7; add.u32 %t2, %t2, %tx;
    mul.wide.u32 %off, %t2, 2;
    add.u64 %addr, %addr, %off;
    mov.b32 %u0, %v;
    shr.b32 %lsb, %u0, 16; and.b32 %lsb, %lsb, 1;
    add.u32 %u0, %u0, 32767; add.u32 %u0, %u0, %lsb; shr.b32 %u0, %u0, 16;
    cvt.u16.u32 %b16, %u0;
    st.global.u16 [%addr], %b16;
L_QP2_EXIT:
    ret;
}

// ============================================================================
// 8. i2_gqa_rel_sink_attn_f32
//    Zero-atomic fixed-order GQA (24Q/8KV, hd=128, scaling=rsqrt(128)) with:
//      - Hidden-conditioned relative position bias: dot(R[m,hq,0..16], bf16(proj_t[dist,0..16]))
//      - Exact per-token attention sink: m_cur = sink[m, hq], l_cur = 1.0, acc = 0.0
//      - Sliding window (W=1024) or Full causal (window=0)
//      - Fused output gate: out = (acc / l_cur) * sigmoid(gate[m, hq, d])
//    Grid = (nq, M, 1), Block = (128, 1, 1)
// ============================================================================
.visible .entry i2_gqa_rel_sink_attn_f32(
    .param .u64 p_q,
    .param .u64 p_r,
    .param .u64 p_gate,
    .param .u64 p_sinks,
    .param .u64 p_rel_proj_t,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_out,
    .param .u64 p_meta,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_window,
    .param .u32 p_rel_extent,
    .param .u64 p_kv_stride,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 s_wsum[4];
    .shared .align 4 .f32 s_score;
    .reg .u64 %pq, %pr, %pg, %psk, %prpt, %pkc, %pvc, %pout, %pmeta, %kv_stride;
    .reg .u64 %slot_off, %kbase, %vbase, %off, %addr, %sptr, %soff, %kv_row_bytes;
    .reg .u32 %tx, %hq, %m, %nq, %nkv, %win, %rel_ext, %batched, %sid, %pos, %grp, %hkv;
    .reg .u32 %t, %t_start, %dist, %lane, %warp, %mask, %bf, %ridx;
    .reg .u16 %u16;
    .reg .f32 %qv, %rv, %kv, %vv, %gv, %acc, %dot, %rb, %o, %m_cur, %l_cur, %m_new, %alpha, %w, %diff, %sc;
    .reg .pred %p, %pbat, %pwin, %pr16, %pdist;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pr, [p_r];
    ld.param.u64 %pg, [p_gate];
    ld.param.u64 %psk, [p_sinks];
    ld.param.u64 %prpt, [p_rel_proj_t];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %win, [p_window];
    ld.param.u32 %rel_ext, [p_rel_extent];
    ld.param.u64 %kv_stride, [p_kv_stride];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    mov.u32 %mask, 0xffffffff;
    setp.lt.u32 %pr16, %tx, 16;

    setp.ne.u32 %pbat, %batched, 0;
    @%pbat bra L_GA2_BAT;
    mov.u32 %sid, 0;
    ld.global.u32 %pos, [%pmeta];
    add.u32 %pos, %pos, %m;
    bra L_GA2_META_OK;
L_GA2_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %addr, 32;
    ld.global.u32 %pos, [%addr];
L_GA2_META_OK:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    // Load q[m, hq, tx] and gate[m, hq, tx]
    mul.lo.u32 %ridx, %m, %nq; add.u32 %ridx, %ridx, %hq;
    shl.b32 %ridx, %ridx, 7; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pq, %off; ld.global.nc.f32 %qv, [%addr];
    add.u64 %addr, %pg, %off; ld.global.nc.f32 %gv, [%addr];

    // Load r[m, hq, tx] for tx < 16
    mov.f32 %rv, 0.0;
    @!%pr16 bra L_GA2_SINK;
    mul.lo.u32 %ridx, %m, %nq; add.u32 %ridx, %ridx, %hq;
    shl.b32 %ridx, %ridx, 4; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %soff, %ridx, 4; add.u64 %addr, %pr, %soff;
    ld.global.nc.f32 %rv, [%addr];

L_GA2_SINK:
    // Exact per-token attention sink: initialize m_cur = sink[m, hq], l_cur = 1.0, acc = 0.0
    mul.lo.u32 %ridx, %m, %nq; add.u32 %ridx, %ridx, %hq;
    mul.wide.u32 %soff, %ridx, 4; add.u64 %addr, %psk, %soff;
    ld.global.nc.f32 %m_cur, [%addr];
    mov.f32 %l_cur, 1.0;
    mov.f32 %acc, 0.0;

    // Sliding window start: t_start = (win > 0 && pos + 1 > win) ? (pos + 1 - win) : 0
    mov.u32 %t_start, 0;
    setp.gt.u32 %pwin, %win, 0;
    @!%pwin bra L_GA2_KV_SETUP;
    add.u32 %ridx, %pos, 1;
    setp.gt.u32 %p, %ridx, %win;
    @%p sub.u32 %t_start, %ridx, %win;

L_GA2_KV_SETUP:
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    shl.b32 %ridx, %hkv, 7; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %soff, %ridx, 2;
    add.u64 %kbase, %pkc, %slot_off; add.u64 %kbase, %kbase, %soff;
    add.u64 %vbase, %pvc, %slot_off; add.u64 %vbase, %vbase, %soff;
    shl.b32 %ridx, %nkv, 8;            // nkv * 128 * 2 bytes
    cvt.u64.u32 %kv_row_bytes, %ridx;

    mov.u32 %t, %t_start;
L_GA2_LOOP:
    setp.gt.u32 %p, %t, %pos;
    @%p bra L_GA2_DONE;

    cvt.u64.u32 %soff, %t; mul.lo.u64 %soff, %soff, %kv_row_bytes;
    add.u64 %addr, %kbase, %soff;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %kv, %bf;

    mul.f32 %dot, %qv, %kv;
    shfl.sync.bfly.b32 %o, %dot, 16, 31, %mask; add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  8, 31, %mask; add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  4, 31, %mask; add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  2, 31, %mask; add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  1, 31, %mask; add.f32 %dot, %dot, %o;

    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, s_wsum; cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %dot;

    // Relative position bias in threads 0..15 while warps sync
    sub.u32 %dist, %pos, %t;
    setp.lt.u32 %pdist, %dist, %rel_ext;
    mov.f32 %rb, 0.0;
    @!%pr16 bra L_GA2_SYNC;
    @!%pdist bra L_GA2_SYNC;
    shl.b32 %ridx, %dist, 4; add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %soff, %ridx, 2; add.u64 %addr, %prpt, %soff;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %rb, %bf;
    mul.f32 %rb, %rv, %rb;
    shfl.sync.bfly.b32 %o, %rb, 8, 31, 0x0000ffff; add.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 4, 31, 0x0000ffff; add.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 2, 31, 0x0000ffff; add.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 1, 31, 0x0000ffff; add.f32 %rb, %rb, %o;

L_GA2_SYNC:
    bar.sync 0;
    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_GA2_BCAST;
    ld.shared.f32 %sc, [s_wsum +  0];
    ld.shared.f32 %o,  [s_wsum +  4]; add.f32 %sc, %sc, %o;
    ld.shared.f32 %o,  [s_wsum +  8]; add.f32 %sc, %sc, %o;
    ld.shared.f32 %o,  [s_wsum + 12]; add.f32 %sc, %sc, %o;
    fma.rn.f32 %sc, %sc, 0f3DB504F3, %rb; // * 1/sqrt(128) + rel_bias
    st.shared.f32 [s_score], %sc;
L_GA2_BCAST:
    bar.sync 0;
    ld.shared.f32 %sc, [s_score];

    // Online softmax update
    max.f32 %m_new, %m_cur, %sc;
    sub.f32 %diff, %m_cur, %m_new;
    mul.f32 %diff, %diff, 0f3FB8AA3B;
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %sc, %m_new;
    mul.f32 %diff, %diff, 0f3FB8AA3B;
    ex2.approx.f32 %w, %diff;

    cvt.u64.u32 %soff, %t; mul.lo.u64 %soff, %soff, %kv_row_bytes;
    add.u64 %addr, %vbase, %soff;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %vv, %bf;

    mul.f32 %acc, %acc, %alpha;
    fma.rn.f32 %acc, %w, %vv, %acc;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %w;
    mov.f32 %m_cur, %m_new;

    add.u32 %t, %t, 1;
    bra L_GA2_LOOP;

L_GA2_DONE:
    div.rn.f32 %acc, %acc, %l_cur;
    // Fused * sigmoid(gate)
    mul.f32 %o, %gv, 0fBFB8AA3B;
    ex2.approx.f32 %o, %o;
    add.f32 %o, %o, 1.0;
    rcp.approx.f32 %o, %o;
    mul.f32 %acc, %acc, %o;

    add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %acc;
    ret;
}

// ============================================================================
// 9. i2_router_topk8_f32
//    Exact F32 Sigmoid Top-8 Router for 128 experts with bias & route_scale:
//      score[e] = sigmoid(logits[m, e])
//      sel[e]   = score[e] + bias[e]
//      Pick top-8 by sel[e] (smaller expert ID wins ties)
//      w_k      = (score[eid_k] / (sum_j score[eid_j] + 1e-20)) * route_scale
//    Grid = (M, 1, 1), Block = (128, 1, 1)
// ============================================================================
.visible .entry i2_router_topk8_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .f32 p_route_scale
) {
    .shared .align 4 .f32 s_score[128];
    .shared .align 4 .f32 s_sel[128];
    .shared .align 4 .f32 s_wmax[4];
    .shared .align 4 .u32 s_widx[4];
    .shared .align 4 .u32 s_tope[8];
    .shared .align 4 .f32 s_topw[8];

    .reg .u64 %pl, %pb, %pe, %pw, %addr, %soff, %sptr;
    .reg .u32 %m, %tx, %warp, %lane, %mask, %k, %best_i, %o_i, %wi, %j;
    .reg .f32 %rscale, %lg, %bi, %sc, %sl, %best_v, %o_v, %wv, %sm;
    .reg .pred %p, %p2, %p3, %p4;

    ld.param.u64 %pl, [p_logits];
    ld.param.u64 %pb, [p_bias];
    ld.param.u64 %pe, [p_eids];
    ld.param.u64 %pw, [p_weights];
    ld.param.f32 %rscale, [p_route_scale];

    mov.u32 %m, %ctaid.x;
    mov.u32 %tx, %tid.x;               // expert e in 0..127
    shr.u32 %warp, %tx, 5;             // 0..3
    and.b32 %lane, %tx, 31;
    mov.u32 %mask, 0xffffffff;

    shl.b32 %j, %m, 7; add.u32 %j, %j, %tx;
    mul.wide.u32 %soff, %j, 4; add.u64 %addr, %pl, %soff;
    ld.global.nc.f32 %lg, [%addr];
    mul.wide.u32 %soff, %tx, 4; add.u64 %addr, %pb, %soff;
    ld.global.nc.f32 %bi, [%addr];

    // score = sigmoid(lg)
    mul.f32 %sc, %lg, 0fBFB8AA3B;
    ex2.approx.f32 %sc, %sc;
    add.f32 %sc, %sc, 1.0;
    rcp.approx.f32 %sc, %sc;
    add.f32 %sl, %sc, %bi;

    mov.u64 %sptr, s_score; add.u64 %sptr, %sptr, %soff; st.shared.f32 [%sptr], %sc;
    mov.u64 %sptr, s_sel;   add.u64 %sptr, %sptr, %soff; st.shared.f32 [%sptr], %sl;
    bar.sync 0;

    mov.u32 %k, 0;
L_I2R_LOOP:
    setp.ge.u32 %p, %k, 8;
    @%p bra L_I2R_WRITE;

    mov.u64 %sptr, s_sel; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %best_v, [%sptr];
    mov.u32 %best_i, %tx;

    shfl.sync.bfly.b32 %o_v, %best_v, 16, 31, %mask; shfl.sync.bfly.b32 %o_i, %best_i, 16, 31, %mask;
    setp.gt.f32 %p2, %o_v, %best_v; setp.eq.f32 %p3, %o_v, %best_v; setp.lt.u32 %p4, %o_i, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %o_v, %best_v, %p2; selp.u32 %best_i, %o_i, %best_i, %p2;

    shfl.sync.bfly.b32 %o_v, %best_v,  8, 31, %mask; shfl.sync.bfly.b32 %o_i, %best_i,  8, 31, %mask;
    setp.gt.f32 %p2, %o_v, %best_v; setp.eq.f32 %p3, %o_v, %best_v; setp.lt.u32 %p4, %o_i, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %o_v, %best_v, %p2; selp.u32 %best_i, %o_i, %best_i, %p2;

    shfl.sync.bfly.b32 %o_v, %best_v,  4, 31, %mask; shfl.sync.bfly.b32 %o_i, %best_i,  4, 31, %mask;
    setp.gt.f32 %p2, %o_v, %best_v; setp.eq.f32 %p3, %o_v, %best_v; setp.lt.u32 %p4, %o_i, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %o_v, %best_v, %p2; selp.u32 %best_i, %o_i, %best_i, %p2;

    shfl.sync.bfly.b32 %o_v, %best_v,  2, 31, %mask; shfl.sync.bfly.b32 %o_i, %best_i,  2, 31, %mask;
    setp.gt.f32 %p2, %o_v, %best_v; setp.eq.f32 %p3, %o_v, %best_v; setp.lt.u32 %p4, %o_i, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %o_v, %best_v, %p2; selp.u32 %best_i, %o_i, %best_i, %p2;

    shfl.sync.bfly.b32 %o_v, %best_v,  1, 31, %mask; shfl.sync.bfly.b32 %o_i, %best_i,  1, 31, %mask;
    setp.gt.f32 %p2, %o_v, %best_v; setp.eq.f32 %p3, %o_v, %best_v; setp.lt.u32 %p4, %o_i, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %o_v, %best_v, %p2; selp.u32 %best_i, %o_i, %best_i, %p2;

    setp.eq.u32 %p, %lane, 0;
    cvt.u64.u32 %addr, %warp; shl.b64 %addr, %addr, 2;
    mov.u64 %sptr, s_wmax; add.u64 %sptr, %sptr, %addr; @%p st.shared.f32 [%sptr], %best_v;
    mov.u64 %sptr, s_widx; add.u64 %sptr, %sptr, %addr; @%p st.shared.u32 [%sptr], %best_i;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_I2R_NEXT;
    ld.shared.f32 %best_v, [s_wmax + 0]; ld.shared.u32 %best_i, [s_widx + 0];
    mov.u32 %j, 1;
L_I2R_W4:
    setp.ge.u32 %p2, %j, 4; @%p2 bra L_I2R_PICK;
    cvt.u64.u32 %addr, %j; shl.b64 %addr, %addr, 2;
    mov.u64 %sptr, s_wmax; add.u64 %sptr, %sptr, %addr; ld.shared.f32 %wv, [%sptr];
    mov.u64 %sptr, s_widx; add.u64 %sptr, %sptr, %addr; ld.shared.u32 %wi, [%sptr];
    setp.gt.f32 %p2, %wv, %best_v; setp.eq.f32 %p3, %wv, %best_v; setp.lt.u32 %p4, %wi, %best_i; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %best_v, %wv, %best_v, %p2; selp.u32 %best_i, %wi, %best_i, %p2;
    add.u32 %j, %j, 1; bra L_I2R_W4;

L_I2R_PICK:
    cvt.u64.u32 %addr, %best_i; shl.b64 %addr, %addr, 2;
    mov.u64 %sptr, s_score; add.u64 %sptr, %sptr, %addr; ld.shared.f32 %wv, [%sptr];
    mov.u64 %sptr, s_sel;   add.u64 %sptr, %sptr, %addr; mov.f32 %o_v, 0fF149F2CA; st.shared.f32 [%sptr], %o_v;

    cvt.u64.u32 %addr, %k; shl.b64 %addr, %addr, 2;
    mov.u64 %sptr, s_tope; add.u64 %sptr, %sptr, %addr; st.shared.u32 [%sptr], %best_i;
    mov.u64 %sptr, s_topw; add.u64 %sptr, %sptr, %addr; st.shared.f32 [%sptr], %wv;

L_I2R_NEXT:
    bar.sync 0;
    add.u32 %k, %k, 1;
    bra L_I2R_LOOP;

L_I2R_WRITE:
    setp.ge.u32 %p, %tx, 8;
    @%p bra L_I2R_EXIT;
    mov.u64 %sptr, s_tope; add.u64 %sptr, %sptr, %soff; ld.shared.u32 %best_i, [%sptr];
    mov.u64 %sptr, s_topw; add.u64 %sptr, %sptr, %soff; ld.shared.f32 %wv, [%sptr];
    ld.shared.f32 %sm, [s_topw +  0];
    ld.shared.f32 %o_v,[s_topw +  4]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw +  8]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw + 12]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw + 16]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw + 20]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw + 24]; add.f32 %sm, %sm, %o_v;
    ld.shared.f32 %o_v,[s_topw + 28]; add.f32 %sm, %sm, %o_v;
    add.f32 %sm, %sm, 0f1E3CE508;       // + 1e-20f
    div.rn.f32 %wv, %wv, %sm;
    mul.f32 %wv, %wv, %rscale;

    shl.b32 %j, %m, 3; add.u32 %j, %j, %tx;
    mul.wide.u32 %addr, %j, 4;
    add.u64 %sptr, %pe, %addr; st.global.u32 [%sptr], %best_i;
    add.u64 %sptr, %pw, %addr; st.global.f32 [%sptr], %wv;
L_I2R_EXIT:
    ret;
}

// ============================================================================
// 10. i2_nvfp4_moe_direct_gu (Zero-Sync Direct Slab NVFP4 + Softcapped SwiGLU!)
//     act = (gcap * tanh(gate / gcap)) * sigmoid(gate) * (ucap * tanh(up / ucap))
//     Grid: (I/4, M*8, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry i2_nvfp4_moe_direct_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_eids,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .f32 p_gcap,
    .param .f32 p_ucap
) {
    .reg .pred %p<10>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<36>;
    .reg .b16 %he<4>;
    .reg .b32 %hwp<1>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r15;
    @%p0 bra L_I2DGU_EXIT;

    mov.u32 %r4, %ctaid.y;
    shr.u32 %r5, %r4, 3;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r6, [%rd6];

    cvt.u64.u32 %rd7, %r6; mul.lo.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd1, %rd7;
    mul.lo.u32 %r7, %r6, 3; cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f8, [%rd8];
    ld.global.nc.f32 %f9, [%rd8 + 4];

    shr.u32 %r8, %r14, 1;
    shr.u32 %r9, %r14, 4;
    mul.wide.u32 %rd9, %r3, %r8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd9;
    mul.wide.u32 %rd9, %r3, %r9;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;
    cvt.u64.u32 %rd13, %r13; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd9;

    mul.wide.u32 %rd14, %r5, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;

    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.u32 %r33, 0;
L_I2DGU_GRP:
    setp.ge.u32 %p1, %r33, %r9;
    @%p1 bra L_I2DGU_RED;

    add.u32 %r16, %r33, %r2;
    setp.lt.u32 %p7, %r16, %r9;
    mov.u32 %r17, 0; mov.u32 %r22, 0; mov.u32 %r23, 0; mov.u32 %r24, 0; mov.u32 %r25, 0;
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd16, %rd12, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    // @E4M3X1 %r17 %f2 %r18 %r19 %r20 %r21 %p2
    @!%p7 mov.f32 %f2, 0.0;

    mov.u32 %r17, 0;
    add.u64 %rd16, %rd13, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    // @E4M3X1 %r17 %f3 %r18 %r19 %r20 %r21 %p2
    @!%p7 mov.f32 %f3, 0.0;

    shl.b64 %rd16, %rd15, 3;
    add.u64 %rd17, %rd10, %rd16; @%p7 ld.global.nc.v2.u32 {%r22, %r23}, [%rd17];
    add.u64 %rd17, %rd11, %rd16; @%p7 ld.global.nc.v2.u32 {%r24, %r25}, [%rd17];

    shl.b64 %rd18, %rd15, 6; add.u64 %rd18, %rd14, %rd18;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;
    mov.u32 %r26, 0;
L_I2DGU_H:
    setp.ge.u32 %p3, %r26, 2; @%p3 bra L_I2DGU_HD;
    setp.eq.u32 %p4, %r26, 0;
    selp.u32 %r27, %r22, %r23, %p4;
    selp.u32 %r28, %r24, %r25, %p4;
    mov.f32 %f10, 0.0; mov.f32 %f11, 0.0; mov.f32 %f12, 0.0; mov.f32 %f13, 0.0;
    mov.f32 %f14, 0.0; mov.f32 %f15, 0.0; mov.f32 %f16, 0.0; mov.f32 %f17, 0.0;
    @%p7 ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];
    @%p7 ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd18 + 16];
    add.u64 %rd18, %rd18, 32;

    // @E2M1X4 %r27 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f4, %f18, %f10, %f4; fma.rn.f32 %f4, %f19, %f11, %f4; fma.rn.f32 %f4, %f20, %f12, %f4; fma.rn.f32 %f4, %f21, %f13, %f4;
    // @E2M1X4 %r28 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f5, %f18, %f10, %f5; fma.rn.f32 %f5, %f19, %f11, %f5; fma.rn.f32 %f5, %f20, %f12, %f5; fma.rn.f32 %f5, %f21, %f13, %f5;
    shr.u32 %r27, %r27, 16; shr.u32 %r28, %r28, 16;
    // @E2M1X4 %r27 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f4, %f18, %f14, %f4; fma.rn.f32 %f4, %f19, %f15, %f4; fma.rn.f32 %f4, %f20, %f16, %f4; fma.rn.f32 %f4, %f21, %f17, %f4;
    // @E2M1X4 %r28 %f18 %f19 %f20 %f21 %r29 %r30 %r31
    fma.rn.f32 %f5, %f18, %f14, %f5; fma.rn.f32 %f5, %f19, %f15, %f5; fma.rn.f32 %f5, %f20, %f16, %f5; fma.rn.f32 %f5, %f21, %f17, %f5;

    add.u32 %r26, %r26, 1; bra L_I2DGU_H;

L_I2DGU_HD:
    fma.rn.f32 %f0, %f4, %f2, %f0;
    fma.rn.f32 %f1, %f5, %f3, %f1;
    add.u32 %r33, %r33, 32;
    bra L_I2DGU_GRP;

L_I2DGU_RED:
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f21, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    setp.ne.u32 %p6, %r2, 0; @%p6 bra L_I2DGU_EXIT;

    // gate = f0 * scale2_gate, up = f1 * scale2_up
    mul.f32 %f0, %f0, %f8;
    mul.f32 %f1, %f1, %f9;
    ld.param.f32 %f26, [p_gcap];
    ld.param.f32 %f27, [p_ucap];

    // sig = sigmoid(gate)
    mul.f32 %f22, %f0, 0fBFB8AA3B; ex2.approx.f32 %f23, %f22; add.f32 %f23, %f23, 1.0; rcp.approx.f32 %f24, %f23;

    // gc = gcap * tanh(gate / gcap)
    div.rn.f32 %f28, %f0, %f26;
    abs.f32 %f29, %f28; mul.f32 %f30, %f29, 0fc038aa3b; ex2.approx.f32 %f30, %f30;
    sub.f32 %f31, 0f3f800000, %f30; add.f32 %f32, 0f3f800000, %f30; div.rn.f32 %f31, %f31, %f32;
    setp.lt.f32 %p8, %f28, 0f00000000; neg.f32 %f32, %f31; selp.f32 %f31, %f32, %f31, %p8;
    mul.f32 %f31, %f31, %f26;

    // uc = ucap * tanh(up / ucap)
    div.rn.f32 %f28, %f1, %f27;
    abs.f32 %f29, %f28; mul.f32 %f30, %f29, 0fc038aa3b; ex2.approx.f32 %f30, %f30;
    sub.f32 %f33, 0f3f800000, %f30; add.f32 %f34, 0f3f800000, %f30; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p9, %f28, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p9;
    mul.f32 %f33, %f33, %f27;

    mul.f32 %f25, %f31, %f24;
    mul.f32 %f25, %f25, %f33;
    mul.wide.u32 %rd19, %r4, %r15; cvt.u64.u32 %rd18, %r3; add.u64 %rd19, %rd19, %rd18; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.f32 [%rd19], %f25;
L_I2DGU_EXIT:
    ret;
}

// ============================================================================
// 11. i2_nvfp4_moe_grouped_tc_gu (V7.3 COALESCED BK=128 NVFP4 TC MoE Softcapped SwiGLU!)
//     Grid: (I/16, num_experts, 1), Block: (128, 1, 1) (SM89+ TC prefill!).
// ============================================================================
.visible .entry i2_nvfp4_moe_grouped_tc_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .f32 p_gcap,
    .param .f32 p_ucap
) {
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<12>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<38>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_act_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_I2MGU_EXIT;

    mul.lo.u32 %r19, %r5, 3; cvt.u64.u32 %rd7, %r19; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %f24, [%rd7 + 0];
    ld.global.nc.f32 %f25, [%rd7 + 4];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;
    shr.u32 %r9,  %r14, 1;
    shr.u32 %r8,  %r14, 4;
    shr.u32 %r19, %r14, 7;

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd8, %r35;
    mul.wide.u32 %rd9, %r7, %r9; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd12, %r12; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;
    cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd8, %r36, %r8;
    cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd7, %rd14; add.u64 %rd14, %rd14, %rd8;
    cvt.u64.u32 %rd16, %r13; add.u64 %rd16, %rd7, %rd16; add.u64 %rd16, %rd16, %rd8;

    mul.wide.u32 %rd18, %r5, %r16; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd3, %rd18;

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_I2MGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_I2MGU_EXIT;

    @!%p8 bra L_I2MGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    setp.lt.u32 %p2, %r21, %r17;
    mov.u64 %rd19, 0;
    @!%p2 bra L_I2MGU_XP_ST;
    cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r22, [%rd20];
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd19, %r22, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;
L_I2MGU_XP_ST:
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;
    st.shared.u64 [%rd20], %rd19;
L_I2MGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;
L_I2MGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_I2MGU_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;
    mov.u64 %rd21, s_xptr;
    mov.u64 %rd22, %rd29;
    mov.u32 %r25, 0;
L_I2MGU_LDX:
    ld.shared.u64 %rd19, [%rd21];
    setp.ne.u64 %p2, %rd19, 0;
    mov.f32 %f16, 0.0; mov.f32 %f17, 0.0; mov.f32 %f18, 0.0; mov.f32 %f19, 0.0;
    @!%p2 bra L_I2MGU_LDX_ST;
    add.u64 %rd23, %rd19, %rd20;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23];
L_I2MGU_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f17, %f16;
    cvt.rn.f16x2.f32 %hx1, %f19, %f18;
    st.shared.v2.b32 [%rd22], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 8;
    add.u64 %rd22, %rd22, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_I2MGU_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd13, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd15, %r25;
    add.u64 %rd20, %rd10, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_I2MGU_WS_G;
    add.u64 %rd21, %rd14, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_I2MGU_WS_G:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_I2MGU_SUB_G:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_I2MGU_SUB_G;
    bar.warp.sync 0xffffffff;

    add.u64 %rd20, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_I2MGU_WS_U;
    add.u64 %rd21, %rd16, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_I2MGU_WS_U:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_I2MGU_SUB_U:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4, %f5, %f6, %f7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f4, %f5, %f6, %f7};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_I2MGU_SUB_U;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_I2MGU_BLK;

L_I2MGU_RED:
    mov.u64 %rd24, s_gu_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;
    st.shared.v4.f32 [%rd24 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd24 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_I2MGU_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12; mul.f32 %f0, %f0, %f24;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13; mul.f32 %f1, %f1, %f24;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f24;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15; mul.f32 %f3, %f3, %f24;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12; mul.f32 %f4, %f4, %f25;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13; mul.f32 %f5, %f5, %f25;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14; mul.f32 %f6, %f6, %f25;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15; mul.f32 %f7, %f7, %f25;

    // Softcapped SwiGLU for all 4 outputs (%f0/%f4, %f1/%f5, %f2/%f6, %f3/%f7)
    ld.param.f32 %f28, [p_gcap];
    ld.param.f32 %f29, [p_ucap];

    // elem 0: (g=%f0, u=%f4)
    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27;
    div.rn.f32 %f30, %f0, %f28; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f33, 0f3f800000, %f32; add.f32 %f34, 0f3f800000, %f32; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p10, %f30, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p10; mul.f32 %f33, %f33, %f28;
    div.rn.f32 %f30, %f4, %f29; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f35, 0f3f800000, %f32; add.f32 %f36, 0f3f800000, %f32; div.rn.f32 %f35, %f35, %f36;
    setp.lt.f32 %p11, %f30, 0f00000000; neg.f32 %f36, %f35; selp.f32 %f35, %f36, %f35, %p11; mul.f32 %f35, %f35, %f29;
    mul.f32 %f0, %f33, %f27; mul.f32 %f0, %f0, %f35;

    // elem 1: (g=%f1, u=%f5)
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27;
    div.rn.f32 %f30, %f1, %f28; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f33, 0f3f800000, %f32; add.f32 %f34, 0f3f800000, %f32; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p10, %f30, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p10; mul.f32 %f33, %f33, %f28;
    div.rn.f32 %f30, %f5, %f29; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f35, 0f3f800000, %f32; add.f32 %f36, 0f3f800000, %f32; div.rn.f32 %f35, %f35, %f36;
    setp.lt.f32 %p11, %f30, 0f00000000; neg.f32 %f36, %f35; selp.f32 %f35, %f36, %f35, %p11; mul.f32 %f35, %f35, %f29;
    mul.f32 %f1, %f33, %f27; mul.f32 %f1, %f1, %f35;

    // elem 2: (g=%f2, u=%f6)
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27;
    div.rn.f32 %f30, %f2, %f28; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f33, 0f3f800000, %f32; add.f32 %f34, 0f3f800000, %f32; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p10, %f30, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p10; mul.f32 %f33, %f33, %f28;
    div.rn.f32 %f30, %f6, %f29; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f35, 0f3f800000, %f32; add.f32 %f36, 0f3f800000, %f32; div.rn.f32 %f35, %f35, %f36;
    setp.lt.f32 %p11, %f30, 0f00000000; neg.f32 %f36, %f35; selp.f32 %f35, %f36, %f35, %p11; mul.f32 %f35, %f35, %f29;
    mul.f32 %f2, %f33, %f27; mul.f32 %f2, %f2, %f35;

    // elem 3: (g=%f3, u=%f7)
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27;
    div.rn.f32 %f30, %f3, %f28; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f33, 0f3f800000, %f32; add.f32 %f34, 0f3f800000, %f32; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p10, %f30, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p10; mul.f32 %f33, %f33, %f28;
    div.rn.f32 %f30, %f7, %f29; abs.f32 %f31, %f30; mul.f32 %f32, %f31, 0fc038aa3b; ex2.approx.f32 %f32, %f32;
    sub.f32 %f35, 0f3f800000, %f32; add.f32 %f36, 0f3f800000, %f32; div.rn.f32 %f35, %f35, %f36;
    setp.lt.f32 %p11, %f30, 0f00000000; neg.f32 %f36, %f35; selp.f32 %f35, %f36, %f35, %p11; mul.f32 %f35, %f35, %f29;
    mul.f32 %f3, %f33, %f27; mul.f32 %f3, %f3, %f35;

    add.u32 %r31, %r20, %r18; add.u32 %r32, %r31, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_I2MGU_ST1;
    cvt.u64.u32 %rd26, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r33, [%rd26];
    mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f0;
    st.global.f32 [%rd27 + 32], %f2;
L_I2MGU_ST1:
    @!%p7 bra L_I2MGU_NEXT_T0;
    cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r34, [%rd26];
    mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f1;
    st.global.f32 [%rd27 + 32], %f3;

L_I2MGU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_I2MGU_T0;

L_I2MGU_EXIT:
    ret;
}

// ============================================================================
// 12. i2_mxfp8_moe_direct_gu (Native MXFP8 E4M3 + UE8M0 block-32 + Softcapped SwiGLU!)
//     act = (gcap * tanh(gate / gcap)) * sigmoid(gate) * (ucap * tanh(up / ucap))
//     Grid: ((I+3)/4, M*8, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry i2_mxfp8_moe_direct_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_act_out,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .f32 p_gcap,
    .param .f32 p_ucap
) {
    .reg .pred %p<12>;
    .reg .u32 %r<38>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<38>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r15;
    @%p0 bra L_I2MXGU_EXIT;

    mov.u32 %r4, %ctaid.y;
    shr.u32 %r5, %r4, 3;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r6, [%rd6];

    cvt.u64.u32 %rd7, %r6; mul.lo.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd1, %rd7;
    shr.u32 %r9, %r14, 5;
    mul.wide.u32 %rd9, %r3, %r14;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd9;
    mul.wide.u32 %rd9, %r3, %r9;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;
    cvt.u64.u32 %rd13, %r13; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd9;
    mul.wide.u32 %rd14, %r5, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;

    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.u32 %r33, 0;
L_I2MXGU_LOOP:
    setp.ge.u32 %p1, %r33, %r14;
    @%p1 bra L_I2MXGU_RED;

    shl.b32 %r16, %r2, 2; add.u32 %r16, %r16, %r33;
    setp.lt.u32 %p7, %r16, %r14;
    shr.u32 %r26, %r16, 5;

    mov.u32 %r17, 0; mov.u32 %r18, 0; mov.u32 %r22, 0; mov.u32 %r23, 0;
    mov.f32 %f10, 0.0; mov.f32 %f11, 0.0; mov.f32 %f12, 0.0; mov.f32 %f13, 0.0;
    cvt.u64.u32 %rd15, %r26;
    add.u64 %rd16, %rd12, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    add.u64 %rd16, %rd13, %rd15; @%p7 ld.global.nc.u8 %r18, [%rd16];
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd17, %rd10, %rd15; @%p7 ld.global.nc.u32 %r22, [%rd17];
    add.u64 %rd17, %rd11, %rd15; @%p7 ld.global.nc.u32 %r23, [%rd17];
    shl.b64 %rd18, %rd15, 2; add.u64 %rd18, %rd14, %rd18;
    @%p7 ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];

    // UE8M0 -> f32 for gate scale (%f2) and up scale (%f3)
    setp.eq.u32 %p3, %r17, 0; shl.b32 %r27, %r17, 23; selp.u32 %r27, 0x00400000, %r27, %p3; mov.b32 %f2, %r27;
    @!%p7 mov.f32 %f2, 0.0;
    setp.eq.u32 %p4, %r18, 0; shl.b32 %r28, %r18, 23; selp.u32 %r28, 0x00400000, %r28, %p4; mov.b32 %f3, %r28;
    @!%p7 mov.f32 %f3, 0.0;

    // @E4M3X4 %r22 %f18 %f19 %f20 %f21 %r29 %r30 %r31 %r32 %r34 %p2
    mul.f32 %f4, %f18, %f10; fma.rn.f32 %f4, %f19, %f11, %f4; fma.rn.f32 %f4, %f20, %f12, %f4; fma.rn.f32 %f4, %f21, %f13, %f4;
    fma.rn.f32 %f0, %f4, %f2, %f0;

    // @E4M3X4 %r23 %f18 %f19 %f20 %f21 %r29 %r30 %r31 %r32 %r34 %p2
    mul.f32 %f5, %f18, %f10; fma.rn.f32 %f5, %f19, %f11, %f5; fma.rn.f32 %f5, %f20, %f12, %f5; fma.rn.f32 %f5, %f21, %f13, %f5;
    fma.rn.f32 %f1, %f5, %f3, %f1;

    add.u32 %r33, %r33, 128;
    bra L_I2MXGU_LOOP;

L_I2MXGU_RED:
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f21, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    shfl.sync.bfly.b32 %f21, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f21;
    setp.ne.u32 %p6, %r2, 0; @%p6 bra L_I2MXGU_EXIT;

    ld.param.f32 %f26, [p_gcap];
    ld.param.f32 %f27, [p_ucap];
    // sig = sigmoid(gate)
    mul.f32 %f22, %f0, 0fBFB8AA3B; ex2.approx.f32 %f23, %f22; add.f32 %f23, %f23, 1.0; rcp.approx.f32 %f24, %f23;
    // gc = gcap * tanh(gate / gcap)
    div.rn.f32 %f28, %f0, %f26;
    abs.f32 %f29, %f28; mul.f32 %f30, %f29, 0fc038aa3b; ex2.approx.f32 %f30, %f30;
    sub.f32 %f31, 0f3f800000, %f30; add.f32 %f32, 0f3f800000, %f30; div.rn.f32 %f31, %f31, %f32;
    setp.lt.f32 %p8, %f28, 0f00000000; neg.f32 %f32, %f31; selp.f32 %f31, %f32, %f31, %p8;
    mul.f32 %f31, %f31, %f26;
    // uc = ucap * tanh(up / ucap)
    div.rn.f32 %f28, %f1, %f27;
    abs.f32 %f29, %f28; mul.f32 %f30, %f29, 0fc038aa3b; ex2.approx.f32 %f30, %f30;
    sub.f32 %f33, 0f3f800000, %f30; add.f32 %f34, 0f3f800000, %f30; div.rn.f32 %f33, %f33, %f34;
    setp.lt.f32 %p9, %f28, 0f00000000; neg.f32 %f34, %f33; selp.f32 %f33, %f34, %f33, %p9;
    mul.f32 %f33, %f33, %f27;

    mul.f32 %f25, %f31, %f24;
    mul.f32 %f25, %f25, %f33;
    mul.wide.u32 %rd19, %r4, %r15; cvt.u64.u32 %rd18, %r3; add.u64 %rd19, %rd19, %rd18; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.f32 [%rd19], %f25;
L_I2MXGU_EXIT:
    ret;
}

// ============================================================================
// 13. i2_mxfp8_moe_direct_down (Zero-Atomic Fixed-Order MXFP8 Down + Top-8 Reduce!)
//     Grid: ((H+3)/4, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry i2_mxfp8_moe_direct_down(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_wts,
    .param .u64 p_y,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I
) {
    .reg .pred %p<10>;
    .reg .u32 %r<38>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<28>;
    .reg .b16 %he<6>;
    .reg .b32 %hwp<2>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_wts];
    ld.param.u64 %rd4, [p_y];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 2; add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r14;
    @%p0 bra L_I2MXDN_EXIT;

    mov.u32 %r4, %ctaid.y;
    shr.u32 %r9, %r15, 5;
    mul.wide.u32 %rd8, %r3, %r15;
    mul.wide.u32 %rd9, %r3, %r9;

    mov.f32 %f0, 0.0;
    mov.u32 %r24, 0;
L_I2MXDN_K:
    setp.ge.u32 %p1, %r24, 8;
    @%p1 bra L_I2MXDN_STORE;

    shl.b32 %r25, %r4, 3; add.u32 %r25, %r25, %r24;
    cvt.u64.u32 %rd6, %r25; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd16, %rd2, %rd6; ld.global.nc.u32 %r6, [%rd16];
    add.u64 %rd16, %rd3, %rd6; ld.global.nc.f32 %f8, [%rd16];

    cvt.u64.u32 %rd7, %r6; mul.lo.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd1, %rd7;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd8;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;
    mul.wide.u32 %rd14, %r25, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd0, %rd14;

    mov.f32 %f1, 0.0;
    mov.u32 %r33, 0;
L_I2MXDN_INNER:
    setp.ge.u32 %p5, %r33, %r15;
    @%p5 bra L_I2MXDN_RED;

    shl.b32 %r16, %r2, 2; add.u32 %r16, %r16, %r33;
    setp.lt.u32 %p7, %r16, %r15;
    shr.u32 %r26, %r16, 5;

    mov.u32 %r17, 0; mov.u32 %r22, 0;
    mov.f32 %f10, 0.0; mov.f32 %f11, 0.0; mov.f32 %f12, 0.0; mov.f32 %f13, 0.0;
    cvt.u64.u32 %rd15, %r26;
    add.u64 %rd16, %rd12, %rd15; @%p7 ld.global.nc.u8 %r17, [%rd16];
    cvt.u64.u32 %rd15, %r16;
    add.u64 %rd17, %rd10, %rd15; @%p7 ld.global.nc.u32 %r22, [%rd17];
    shl.b64 %rd18, %rd15, 2; add.u64 %rd18, %rd14, %rd18;
    @%p7 ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd18];

    setp.eq.u32 %p3, %r17, 0; shl.b32 %r27, %r17, 23; selp.u32 %r27, 0x00400000, %r27, %p3; mov.b32 %f2, %r27;
    @!%p7 mov.f32 %f2, 0.0;

    // @E4M3X4 %r22 %f18 %f19 %f20 %f21 %r29 %r30 %r31 %r32 %r34 %p2
    mul.f32 %f4, %f18, %f10; fma.rn.f32 %f4, %f19, %f11, %f4; fma.rn.f32 %f4, %f20, %f12, %f4; fma.rn.f32 %f4, %f21, %f13, %f4;
    fma.rn.f32 %f1, %f4, %f2, %f1;

    add.u32 %r33, %r33, 128;
    bra L_I2MXDN_INNER;

L_I2MXDN_RED:
    shfl.sync.bfly.b32 %f20, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f20;
    fma.rn.f32 %f0, %f1, %f8, %f0;

    add.u32 %r24, %r24, 1;
    bra L_I2MXDN_K;

L_I2MXDN_STORE:
    setp.ne.u32 %p6, %r2, 0; @%p6 bra L_I2MXDN_EXIT;
    mul.wide.u32 %rd19, %r4, %r14; cvt.u64.u32 %rd18, %r3; add.u64 %rd19, %rd19, %rd18; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd4, %rd19;
    st.global.f32 [%rd19], %f0;
L_I2MXDN_EXIT:
    ret;
}
"#;
