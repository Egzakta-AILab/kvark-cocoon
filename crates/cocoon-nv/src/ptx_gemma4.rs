//! Hand-crafted strictly-ASCII PTX 8.0 kernels for Google Gemma 4 (`Gemma-4-31B-IT` Dense GQA + Sliding Window).
//!
//! All reductions are zero-atomic and fixed-order so continuous batching (`B=1..=8`) is 100% bit-exact (`0.0%` drift).

pub const PTX_GEMMA4: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// 1. Direct Gemma4 RMSNorm: y[m, i] = x[m, i] * rsqrt(mean(x[m]^2) + eps) * bf16(w[i])
//    Grid = (M, 1, 1), Block = (256, 1, 1)
.visible .entry g4_rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u32 p_h,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %px, %pw, %py, %row_off, %addr, %sptr, %soff;
    .reg .u32 %tx, %bid, %h, %i, %lane, %warp, %mask, %bf;
    .reg .f32 %eps, %ss, %v, %o, %inv, %wf, %hf;
    .reg .u16 %w16;
    .reg .pred %p;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %pw, [p_w];
    ld.param.u64 %py, [p_y];
    ld.param.u32 %h, [p_h];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %tx, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mul.wide.u32 %row_off, %bid, %h;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %px, %px, %row_off;
    add.u64 %py, %py, %row_off;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tx;
L_RMS_SUM:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RMS_SUM_DONE;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra L_RMS_SUM;
L_RMS_SUM_DONE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, %mask;  add.f32 %ss, %ss, %o;

    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, smem;
    cvt.u64.u32 %soff, %warp;
    shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_RMS_BCAST;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 16]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 20]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 24]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 28]; add.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %h;
    div.rn.f32 %ss, %ss, %hf;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;
    st.shared.f32 [smem + 0], %inv;
L_RMS_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [smem + 0];

    mov.u32 %i, %tx;
L_RMS_OUT:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RMS_EXIT;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    mul.wide.u32 %addr, %i, 2;
    add.u64 %addr, %pw, %addr;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf, %w16;
    shl.b32 %bf, %bf, 16;
    mov.b32 %wf, %bf;
    mul.f32 %v, %v, %inv;
    mul.f32 %v, %v, %wf;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %py, %addr;
    st.global.f32 [%addr], %v;
    add.u32 %i, %i, 256;
    bra L_RMS_OUT;
L_RMS_EXIT:
    ret;
}

// 2. Fused Post-Norm + Residual Add + Layer Scalar:
//    res[m, i] = (res[m, i] + rmsnorm(x[m], w)[i]) * layer_scalar
//    Grid = (M, 1, 1), Block = (256, 1, 1)
.visible .entry g4_rmsnorm_res_add_scale_f32(
    .param .u64 p_res,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_h,
    .param .f32 p_eps,
    .param .f32 p_scalar
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pres, %px, %pw, %row_off, %addr, %sptr, %soff;
    .reg .u32 %tx, %bid, %h, %i, %lane, %warp, %mask, %bf;
    .reg .f32 %eps, %sc, %ss, %v, %r, %o, %inv, %wf, %hf;
    .reg .u16 %w16;
    .reg .pred %p;

    ld.param.u64 %pres, [p_res];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pw, [p_w];
    ld.param.u32 %h, [p_h];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %sc, [p_scalar];

    mov.u32 %tx, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mul.wide.u32 %row_off, %bid, %h;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %pres, %pres, %row_off;
    add.u64 %px, %px, %row_off;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tx;
L_RA_SUM:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RA_SUM_DONE;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra L_RA_SUM;
L_RA_SUM_DONE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, %mask;  add.f32 %ss, %ss, %o;

    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, smem;
    cvt.u64.u32 %soff, %warp;
    shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_RA_BCAST;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 16]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 20]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 24]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 28]; add.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %h;
    div.rn.f32 %ss, %ss, %hf;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;
    st.shared.f32 [smem + 0], %inv;
L_RA_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [smem + 0];

    mov.u32 %i, %tx;
L_RA_OUT:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RA_EXIT;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    mul.wide.u32 %addr, %i, 2;
    add.u64 %addr, %pw, %addr;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf, %w16;
    shl.b32 %bf, %bf, 16;
    mov.b32 %wf, %bf;
    mul.f32 %v, %v, %inv;
    mul.f32 %v, %v, %wf;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %pres, %addr;
    ld.global.f32 %r, [%addr];
    add.f32 %r, %r, %v;
    mul.f32 %r, %r, %sc;
    st.global.f32 [%addr], %r;
    add.u32 %i, %i, 256;
    bra L_RA_OUT;
L_RA_EXIT:
    ret;
}

// 3. Exact gelu_pytorch_tanh(gate) * up
//    Grid = ((N + 255) / 256, 1, 1), Block = (256, 1, 1)
.visible .entry g4_geglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
) {
    .reg .u64 %pg, %pu, %po, %off;
    .reg .u32 %idx, %n, %bid, %tx;
    .reg .f32 %g, %u, %g3, %z, %az, %e, %num, %den, %t, %nt, %res;
    .reg .pred %p, %pneg;

    ld.param.u64 %pg, [p_gate];
    ld.param.u64 %pu, [p_up];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %n, [p_n];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %bid, 256, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_GEGLU_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %pg, %pg, %off;
    add.u64 %pu, %pu, %off;
    add.u64 %po, %po, %off;
    ld.global.f32 %g, [%pg];
    ld.global.f32 %u, [%pu];

    // z = 0.7978845608 * (g + 0.044715 * g^3)
    mul.f32 %g3, %g, %g;
    mul.f32 %g3, %g3, %g;
    fma.rn.f32 %z, 0f3d372713, %g3, %g;      // 0.044715f
    mul.f32 %z, %z, 0f3f4c422a;              // 0.7978845608f

    // Stable tanh(z): sign(z) * (1 - exp(-2|z|)) / (1 + exp(-2|z|))
    abs.f32 %az, %z;
    mul.f32 %e, %az, 0fc038aa3b;             // -2.0 * log2(e) = -2.8853900818f
    ex2.approx.f32 %e, %e;
    sub.f32 %num, 0f3f800000, %e;
    add.f32 %den, 0f3f800000, %e;
    div.rn.f32 %t, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %t;
    selp.f32 %t, %nt, %t, %pneg;

    add.f32 %t, %t, 0f3f800000;
    mul.f32 %res, %g, 0f3f000000;
    mul.f32 %res, %res, %t;
    mul.f32 %res, %res, %u;
    st.global.f32 [%po], %res;
L_GEGLU_EXIT:
    ret;
}

// 4. Final logit softcapping: x[i] = cap * tanh(x[i] / cap)
//    Grid = ((N + 255) / 256, 1, 1), Block = (256, 1, 1)
.visible .entry g4_softcap_f32(
    .param .u64 p_x,
    .param .f32 p_cap,
    .param .u32 p_n
) {
    .reg .u64 %px, %off;
    .reg .u32 %idx, %n, %bid, %tx;
    .reg .f32 %cap, %v, %z, %az, %e, %num, %den, %t, %nt;
    .reg .pred %p, %pneg;

    ld.param.u64 %px, [p_x];
    ld.param.f32 %cap, [p_cap];
    ld.param.u32 %n, [p_n];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %bid, 256, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_SC_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %px, %px, %off;
    ld.global.f32 %v, [%px];
    div.rn.f32 %z, %v, %cap;
    abs.f32 %az, %z;
    mul.f32 %e, %az, 0fc038aa3b;
    ex2.approx.f32 %e, %e;
    sub.f32 %num, 0f3f800000, %e;
    add.f32 %den, 0f3f800000, %e;
    div.rn.f32 %t, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %t;
    selp.f32 %t, %nt, %t, %pneg;
    mul.f32 %t, %t, %cap;
    st.global.f32 [%px], %t;
L_SC_EXIT:
    ret;
}

// 5. Unified Gemma4 Q/K/V Prep + Proportional Split-Half RoPE + Parameter-Free V-Norm + BF16 KV Store
//    Supports head_dim=256 (half_d=128) AND head_dim=512 (half_d=256), sliding & full (attention_k_eq_v),
//    and both single-sequence (is_batched=0) and continuous batching (is_batched=1)!
//    Grid = (nq + 2*nkv, M, 1), Block = (256, 1, 1)
.visible .entry g4_qkv_prep_f32(
    .param .u64 p_q_in,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_meta,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_rot_half,
    .param .f32 p_eps,
    .param .u64 p_kv_stride,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pqin, %pkin, %pvin, %pqn, %pkn, %pcos, %psin, %pqout, %pkc, %pvc, %pmeta, %kv_stride;
    .reg .u64 %src_base, %dst_base, %norm_base, %off, %addr, %slot_off, %sptr, %soff;
    .reg .u32 %tx, %blk, %m, %nq, %nkv, %hd, %half_d, %rot_h, %batched, %sid, %pos, %hidx, %kind;
    .reg .u32 %lane, %warp, %mask, %bf0, %bf1, %u0, %u1, %lsb, %tot_q, %tot_kv, %j1, %ridx;
    .reg .f32 %eps, %v0, %v1, %ss, %o, %inv, %hf, %w0, %w1, %c, %s, %r0, %r1;
    .reg .u16 %w16, %b0, %b1;
    .reg .pred %p, %p_act, %p_rot, %p_isq, %p_isk, %p_bat;

    ld.param.u64 %pqin, [p_q_in];
    ld.param.u64 %pkin, [p_k_in];
    ld.param.u64 %pvin, [p_v_in];
    ld.param.u64 %pqn, [p_qn];
    ld.param.u64 %pkn, [p_kn];
    ld.param.u64 %pcos, [p_cos];
    ld.param.u64 %psin, [p_sin];
    ld.param.u64 %pqout, [p_q_out];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %rot_h, [p_rot_half];
    ld.param.f32 %eps, [p_eps];
    ld.param.u64 %kv_stride, [p_kv_stride];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    shr.b32 %half_d, %hd, 1;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_QP_BAT;
    mov.u32 %sid, 0;
    ld.global.u32 %pos, [%pmeta];
    add.u32 %pos, %pos, %m;
    bra L_QP_META_DONE;
L_QP_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %pmeta, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %addr, 32;
    ld.global.u32 %pos, [%addr];
L_QP_META_DONE:

    // Classify block: kind=0 (Q), kind=1 (K), kind=2 (V)
    setp.lt.u32 %p_isq, %blk, %nq;
    @%p_isq bra L_QP_IS_Q;
    sub.u32 %hidx, %blk, %nq;
    setp.lt.u32 %p_isk, %hidx, %nkv;
    @%p_isk bra L_QP_IS_K;
    // V block
    mov.u32 %kind, 2;
    sub.u32 %hidx, %hidx, %nkv;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %m, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pvin, %off;
    mov.u64 %norm_base, 0;
    bra L_QP_LOAD;

L_QP_IS_Q:
    mov.u32 %kind, 0;
    mov.u32 %hidx, %blk;
    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pqin, %off;
    add.u64 %dst_base, %pqout, %off;
    mov.u64 %norm_base, %pqn;
    bra L_QP_LOAD;

L_QP_IS_K:
    mov.u32 %kind, 1;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %m, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pkin, %off;
    mov.u64 %norm_base, %pkn;

L_QP_LOAD:
    setp.lt.u32 %p_act, %tx, %half_d;
    mov.f32 %v0, 0f00000000;
    mov.f32 %v1, 0f00000000;
    mov.f32 %ss, 0f00000000;
    @!%p_act bra L_QP_REDUCE;
    add.u32 %j1, %tx, %half_d;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v0, [%addr];
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v1, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss;
    fma.rn.f32 %ss, %v1, %v1, %ss;

L_QP_REDUCE:
    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, %mask;  add.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, %mask;  add.f32 %ss, %ss, %o;

    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    setp.eq.u32 %p, %lane, 0;
    mov.u64 %sptr, smem;
    cvt.u64.u32 %soff, %warp;
    shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_QP_BCAST;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 16]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 20]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 24]; add.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 28]; add.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %hd;
    div.rn.f32 %ss, %ss, %hf;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %inv, %ss;
    st.shared.f32 [smem + 0], %inv;
L_QP_BCAST:
    bar.sync 0;
    @!%p_act bra L_QP_EXIT;
    ld.shared.f32 %inv, [smem + 0];
    mul.f32 %v0, %v0, %inv;
    mul.f32 %v1, %v1, %inv;

    // V block: parameter-free v_norm -> BF16 store to v_cache
    setp.eq.u32 %p, %kind, 2;
    @%p bra L_QP_STORE_V;

    // Q or K: multiply by BF16 norm weight
    mul.wide.u32 %off, %tx, 2;
    add.u64 %addr, %norm_base, %off;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf0, %w16; shl.b32 %bf0, %bf0, 16; mov.b32 %w0, %bf0;
    mul.wide.u32 %off, %j1, 2;
    add.u64 %addr, %norm_base, %off;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf1, %w16; shl.b32 %bf1, %bf1, 16; mov.b32 %w1, %bf1;
    mul.f32 %v0, %v0, %w0;
    mul.f32 %v1, %v1, %w1;

    // Proportional split-half RoPE for j < rot_half (j >= rot_half stays identity!)
    setp.lt.u32 %p_rot, %tx, %rot_h;
    @!%p_rot bra L_QP_ROPE_DONE;
    mul.lo.u32 %ridx, %pos, %rot_h;
    add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pcos, %off;
    ld.global.f32 %c, [%addr];
    add.u64 %addr, %psin, %off;
    ld.global.f32 %s, [%addr];
    mul.f32 %r0, %v0, %c;
    neg.f32 %o, %s;
    fma.rn.f32 %r0, %v1, %o, %r0;
    mul.f32 %r1, %v1, %c;
    fma.rn.f32 %r1, %v0, %s, %r1;
    mov.f32 %v0, %r0;
    mov.f32 %v1, %r1;
L_QP_ROPE_DONE:

    setp.eq.u32 %p, %kind, 0;
    @!%p bra L_QP_STORE_K;
    // Store Q F32
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %dst_base, %off;
    st.global.f32 [%addr], %v0;
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %dst_base, %off;
    st.global.f32 [%addr], %v1;
    ret;

L_QP_STORE_K:
    // Store K BF16 into k_cache[sid, pos, hidx, :]
    cvt.u64.u32 %slot_off, %sid;
    mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    add.u64 %dst_base, %pkc, %slot_off;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %pos, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 2;
    add.u64 %dst_base, %dst_base, %off;
    bra L_QP_STORE_BF16;

L_QP_STORE_V:
    cvt.u64.u32 %slot_off, %sid;
    mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    add.u64 %dst_base, %pvc, %slot_off;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %pos, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 2;
    add.u64 %dst_base, %dst_base, %off;

L_QP_STORE_BF16:
    mov.b32 %u0, %v0;
    shr.b32 %lsb, %u0, 16; and.b32 %lsb, %lsb, 1;
    add.u32 %u0, %u0, 32767; add.u32 %u0, %u0, %lsb; shr.b32 %u0, %u0, 16;
    cvt.u16.u32 %b0, %u0;
    mov.b32 %u1, %v1;
    shr.b32 %lsb, %u1, 16; and.b32 %lsb, %lsb, 1;
    add.u32 %u1, %u1, 32767; add.u32 %u1, %u1, %lsb; shr.b32 %u1, %u1, 16;
    cvt.u16.u32 %b1, %u1;
    mul.wide.u32 %off, %tx, 2;
    add.u64 %addr, %dst_base, %off;
    st.global.u16 [%addr], %b0;
    mul.wide.u32 %off, %j1, 2;
    add.u64 %addr, %dst_base, %off;
    st.global.u16 [%addr], %b1;
L_QP_EXIT:
    ret;
}

// 6. Zero-Atomic Fixed-Order Gemma4 GQA Attention (scaling = 1.0, sliding window or full, head_dim = 256 or 512)
//    Supports both single-sequence (is_batched=0) and continuous batching (is_batched=1) with 0.0% drift!
//    Grid = (nq, M, 1), Block = (256, 1, 1)
.visible .entry g4_gqa_attn_f32(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_out,
    .param .u64 p_meta,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_window,
    .param .u64 p_kv_stride,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pq, %pkc, %pvc, %pout, %pmeta, %kv_stride, %slot_off, %kbase, %vbase, %qbase, %obase, %off, %addr, %t_bytes, %sptr, %soff;
    .reg .u32 %tx, %hq, %m, %nq, %nkv, %hd, %win, %batched, %sid, %pos, %grp, %hkv, %t, %t_end, %t_start;
    .reg .u32 %lane, %warp, %mask, %bf, %tot_q, %tot_kv, %ridx, %kv_row_bytes;
    .reg .f32 %q0, %q1, %k0, %k1, %v0, %v1, %acc0, %acc1, %dot, %o, %m_cur, %l_cur, %m_new, %alpha, %w, %diff, %inv_l;
    .reg .u16 %u16;
    .reg .pred %p, %p_bat, %p_d512, %p_win;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pkc, [p_k_cache];
    ld.param.u64 %pvc, [p_v_cache];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %win, [p_window];
    ld.param.u64 %kv_stride, [p_kv_stride];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_GA_BAT;
    mov.u32 %sid, 0;
    ld.global.u32 %pos, [%pmeta];
    add.u32 %pos, %pos, %m;
    bra L_GA_META_DONE;
L_GA_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %pmeta, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %addr, 32;
    ld.global.u32 %pos, [%addr];
L_GA_META_DONE:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    // Q & Out row pointers: [m, hq, hd]
    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hq, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %qbase, %pq, %off;
    add.u64 %obase, %pout, %off;

    setp.eq.u32 %p_d512, %hd, 512;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %qbase, %off;
    ld.global.f32 %q0, [%addr];
    mov.f32 %q1, 0f00000000;
    @%p_d512 add.u64 %addr, %addr, 1024;
    @%p_d512 ld.global.f32 %q1, [%addr];

    // KV slot + head base pointers: [sid, 0, hkv, tx]
    cvt.u64.u32 %slot_off, %sid;
    mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %kv_row_bytes, %tot_kv, 2;
    mul.lo.u32 %ridx, %hkv, %hd;
    add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 2;
    add.u64 %kbase, %pkc, %slot_off;
    add.u64 %kbase, %kbase, %off;
    add.u64 %vbase, %pvc, %slot_off;
    add.u64 %vbase, %vbase, %off;

    // Causal + Sliding window range [t_start, t_end)
    add.u32 %t_end, %pos, 1;
    mov.u32 %t_start, 0;
    setp.gt.u32 %p_win, %win, 0;
    @!%p_win bra L_GA_NO_WIN;
    setp.gt.u32 %p, %t_end, %win;
    @%p sub.u32 %t_start, %t_end, %win;
L_GA_NO_WIN:

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.f32 %m_cur, 0ff149f2ca; // -1e30f
    mov.f32 %l_cur, 0f00000000;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    mov.u64 %sptr, smem;
    cvt.u64.u32 %soff, %warp;
    shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;

    mov.u32 %t, %t_start;
L_GA_LOOP:
    setp.ge.u32 %p, %t, %t_end;
    @%p bra L_GA_DONE;

    mul.wide.u32 %t_bytes, %t, %kv_row_bytes;
    add.u64 %addr, %kbase, %t_bytes;
    ld.global.u16 %u16, [%addr];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %k0, %bf;
    mul.f32 %dot, %q0, %k0;
    @%p_d512 add.u64 %addr, %addr, 512;
    @%p_d512 ld.global.u16 %u16, [%addr];
    @%p_d512 cvt.u32.u16 %bf, %u16;
    @%p_d512 shl.b32 %bf, %bf, 16;
    @%p_d512 mov.b32 %k1, %bf;
    @%p_d512 fma.rn.f32 %dot, %q1, %k1, %dot;

    shfl.sync.bfly.b32 %o, %dot, 16, 31, %mask; add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8, 31, %mask;  add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %mask;  add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %mask;  add.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %mask;  add.f32 %dot, %dot, %o;

    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_GA_BCAST_DOT;
    ld.shared.f32 %dot, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 8];  add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 12]; add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 16]; add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 20]; add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 24]; add.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 28]; add.f32 %dot, %dot, %o;
    st.shared.f32 [smem + 0], %dot;
L_GA_BCAST_DOT:
    bar.sync 0;
    ld.shared.f32 %dot, [smem + 0];

    // Online softmax (scaling = 1.0 in Gemma4!)
    max.f32 %m_new, %m_cur, %dot;
    sub.f32 %diff, %m_cur, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b; // log2(e)
    ex2.approx.f32 %alpha, %diff;
    sub.f32 %diff, %dot, %m_new;
    mul.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %w, %diff;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %w;
    mov.f32 %m_cur, %m_new;

    // Load V BF16 & update acc0/acc1
    add.u64 %addr, %vbase, %t_bytes;
    ld.global.u16 %u16, [%addr];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %v0, %bf;
    mul.f32 %acc0, %acc0, %alpha;
    fma.rn.f32 %acc0, %w, %v0, %acc0;
    @%p_d512 add.u64 %addr, %addr, 512;
    @%p_d512 ld.global.u16 %u16, [%addr];
    @%p_d512 cvt.u32.u16 %bf, %u16;
    @%p_d512 shl.b32 %bf, %bf, 16;
    @%p_d512 mov.b32 %v1, %bf;
    @%p_d512 mul.f32 %acc1, %acc1, %alpha;
    @%p_d512 fma.rn.f32 %acc1, %w, %v1, %acc1;

    add.u32 %t, %t, 1;
    bra L_GA_LOOP;

L_GA_DONE:
    div.rn.f32 %inv_l, 0f3f800000, %l_cur;
    mul.f32 %acc0, %acc0, %inv_l;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %obase, %off;
    st.global.f32 [%addr], %acc0;
    @%p_d512 mul.f32 %acc1, %acc1, %inv_l;
    @%p_d512 add.u64 %addr, %addr, 1024;
    @%p_d512 st.global.f32 [%addr], %acc1;
    ret;
}
"#;
