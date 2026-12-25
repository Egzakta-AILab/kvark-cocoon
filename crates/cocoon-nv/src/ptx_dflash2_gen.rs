//! Dynamic-Dimension PTX 8.0 Kernels for General `DFlash2DraftModel` Architectures
//! (`ptx_dflash2_gen.rs`, Work Order #3 Amendment 2 S1 / Amendment 9 Arena B).
//!
//! Kept in its own static module so frozen `ptx_dflash2.rs` (Qwen4 `H=2048, 16Q/2KV`)
//! retains its exact SHA-256 hash across all committed evidence JSONs (Rule 5).
//! Supports arbitrary `hidden_size` (`H=5120` for `z-lab/Qwen3.8-27B-DFlash2`, etc.),
//! arbitrary `(n_q_heads, n_kv_heads)` with `head_dim = 128` (`32Q/8KV`, `q_dim = 4096`),
//! and both causal (`is_causal=1`) and non-causal block diffusion (`is_causal=0`).
//! Pure ASCII, `sm_80+`, zero cross-row atomics, 0-ULP batch/stream-independent.

pub const PTX_DFLASH2_GEN: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 1a. dflash2_gen_pack_tap_f32_to_bf16
// Packs `src` F32 [m, h] into `dst` BF16 [m, n_taps * h] at `tap_idx * h`.
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_pack_tap_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_m,
    .param .u32 p_tap_idx,
    .param .u32 p_h,
    .param .u32 p_n_taps
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d, %didx64;
    .reg .u32 %r_cta, %r_tid, %idx, %m, %tap, %h, %nt, %tot, %row, %col, %t1;
    .reg .f32 %val;
    .reg .b16 %bf;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %m, [p_m];
    ld.param.u32 %tap, [p_tap_idx];
    ld.param.u32 %h, [p_h];
    ld.param.u32 %nt, [p_n_taps];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    mul.lo.u32 %tot, %m, %h;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GPTF_END;

    div.u32 %row, %idx, %h;
    rem.u32 %col, %idx, %h;
    mul.wide.u32 %off_s, %idx, 4;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.f32 %val, [%addr_s];
    cvt.rn.bf16.f32 %bf, %val;

    mad.lo.u32 %t1, %row, %nt, %tap;
    mul.wide.u32 %didx64, %t1, %h;
    cvt.u64.u32 %off_d, %col;
    add.u64 %didx64, %didx64, %off_d;
    shl.b64 %off_d, %didx64, 1;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.u16 [%addr_d], %bf;

L_GPTF_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1b. dflash2_gen_pack_tap_bf16
// Packs `src` BF16 [m, h] into `dst` BF16 [m, n_taps * h] at `tap_idx * h`.
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_pack_tap_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_m,
    .param .u32 p_tap_idx,
    .param .u32 p_h,
    .param .u32 p_n_taps
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d, %didx64;
    .reg .u32 %r_cta, %r_tid, %idx, %m, %tap, %h, %nt, %tot, %row, %col, %t1;
    .reg .u16 %bf;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %m, [p_m];
    ld.param.u32 %tap, [p_tap_idx];
    ld.param.u32 %h, [p_h];
    ld.param.u32 %nt, [p_n_taps];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    mul.lo.u32 %tot, %m, %h;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GPTB_END;

    div.u32 %row, %idx, %h;
    rem.u32 %col, %idx, %h;
    mul.wide.u32 %off_s, %idx, 2;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.u16 %bf, [%addr_s];

    mad.lo.u32 %t1, %row, %nt, %tap;
    mul.wide.u32 %didx64, %t1, %h;
    cvt.u64.u32 %off_d, %col;
    add.u64 %didx64, %didx64, %off_d;
    shl.b64 %off_d, %didx64, 1;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.u16 [%addr_d], %bf;

L_GPTB_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1c. dflash2_gen_embed_block_f32
// Gathers [anchor, MASK*(bs-1)] from BF16 [vocab, h] into F32 [B*bs, h].
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_embed_block_f32(
    .param .u64 p_embed_bf16,
    .param .u64 p_anchor_ids,
    .param .u64 p_out_f32,
    .param .u32 p_b,
    .param .u32 p_block_size,
    .param .u32 p_mask_tok,
    .param .u32 p_vocab,
    .param .u32 p_h
) {
    .reg .u64 %r_emb, %r_anc, %r_out, %off, %addr, %col64;
    .reg .u32 %r_cta, %r_tid, %idx, %b_cnt, %bs, %mask_tok, %vocab, %h, %tot_rows, %tot;
    .reg .u32 %row, %col, %stream, %pib, %tok, %u32v;
    .reg .u16 %u16v;
    .reg .f32 %fval;
    .reg .pred %p_oob, %p_anc, %p_clip;

    ld.param.u64 %r_emb, [p_embed_bf16];
    ld.param.u64 %r_anc, [p_anchor_ids];
    ld.param.u64 %r_out, [p_out_f32];
    ld.param.u32 %b_cnt, [p_b];
    ld.param.u32 %bs, [p_block_size];
    ld.param.u32 %mask_tok, [p_mask_tok];
    ld.param.u32 %vocab, [p_vocab];
    ld.param.u32 %h, [p_h];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    mul.lo.u32 %tot_rows, %b_cnt, %bs;
    mul.lo.u32 %tot, %tot_rows, %h;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GEMB_END;

    div.u32 %row, %idx, %h;
    rem.u32 %col, %idx, %h;
    div.u32 %stream, %row, %bs;
    rem.u32 %pib, %row, %bs;
    setp.eq.u32 %p_anc, %pib, 0;
    mov.u32 %tok, %mask_tok;
    @%p_anc bra L_GEMB_ANC;
    bra L_GEMB_GATH;

L_GEMB_ANC:
    mul.wide.u32 %off, %stream, 4;
    add.u64 %addr, %r_anc, %off;
    ld.global.u32 %tok, [%addr];

L_GEMB_GATH:
    setp.ge.u32 %p_clip, %tok, %vocab;
    @%p_clip mov.u32 %tok, 0;
    mul.wide.u32 %off, %tok, %h;
    cvt.u64.u32 %col64, %col;
    add.u64 %off, %off, %col64;
    shl.b64 %off, %off, 1;
    add.u64 %addr, %r_emb, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %fval, %u32v;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_out, %off;
    st.global.f32 [%addr], %fval;

L_GEMB_END:
    ret;
}

// -----------------------------------------------------------------------------
// 2. dflash2_gen_grouped_conv_f32
// Intra-block causal grouped conv (taps=2, group_size=16, arbitrary H divisible by 16).
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_grouped_conv_f32(
    .param .u64 p_x,
    .param .u64 p_delta,
    .param .u64 p_base_bf16,
    .param .u64 p_out,
    .param .u32 p_num_rows,
    .param .u32 p_branch,
    .param .u32 p_block_size,
    .param .u32 p_round_bf16,
    .param .u32 p_h
) {
    .reg .u64 %r_x, %r_d, %r_b, %r_o, %off, %addr;
    .reg .u32 %r_cta, %r_tid, %idx, %nrows, %branch, %bs, %rbf, %h, %ng, %tot;
    .reg .u32 %row, %col, %grp, %pib, %dbase, %bbase, %didx, %bidx, %pidx, %u32v, %t1;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %x0, %x1, %b0, %b1, %d0, %d1, %c0, %c1, %acc;
    .reg .pred %p_oob, %p_tap1, %p_rbf;

    ld.param.u64 %r_x, [p_x];
    ld.param.u64 %r_d, [p_delta];
    ld.param.u64 %r_b, [p_base_bf16];
    ld.param.u64 %r_o, [p_out];
    ld.param.u32 %nrows, [p_num_rows];
    ld.param.u32 %branch, [p_branch];
    ld.param.u32 %bs, [p_block_size];
    ld.param.u32 %rbf, [p_round_bf16];
    ld.param.u32 %h, [p_h];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    mul.lo.u32 %tot, %nrows, %h;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GGC_END;

    div.u32 %row, %idx, %h;
    rem.u32 %col, %idx, %h;
    shr.u32 %grp, %col, 4;
    shr.u32 %ng, %h, 4;
    rem.u32 %pib, %row, %bs;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_x, %off;
    ld.global.f32 %x0, [%addr];

    shl.b32 %t1, %branch, 1;
    mul.lo.u32 %bbase, %t1, %h;
    add.u32 %bidx, %bbase, %col;
    mul.wide.u32 %off, %bidx, 2;
    add.u64 %addr, %r_b, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %b0, %u32v;

    shl.b32 %t1, %ng, 2;
    mul.lo.u32 %dbase, %row, %t1;
    shl.b32 %t1, %ng, 1;
    mad.lo.u32 %dbase, %branch, %t1, %dbase;
    add.u32 %didx, %dbase, %grp;
    mul.wide.u32 %off, %didx, 4;
    add.u64 %addr, %r_d, %off;
    ld.global.f32 %d0, [%addr];

    add.rn.f32 %c0, %b0, %d0;
    mul.rn.f32 %acc, %c0, %x0;

    setp.ge.u32 %p_tap1, %pib, 1;
    @!%p_tap1 bra L_GGC_STORE;

    sub.u32 %pidx, %idx, %h;
    mul.wide.u32 %off, %pidx, 4;
    add.u64 %addr, %r_x, %off;
    ld.global.f32 %x1, [%addr];

    add.u32 %bidx, %bbase, %h;
    add.u32 %bidx, %bidx, %col;
    mul.wide.u32 %off, %bidx, 2;
    add.u64 %addr, %r_b, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %b1, %u32v;

    add.u32 %didx, %dbase, %ng;
    add.u32 %didx, %didx, %grp;
    mul.wide.u32 %off, %didx, 4;
    add.u64 %addr, %r_d, %off;
    ld.global.f32 %d1, [%addr];

    add.rn.f32 %c1, %b1, %d1;
    fma.rn.f32 %acc, %c1, %x1, %acc;

L_GGC_STORE:
    setp.ne.u32 %p_rbf, %rbf, 0;
    @!%p_rbf bra L_GGC_WRITE;
    cvt.rn.bf16.f32 %bf, %acc;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %acc, %u32v;

L_GGC_WRITE:
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_o, %off;
    st.global.f32 [%addr], %acc;

L_GGC_END:
    ret;
}

// -----------------------------------------------------------------------------
// 3a. dflash2_gen_ctx_kv_norm_rope_ring_store
// Per-head RMSNorm (hd=128) + Neox RoPE on K [m_ctx, n_kv, 128] -> ring BF16 [max_streams, sw, n_kv, 128].
// Grid: (m_ctx, n_kv, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_ctx_kv_norm_rope_ring_store(
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_sids,
    .param .u64 p_positions,
    .param .u64 p_k_ring,
    .param .u64 p_v_ring,
    .param .f32 p_eps,
    .param .u32 p_ring_mask,
    .param .u32 p_n_kv,
    .param .u32 p_sw
) {
    .shared .f32 s_warp[4];
    .shared .f32 s_k[128];
    .reg .u64 %r_kin, %r_vin, %r_kn, %r_cos, %r_sin, %r_sids, %r_pos, %r_kr, %r_vr;
    .reg .u64 %off, %addr, %r64;
    .reg .u32 %row, %kh, %d, %lane, %warp, %sid, %pos, %rslot, %rmask, %nkv, %sw;
    .reg .u32 %idx, %u32v, %pair_d, %cidx, %saddr, %sbase;
    .reg .u16 %u16v;
    .reg .b16 %bf_k, %bf_v;
    .reg .f32 %eps, %kv, %vv, %sq, %tmp, %sum, %mean, %inv, %nr;
    .reg .f32 %kw, %k_normed, %c_val, %s_val, %x1, %x2, %k_rot;
    .reg .pred %p_l0, %p_lo;

    ld.param.u64 %r_kin, [p_k_in];
    ld.param.u64 %r_vin, [p_v_in];
    ld.param.u64 %r_kn, [p_knorm_bf16];
    ld.param.u64 %r_cos, [p_cos];
    ld.param.u64 %r_sin, [p_sin];
    ld.param.u64 %r_sids, [p_sids];
    ld.param.u64 %r_pos, [p_positions];
    ld.param.u64 %r_kr, [p_k_ring];
    ld.param.u64 %r_vr, [p_v_ring];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %rmask, [p_ring_mask];
    ld.param.u32 %nkv, [p_n_kv];
    ld.param.u32 %sw, [p_sw];

    mov.u32 %row, %ctaid.x;
    mov.u32 %kh, %ctaid.y;
    mov.u32 %d, %tid.x;
    and.b32 %lane, %d, 31;
    shr.u32 %warp, %d, 5;

    mad.lo.u32 %idx, %row, %nkv, %kh;
    shl.b32 %idx, %idx, 7;
    add.u32 %idx, %idx, %d;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_kin, %off;
    ld.global.f32 %kv, [%addr];
    add.u64 %addr, %r_vin, %off;
    ld.global.f32 %vv, [%addr];

    mul.rn.f32 %sq, %kv, %kv;
    shfl.sync.bfly.b32 %tmp, %sq, 16, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  8, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  4, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  2, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  1, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2;
    add.u32 %saddr, %sbase, %saddr;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%saddr], %sq;
    bar.sync 0;

    ld.shared.f32 %sum, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4]; add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8]; add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12]; add.rn.f32 %sum, %sum, %tmp;

    mul.rn.f32 %mean, %sum, 0f3c000000;
    add.rn.f32 %mean, %mean, %eps;
    rsqrt.approx.f32 %inv, %mean;
    mul.rn.f32 %nr, %inv, %inv;
    mul.rn.f32 %nr, %nr, %mean;
    sub.rn.f32 %nr, 0f40400000, %nr;
    mul.rn.f32 %nr, %nr, 0f3f000000;
    mul.rn.f32 %inv, %inv, %nr;

    mul.wide.u32 %off, %d, 2;
    add.u64 %addr, %r_kn, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %kw, %u32v;

    mul.rn.f32 %k_normed, %kv, %inv;
    mul.rn.f32 %k_normed, %k_normed, %kw;
    cvt.rn.bf16.f32 %bf_k, %k_normed;
    mov.b16 %u16v, %bf_k; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %k_normed, %u32v;

    mov.u32 %sbase, s_k;
    shl.b32 %saddr, %d, 2;
    add.u32 %saddr, %sbase, %saddr;
    st.shared.f32 [%saddr], %k_normed;
    bar.sync 0;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %r_sids, %off; ld.global.u32 %sid, [%addr];
    add.u64 %addr, %r_pos, %off;  ld.global.u32 %pos, [%addr];

    and.b32 %cidx, %d, 63;
    shl.b32 %u32v, %pos, 6;
    add.u32 %cidx, %cidx, %u32v;
    mul.wide.u32 %off, %cidx, 4;
    add.u64 %addr, %r_cos, %off; ld.global.f32 %c_val, [%addr];
    add.u64 %addr, %r_sin, %off; ld.global.f32 %s_val, [%addr];

    setp.lt.u32 %p_lo, %d, 64;
    @%p_lo bra L_GCK_LO;
    sub.u32 %pair_d, %d, 64;
    shl.b32 %saddr, %pair_d, 2; add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x1, [%saddr];
    mov.f32 %x2, %k_normed;
    mul.rn.f32 %k_rot, %x2, %c_val;
    fma.rn.f32 %k_rot, %x1, %s_val, %k_rot;
    bra L_GCK_STORE;

L_GCK_LO:
    add.u32 %pair_d, %d, 64;
    mov.f32 %x1, %k_normed;
    shl.b32 %saddr, %pair_d, 2; add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x2, [%saddr];
    neg.f32 %s_val, %s_val;
    mul.rn.f32 %k_rot, %x1, %c_val;
    fma.rn.f32 %k_rot, %x2, %s_val, %k_rot;

L_GCK_STORE:
    and.b32 %rslot, %pos, %rmask;
    mad.lo.u32 %u32v, %sid, %sw, %rslot;
    mul.wide.u32 %r64, %u32v, %nkv;
    cvt.u64.u32 %off, %kh;
    add.u64 %r64, %r64, %off;
    shl.b64 %r64, %r64, 7;
    cvt.u64.u32 %off, %d;
    add.u64 %r64, %r64, %off;
    shl.b64 %off, %r64, 1;

    cvt.rn.bf16.f32 %bf_k, %k_rot;
    cvt.rn.bf16.f32 %bf_v, %vv;
    add.u64 %addr, %r_kr, %off; st.global.u16 [%addr], %bf_k;
    add.u64 %addr, %r_vr, %off; st.global.u16 [%addr], %bf_v;
    ret;
}

// -----------------------------------------------------------------------------
// 3b. dflash2_gen_qry_qk_norm_rope_f32
// In-place per-head RMSNorm (hd=128) + Neox RoPE on Q [B*bs, n_q, 128] & K [B*bs, n_kv, 128].
// Grid: (B * bs, n_q + n_kv, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_qry_qk_norm_rope_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_ctx_lens,
    .param .f32 p_eps,
    .param .u32 p_block_size,
    .param .u32 p_n_q,
    .param .u32 p_n_kv
) {
    .shared .f32 s_warp[4];
    .shared .f32 s_x[128];
    .reg .u64 %r_q, %r_k, %r_v, %r_qn, %r_kn, %r_cos, %r_sin, %r_cl, %r_buf, %r_nw;
    .reg .u64 %off, %addr;
    .reg .u32 %row, %hy, %h, %d, %lane, %warp, %bs, %nq, %nkv;
    .reg .u32 %stream, %pib, %pos, %idx, %cidx, %pair_d, %u32v, %sbase, %saddr;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %eps, %val, %vv, %sq, %tmp, %sum, %mean, %inv, %nr, %nw, %normed, %c_val, %s_val, %x1, %x2, %rot;
    .reg .pred %p_is_k, %p_l0, %p_lo;

    ld.param.u64 %r_q, [p_q];
    ld.param.u64 %r_k, [p_k];
    ld.param.u64 %r_v, [p_v];
    ld.param.u64 %r_qn, [p_qnorm_bf16];
    ld.param.u64 %r_kn, [p_knorm_bf16];
    ld.param.u64 %r_cos, [p_cos];
    ld.param.u64 %r_sin, [p_sin];
    ld.param.u64 %r_cl, [p_ctx_lens];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %bs, [p_block_size];
    ld.param.u32 %nq, [p_n_q];
    ld.param.u32 %nkv, [p_n_kv];

    mov.u32 %row, %ctaid.x;
    mov.u32 %hy, %ctaid.y;
    mov.u32 %d, %tid.x;
    and.b32 %lane, %d, 31;
    shr.u32 %warp, %d, 5;

    setp.ge.u32 %p_is_k, %hy, %nq;
    @%p_is_k bra L_GQQ_K;
    mov.u64 %r_buf, %r_q;
    mov.u64 %r_nw, %r_qn;
    mad.lo.u32 %idx, %row, %nq, %hy;
    shl.b32 %idx, %idx, 7;
    add.u32 %idx, %idx, %d;
    bra L_GQQ_NORM;

L_GQQ_K:
    sub.u32 %h, %hy, %nq;
    mov.u64 %r_buf, %r_k;
    mov.u64 %r_nw, %r_kn;
    mad.lo.u32 %idx, %row, %nkv, %h;
    shl.b32 %idx, %idx, 7;
    add.u32 %idx, %idx, %d;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_v, %off;
    ld.global.f32 %vv, [%addr];
    cvt.rn.bf16.f32 %bf, %vv;
    mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %vv, %u32v;
    st.global.f32 [%addr], %vv;

L_GQQ_NORM:
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_buf, %off;
    ld.global.f32 %val, [%addr];

    mul.rn.f32 %sq, %val, %val;
    shfl.sync.bfly.b32 %tmp, %sq, 16, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  8, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  4, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  2, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq,  1, 31, 0xffffffff; add.rn.f32 %sq, %sq, %tmp;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2; add.u32 %saddr, %sbase, %saddr;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%saddr], %sq;
    bar.sync 0;

    ld.shared.f32 %sum, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4]; add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8]; add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12]; add.rn.f32 %sum, %sum, %tmp;

    mul.rn.f32 %mean, %sum, 0f3c000000;
    add.rn.f32 %mean, %mean, %eps;
    rsqrt.approx.f32 %inv, %mean;
    mul.rn.f32 %nr, %inv, %inv;
    mul.rn.f32 %nr, %nr, %mean;
    sub.rn.f32 %nr, 0f40400000, %nr;
    mul.rn.f32 %nr, %nr, 0f3f000000;
    mul.rn.f32 %inv, %inv, %nr;

    mul.wide.u32 %off, %d, 2;
    add.u64 %addr, %r_nw, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %nw, %u32v;

    mul.rn.f32 %normed, %val, %inv;
    mul.rn.f32 %normed, %normed, %nw;
    cvt.rn.bf16.f32 %bf, %normed;
    mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %normed, %u32v;

    mov.u32 %sbase, s_x;
    shl.b32 %saddr, %d, 2; add.u32 %saddr, %sbase, %saddr;
    st.shared.f32 [%saddr], %normed;
    bar.sync 0;

    div.u32 %stream, %row, %bs;
    rem.u32 %pib, %row, %bs;
    mul.wide.u32 %off, %stream, 4;
    add.u64 %addr, %r_cl, %off;
    ld.global.u32 %pos, [%addr];
    add.u32 %pos, %pos, %pib;

    and.b32 %cidx, %d, 63;
    shl.b32 %u32v, %pos, 6;
    add.u32 %cidx, %cidx, %u32v;
    mul.wide.u32 %off, %cidx, 4;
    add.u64 %addr, %r_cos, %off; ld.global.f32 %c_val, [%addr];
    add.u64 %addr, %r_sin, %off; ld.global.f32 %s_val, [%addr];

    setp.lt.u32 %p_lo, %d, 64;
    @%p_lo bra L_GQQ_LO;
    sub.u32 %pair_d, %d, 64;
    shl.b32 %saddr, %pair_d, 2; add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x1, [%saddr];
    mov.f32 %x2, %normed;
    mul.rn.f32 %rot, %x2, %c_val;
    fma.rn.f32 %rot, %x1, %s_val, %rot;
    bra L_GQQ_STORE;

L_GQQ_LO:
    add.u32 %pair_d, %d, 64;
    mov.f32 %x1, %normed;
    shl.b32 %saddr, %pair_d, 2; add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x2, [%saddr];
    neg.f32 %s_val, %s_val;
    mul.rn.f32 %rot, %x1, %c_val;
    fma.rn.f32 %rot, %x2, %s_val, %rot;

L_GQQ_STORE:
    cvt.rn.bf16.f32 %bf, %rot;
    mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %rot, %u32v;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_buf, %off;
    st.global.f32 [%addr], %rot;
    ret;
}

// -----------------------------------------------------------------------------
// 4. dflash2_gen_sliding_gqa_f32
// 8-warp Split-K sliding-window GQA (arbitrary n_q/n_kv, hd=128, causal or non-causal block).
// Grid: (B * bs, n_q, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_sliding_gqa_f32(
    .param .u64 p_q,
    .param .u64 p_k_ring,
    .param .u64 p_v_ring,
    .param .u64 p_k_qry,
    .param .u64 p_v_qry,
    .param .u64 p_sids,
    .param .u64 p_ctx_lens,
    .param .u64 p_out,
    .param .u32 p_block_size,
    .param .u32 p_sw,
    .param .u32 p_ring_mask,
    .param .u32 p_n_q,
    .param .u32 p_n_kv,
    .param .u32 p_is_causal
) {
    .shared .align 4  .f32 s_m[8];
    .shared .align 4  .f32 s_l[8];
    .shared .align 16 .f32 s_o[1024];

    .reg .u64 %r_q, %r_kr, %r_vr, %r_kq, %r_vq, %r_sids, %r_cl, %r_out;
    .reg .u64 %off, %addr, %ring_base, %r64;
    .reg .u32 %row, %qh, %kvh, %r_tid, %lane, %warp, %d0, %bs, %sw, %rmask, %nq, %nkv, %isc, %gqa_r, %slot_bytes;
    .reg .u32 %stream, %pib, %sid, %p_ctx, %q_abs, %p_start, %n_ctx, %n_tot, %t, %p, %rslot, %j, %qrow;
    .reg .u32 %idx, %u32v, %pk0, %pk1, %pv0, %pv1, %sb_m, %sb_l, %sb_o, %sa, %u;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %o0, %o1, %o2, %o3, %go0, %go1, %go2, %go3, %uo0, %uo1, %uo2, %uo3;
    .reg .f32 %dot, %tmp, %m_max, %l_sum, %new_m, %diff, %alpha, %w, %gm, %gl, %mu, %lu, %sc;
    .reg .pred %p_l0, %p_win, %p_done, %p_is_ctx, %p_w0, %p_has, %p_u_done, %p_causal;

    ld.param.u64 %r_q, [p_q];
    ld.param.u64 %r_kr, [p_k_ring];
    ld.param.u64 %r_vr, [p_v_ring];
    ld.param.u64 %r_kq, [p_k_qry];
    ld.param.u64 %r_vq, [p_v_qry];
    ld.param.u64 %r_sids, [p_sids];
    ld.param.u64 %r_cl, [p_ctx_lens];
    ld.param.u64 %r_out, [p_out];
    ld.param.u32 %bs, [p_block_size];
    ld.param.u32 %sw, [p_sw];
    ld.param.u32 %rmask, [p_ring_mask];
    ld.param.u32 %nq, [p_n_q];
    ld.param.u32 %nkv, [p_n_kv];
    ld.param.u32 %isc, [p_is_causal];

    mov.u32 %row, %ctaid.x;
    mov.u32 %qh, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;
    shl.b32 %d0, %lane, 2;
    div.u32 %gqa_r, %nq, %nkv;
    div.u32 %kvh, %qh, %gqa_r;

    div.u32 %stream, %row, %bs;
    rem.u32 %pib, %row, %bs;

    mul.wide.u32 %off, %stream, 4;
    add.u64 %addr, %r_sids, %off; ld.global.nc.u32 %sid, [%addr];
    add.u64 %addr, %r_cl, %off;   ld.global.nc.u32 %p_ctx, [%addr];

    mad.lo.u32 %idx, %row, %nq, %qh;
    shl.b32 %idx, %idx, 7;
    add.u32 %idx, %idx, %d0;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_q, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.rn.f32 %q0, %q0, 0f3db504f3;
    mul.rn.f32 %q1, %q1, 0f3db504f3;
    mul.rn.f32 %q2, %q2, 0f3db504f3;
    mul.rn.f32 %q3, %q3, 0f3db504f3;

    setp.ne.u32 %p_causal, %isc, 0;
    sub.u32 %u32v, %bs, 1;
    selp.u32 %q_abs, %pib, %u32v, %p_causal;
    add.u32 %q_abs, %p_ctx, %q_abs;
    add.u32 %u32v, %q_abs, 1;
    setp.gt.u32 %p_win, %u32v, %sw;
    mov.u32 %p_start, 0;
    @%p_win sub.u32 %p_start, %u32v, %sw;
    sub.u32 %n_ctx, %p_ctx, %p_start;
    add.u32 %u32v, %pib, 1;
    selp.u32 %u32v, %u32v, %bs, %p_causal;
    add.u32 %n_tot, %n_ctx, %u32v;

    // Ring base byte offset for (sid, slot=0, kvh, d0): ((sid * sw * nkv + kvh) * 128 + d0) * 2
    mul.lo.u32 %u32v, %sid, %sw;
    mul.wide.u32 %r64, %u32v, %nkv;
    cvt.u64.u32 %off, %kvh;
    add.u64 %r64, %r64, %off;
    shl.b64 %r64, %r64, 7;
    cvt.u64.u32 %off, %d0;
    add.u64 %r64, %r64, %off;
    shl.b64 %ring_base, %r64, 1;
    shl.b32 %slot_bytes, %nkv, 8;

    mov.f32 %m_max, 0fFF800000;
    mov.f32 %l_sum, 0f00000000;
    mov.f32 %o0,    0f00000000;
    mov.f32 %o1,    0f00000000;
    mov.f32 %o2,    0f00000000;
    mov.f32 %o3,    0f00000000;

    mov.u32 %t, %warp;
L_GG8_LOOP:
    setp.ge.u32 %p_done, %t, %n_tot;
    @%p_done bra L_GG8_REDUCE;

    setp.lt.u32 %p_is_ctx, %t, %n_ctx;
    @!%p_is_ctx bra L_GG8_QRY;

    add.u32 %p, %p_start, %t;
    and.b32 %rslot, %p, %rmask;
    mul.wide.u32 %off, %rslot, %slot_bytes;
    add.u64 %off, %ring_base, %off;
    add.u64 %addr, %r_kr, %off;
    ld.global.nc.v2.u32 {%pk0, %pk1}, [%addr];
    shl.b32 %u32v, %pk0, 16;         mov.b32 %k0, %u32v;
    and.b32 %u32v, %pk0, 0xFFFF0000; mov.b32 %k1, %u32v;
    shl.b32 %u32v, %pk1, 16;         mov.b32 %k2, %u32v;
    and.b32 %u32v, %pk1, 0xFFFF0000; mov.b32 %k3, %u32v;

    add.u64 %addr, %r_vr, %off;
    ld.global.nc.v2.u32 {%pv0, %pv1}, [%addr];
    shl.b32 %u32v, %pv0, 16;         mov.b32 %v0, %u32v;
    and.b32 %u32v, %pv0, 0xFFFF0000; mov.b32 %v1, %u32v;
    shl.b32 %u32v, %pv1, 16;         mov.b32 %v2, %u32v;
    and.b32 %u32v, %pv1, 0xFFFF0000; mov.b32 %v3, %u32v;
    bra L_GG8_ACCUM;

L_GG8_QRY:
    sub.u32 %j, %t, %n_ctx;
    mad.lo.u32 %qrow, %stream, %bs, %j;
    mad.lo.u32 %u32v, %qrow, %nkv, %kvh;
    shl.b32 %u32v, %u32v, 7;
    add.u32 %u32v, %u32v, %d0;
    mul.wide.u32 %off, %u32v, 4;
    add.u64 %addr, %r_kq, %off; ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    add.u64 %addr, %r_vq, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];

L_GG8_ACCUM:
    mul.rn.f32 %dot, %q0, %k0;
    fma.rn.f32 %dot, %q1, %k1, %dot;
    fma.rn.f32 %dot, %q2, %k2, %dot;
    fma.rn.f32 %dot, %q3, %k3, %dot;
    shfl.sync.bfly.b32 %tmp, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  8, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;

    max.f32 %new_m, %m_max, %dot;
    sub.rn.f32 %diff, %m_max, %new_m; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %alpha, %diff;
    sub.rn.f32 %diff, %dot, %new_m;   mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %w, %diff;
    fma.rn.f32 %l_sum, %l_sum, %alpha, %w;
    mul.rn.f32 %o0, %o0, %alpha; fma.rn.f32 %o0, %w, %v0, %o0;
    mul.rn.f32 %o1, %o1, %alpha; fma.rn.f32 %o1, %w, %v1, %o1;
    mul.rn.f32 %o2, %o2, %alpha; fma.rn.f32 %o2, %w, %v2, %o2;
    mul.rn.f32 %o3, %o3, %alpha; fma.rn.f32 %o3, %w, %v3, %o3;
    mov.f32 %m_max, %new_m;

    add.u32 %t, %t, 8;
    bra L_GG8_LOOP;

L_GG8_REDUCE:
    mov.u32 %sb_m, s_m; mov.u32 %sb_l, s_l; mov.u32 %sb_o, s_o;
    setp.eq.u32 %p_l0, %lane, 0;
    shl.b32 %sa, %warp, 2;
    add.u32 %u32v, %sb_m, %sa; @%p_l0 st.shared.f32 [%u32v], %m_max;
    add.u32 %u32v, %sb_l, %sa; @%p_l0 st.shared.f32 [%u32v], %l_sum;
    shl.b32 %sa, %warp, 9; shl.b32 %u32v, %lane, 4; add.u32 %sa, %sa, %u32v; add.u32 %sa, %sb_o, %sa;
    st.shared.v4.f32 [%sa], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 bra L_GG8_EXIT;

    mov.f32 %gm, 0fFF800000;
    mov.u32 %u, 0;
L_GG8_MAX:
    setp.ge.u32 %p_u_done, %u, 8; @%p_u_done bra L_GG8_CINIT;
    shl.b32 %sa, %u, 2;
    add.u32 %u32v, %sb_l, %sa; ld.shared.f32 %lu, [%u32v];
    setp.gt.f32 %p_has, %lu, 0f00000000;
    add.u32 %u32v, %sb_m, %sa; ld.shared.f32 %mu, [%u32v];
    @%p_has max.f32 %gm, %gm, %mu;
    add.u32 %u, %u, 1;
    bra L_GG8_MAX;

L_GG8_CINIT:
    mov.f32 %gl, 0f00000000;
    mov.f32 %go0, 0f00000000; mov.f32 %go1, 0f00000000; mov.f32 %go2, 0f00000000; mov.f32 %go3, 0f00000000;
    mov.u32 %u, 0;
L_GG8_COMB:
    setp.ge.u32 %p_u_done, %u, 8; @%p_u_done bra L_GG8_STORE;
    shl.b32 %sa, %u, 2;
    add.u32 %u32v, %sb_l, %sa; ld.shared.f32 %lu, [%u32v];
    setp.gt.f32 %p_has, %lu, 0f00000000;
    @!%p_has bra L_GG8_CNEXT;
    add.u32 %u32v, %sb_m, %sa; ld.shared.f32 %mu, [%u32v];
    sub.rn.f32 %diff, %mu, %gm; mul.rn.f32 %diff, %diff, 0f3fb8aa3b; ex2.approx.f32 %sc, %diff;
    fma.rn.f32 %gl, %lu, %sc, %gl;
    shl.b32 %sa, %u, 9; shl.b32 %u32v, %lane, 4; add.u32 %sa, %sa, %u32v; add.u32 %sa, %sb_o, %sa;
    ld.shared.v4.f32 {%uo0, %uo1, %uo2, %uo3}, [%sa];
    fma.rn.f32 %go0, %uo0, %sc, %go0;
    fma.rn.f32 %go1, %uo1, %sc, %go1;
    fma.rn.f32 %go2, %uo2, %sc, %go2;
    fma.rn.f32 %go3, %uo3, %sc, %go3;
L_GG8_CNEXT:
    add.u32 %u, %u, 1;
    bra L_GG8_COMB;

L_GG8_STORE:
    div.rn.f32 %go0, %go0, %gl; div.rn.f32 %go1, %go1, %gl; div.rn.f32 %go2, %go2, %gl; div.rn.f32 %go3, %go3, %gl;
    cvt.rn.bf16.f32 %bf, %go0; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go0, %u32v;
    cvt.rn.bf16.f32 %bf, %go1; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go1, %u32v;
    cvt.rn.bf16.f32 %bf, %go2; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go2, %u32v;
    cvt.rn.bf16.f32 %bf, %go3; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go3, %u32v;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_out, %off;
    st.global.v4.f32 [%addr], {%go0, %go1, %go2, %go3};

L_GG8_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 5. dflash2_gen_extract_sample_rows_f32
// Extracts masked rows 1..bs-1 from [B*bs, h] into [B*(bs-1), h].
// -----------------------------------------------------------------------------
.visible .entry dflash2_gen_extract_sample_rows_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_b,
    .param .u32 p_block_size,
    .param .u32 p_h
) {
    .reg .u64 %r_src, %r_dst, %off, %addr;
    .reg .u32 %r_cta, %r_tid, %idx, %b_cnt, %bs, %h, %ns, %tot, %drow, %col, %stream, %step, %srow, %sidx;
    .reg .f32 %val;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %b_cnt, [p_b];
    ld.param.u32 %bs, [p_block_size];
    ld.param.u32 %h, [p_h];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    sub.u32 %ns, %bs, 1;
    mul.lo.u32 %tot, %b_cnt, %ns;
    mul.lo.u32 %tot, %tot, %h;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GEX_END;

    div.u32 %drow, %idx, %h;
    rem.u32 %col, %idx, %h;
    div.u32 %stream, %drow, %ns;
    rem.u32 %step, %drow, %ns;
    mad.lo.u32 %srow, %stream, %bs, %step;
    add.u32 %srow, %srow, 1;
    mad.lo.u32 %sidx, %srow, %h, %col;

    mul.wide.u32 %off, %sidx, 4; add.u64 %addr, %r_src, %off; ld.global.f32 %val, [%addr];
    mul.wide.u32 %off, %idx, 4;  add.u64 %addr, %r_dst, %off; st.global.f32 [%addr], %val;

L_GEX_END:
    ret;
}
"#;

pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_dflash2_gen.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}
