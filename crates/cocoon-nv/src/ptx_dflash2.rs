//! Dedicated PTX 8.0 kernels for the DFlash2 block speculative drafter (`S1`, Amendment 2).
//!
//! Kept in its own static module so unrelated `Qwen4`/`Qwen3.8`/`Inkling-2`/`Gemma-4` PTX hashes
//! remain unchanged (Rule 5). Every kernel is pure ASCII, targets `sm_80` (runs on Ampere, Ada,
//! Hopper, and Blackwell), uses zero cross-row atomics, and is 0-ULP stream/batch-independent.

pub const PTX_DFLASH2: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 1a. dflash2_pack_tap_f32_to_bf16
// Packs a single tapped layer `src` (F32 [m, 2048]) into `dst` (BF16 [m, 10240])
// at column offset `tap_idx * 2048`.
// Grid: ((m * 2048 + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_pack_tap_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_m,
    .param .u32 p_tap_idx
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d;
    .reg .u32 %r_tid, %r_cta, %idx, %m, %tot, %tap, %row, %col, %didx;
    .reg .f32 %val;
    .reg .b16 %bf;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %m, [p_m];
    ld.param.u32 %tap, [p_tap_idx];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    shl.b32 %tot, %m, 11;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_PTF_END;

    shr.u32 %row, %idx, 11;
    and.b32 %col, %idx, 2047;
    mul.wide.u32 %off_s, %idx, 4;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.f32 %val, [%addr_s];
    cvt.rn.bf16.f32 %bf, %val;

    mul.lo.u32 %didx, %row, 10240;
    shl.b32 %tap, %tap, 11;
    add.u32 %didx, %didx, %tap;
    add.u32 %didx, %didx, %col;
    mul.wide.u32 %off_d, %didx, 2;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.u16 [%addr_d], %bf;

L_PTF_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1b. dflash2_pack_tap_bf16
// Packs a single tapped layer `src` (BF16 [m, 2048]) into `dst` (BF16 [m, 10240])
// at column offset `tap_idx * 2048`.
// Grid: ((m * 2048 + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_pack_tap_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_m,
    .param .u32 p_tap_idx
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d;
    .reg .u32 %r_tid, %r_cta, %idx, %m, %tot, %tap, %row, %col, %didx;
    .reg .u16 %bf;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %m, [p_m];
    ld.param.u32 %tap, [p_tap_idx];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    shl.b32 %tot, %m, 11;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_PTB_END;

    shr.u32 %row, %idx, 11;
    and.b32 %col, %idx, 2047;
    mul.wide.u32 %off_s, %idx, 2;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.u16 %bf, [%addr_s];

    mul.lo.u32 %didx, %row, 10240;
    shl.b32 %tap, %tap, 11;
    add.u32 %didx, %didx, %tap;
    add.u32 %didx, %didx, %col;
    mul.wide.u32 %off_d, %didx, 2;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.u16 [%addr_d], %bf;

L_PTB_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1c. dflash2_bf16_to_f32
// Converts `n` BF16 elements to F32 (used for tap fusion fc input and norms).
// Grid: ((n + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_bf16_to_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d;
    .reg .u32 %r_cta, %r_tid, %idx, %n, %u32v;
    .reg .u16 %u16v;
    .reg .f32 %fval;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob bra L_B2F_END;

    mul.wide.u32 %off_s, %idx, 2;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.u16 %u16v, [%addr_s];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %fval, %u32v;

    mul.wide.u32 %off_d, %idx, 4;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.f32 [%addr_d], %fval;

L_B2F_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1c2. dflash2_f32_to_bf16
// Converts `n` F32 elements to BF16 (feeds Hopper WGMMA xbf16 lm_head at 3.4 TB/s).
// Grid: ((n + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n
) {
    .reg .u64 %r_src, %r_dst, %off_s, %off_d, %addr_s, %addr_d;
    .reg .u32 %r_cta, %r_tid, %idx, %n;
    .reg .f32 %fval;
    .reg .b16 %bf;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob bra L_F2B_END;

    mul.wide.u32 %off_s, %idx, 4;
    add.u64 %addr_s, %r_src, %off_s;
    ld.global.f32 %fval, [%addr_s];
    cvt.rn.bf16.f32 %bf, %fval;

    mul.wide.u32 %off_d, %idx, 2;
    add.u64 %addr_d, %r_dst, %off_d;
    st.global.u16 [%addr_d], %bf;

L_F2B_END:
    ret;
}

// -----------------------------------------------------------------------------
// 1d. dflash2_embed_block_f32
// Builds the B * block_size query embedding matrix from target `embed_tokens`
// (BF16 [vocab, 2048]): position 0 of each stream uses `anchor_ids[b]`,
// positions 1..block_size-1 use `mask_token_id` (248077).
// Grid: ((B * block_size * 2048 + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_embed_block_f32(
    .param .u64 p_embed_bf16,
    .param .u64 p_anchor_ids,
    .param .u64 p_out_f32,
    .param .u32 p_b,
    .param .u32 p_block_size,
    .param .u32 p_mask_tok,
    .param .u32 p_vocab
) {
    .reg .u64 %r_emb, %r_anc, %r_out, %off, %addr;
    .reg .u32 %r_cta, %r_tid, %idx, %b_cnt, %bs, %mask_tok, %vocab, %tot_rows, %tot;
    .reg .u32 %row, %col, %stream, %pos_in_blk, %tok, %u32v;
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

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    mul.lo.u32 %tot_rows, %b_cnt, %bs;
    shl.b32 %tot, %tot_rows, 11;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_EMB_END;

    shr.u32 %row, %idx, 11;
    and.b32 %col, %idx, 2047;
    div.u32 %stream, %row, %bs;
    rem.u32 %pos_in_blk, %row, %bs;
    setp.eq.u32 %p_anc, %pos_in_blk, 0;
    mov.u32 %tok, %mask_tok;
    @%p_anc bra L_EMB_LOAD_ANC;
    bra L_EMB_GATHER;

L_EMB_LOAD_ANC:
    mul.wide.u32 %off, %stream, 4;
    add.u64 %addr, %r_anc, %off;
    ld.global.u32 %tok, [%addr];

L_EMB_GATHER:
    setp.ge.u32 %p_clip, %tok, %vocab;
    @%p_clip mov.u32 %tok, 0;
    mul.wide.u32 %off, %tok, 4096;
    cvt.u64.u32 %addr, %col;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %r_emb, %addr;
    add.u64 %addr, %addr, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %fval, %u32v;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_out, %off;
    st.global.f32 [%addr], %fval;

L_EMB_END:
    ret;
}

// -----------------------------------------------------------------------------
// 2. dflash2_grouped_conv_f32
// Intra-block causal grouped conv (taps=2, group_size=16, H=2048, num_groups=128).
// x: F32 [num_rows, 2048]
// delta: F32 [num_rows, 512] -> [num_rows, 2 branches, 2 taps, 128 groups]
// base: BF16 [2 branches, 2 taps, 2048]
// out: F32 [num_rows, 2048] (optionally BF16-rounded when round_bf16 != 0)
// Grid: ((num_rows * 2048 + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_grouped_conv_f32(
    .param .u64 p_x,
    .param .u64 p_delta,
    .param .u64 p_base_bf16,
    .param .u64 p_out,
    .param .u32 p_num_rows,
    .param .u32 p_branch,
    .param .u32 p_block_size,
    .param .u32 p_round_bf16
) {
    .reg .u64 %r_x, %r_d, %r_b, %r_o, %off, %addr;
    .reg .u32 %r_cta, %r_tid, %idx, %nrows, %branch, %bs, %rbf, %tot;
    .reg .u32 %row, %col, %grp, %pib, %dbase, %bbase, %didx, %bidx, %pidx, %u32v;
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

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    shl.b32 %tot, %nrows, 11;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_GC_END;

    shr.u32 %row, %idx, 11;
    and.b32 %col, %idx, 2047;
    shr.u32 %grp, %col, 4;
    rem.u32 %pib, %row, %bs;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_x, %off;
    ld.global.f32 %x0, [%addr];

    shl.b32 %bbase, %branch, 12;
    add.u32 %bidx, %bbase, %col;
    mul.wide.u32 %off, %bidx, 2;
    add.u64 %addr, %r_b, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %b0, %u32v;

    shl.b32 %dbase, %row, 9;
    shl.b32 %didx, %branch, 8;
    add.u32 %dbase, %dbase, %didx;
    add.u32 %didx, %dbase, %grp;
    mul.wide.u32 %off, %didx, 4;
    add.u64 %addr, %r_d, %off;
    ld.global.f32 %d0, [%addr];

    add.rn.f32 %c0, %b0, %d0;
    mul.rn.f32 %acc, %c0, %x0;

    setp.ge.u32 %p_tap1, %pib, 1;
    @!%p_tap1 bra L_GC_STORE;

    sub.u32 %pidx, %idx, 2048;
    mul.wide.u32 %off, %pidx, 4;
    add.u64 %addr, %r_x, %off;
    ld.global.f32 %x1, [%addr];

    add.u32 %bidx, %bbase, 2048;
    add.u32 %bidx, %bidx, %col;
    mul.wide.u32 %off, %bidx, 2;
    add.u64 %addr, %r_b, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %b1, %u32v;

    add.u32 %didx, %dbase, 128;
    add.u32 %didx, %didx, %grp;
    mul.wide.u32 %off, %didx, 4;
    add.u64 %addr, %r_d, %off;
    ld.global.f32 %d1, [%addr];

    add.rn.f32 %c1, %b1, %d1;
    fma.rn.f32 %acc, %c1, %x1, %acc;

L_GC_STORE:
    setp.ne.u32 %p_rbf, %rbf, 0;
    @!%p_rbf bra L_GC_WRITE;
    cvt.rn.bf16.f32 %bf, %acc;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %acc, %u32v;

L_GC_WRITE:
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_o, %off;
    st.global.f32 [%addr], %acc;

L_GC_END:
    ret;
}

// -----------------------------------------------------------------------------
// 3a. dflash2_ctx_kv_norm_rope_ring_store
// Per-head RMSNorm (dim=128) + Neox RoPE (using precomputed F32 cos/sin [max_seq, 64])
// on context K [m_ctx, 2, 128], and stores BF16 K & V into ring cache
// [max_streams, 2048, 2, 128] at slot (sid, pos & ring_mask).
// Grid: (m_ctx, 2, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_ctx_kv_norm_rope_ring_store(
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
    .param .u32 p_ring_mask
) {
    .shared .f32 s_warp[4];
    .shared .f32 s_k[128];
    .reg .u64 %r_kin, %r_vin, %r_kn, %r_cos, %r_sin, %r_sids, %r_pos, %r_kr, %r_vr;
    .reg .u64 %off, %addr;
    .reg .u32 %row, %kh, %d, %lane, %warp, %sid, %pos, %rslot, %rmask, %idx, %u32v, %pair_d, %cidx, %saddr, %sbase;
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

    mov.u32 %row, %ctaid.x;
    mov.u32 %kh, %ctaid.y;
    mov.u32 %d, %tid.x;
    and.b32 %lane, %d, 31;
    shr.u32 %warp, %d, 5;

    shl.b32 %idx, %row, 8;
    shl.b32 %u32v, %kh, 7;
    add.u32 %idx, %idx, %u32v;
    add.u32 %idx, %idx, %d;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_kin, %off;
    ld.global.f32 %kv, [%addr];
    add.u64 %addr, %r_vin, %off;
    ld.global.f32 %vv, [%addr];

    mul.rn.f32 %sq, %kv, %kv;
    shfl.sync.bfly.b32 %tmp, %sq, 16, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 8, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 4, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 2, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 1, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2;
    add.u32 %saddr, %sbase, %saddr;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%saddr], %sq;
    bar.sync 0;

    ld.shared.f32 %sum, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12];
    add.rn.f32 %sum, %sum, %tmp;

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
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %kw, %u32v;

    mul.rn.f32 %k_normed, %kv, %inv;
    mul.rn.f32 %k_normed, %k_normed, %kw;
    cvt.rn.bf16.f32 %bf_k, %k_normed;
    mov.b16 %u16v, %bf_k;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %k_normed, %u32v;

    mov.u32 %sbase, s_k;
    shl.b32 %saddr, %d, 2;
    add.u32 %saddr, %sbase, %saddr;
    st.shared.f32 [%saddr], %k_normed;
    bar.sync 0;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %r_sids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %r_pos, %off;
    ld.global.u32 %pos, [%addr];

    and.b32 %cidx, %d, 63;
    shl.b32 %u32v, %pos, 6;
    add.u32 %cidx, %cidx, %u32v;
    mul.wide.u32 %off, %cidx, 4;
    add.u64 %addr, %r_cos, %off;
    ld.global.f32 %c_val, [%addr];
    add.u64 %addr, %r_sin, %off;
    ld.global.f32 %s_val, [%addr];

    setp.lt.u32 %p_lo, %d, 64;
    @%p_lo bra L_CK_LO;
    sub.u32 %pair_d, %d, 64;
    shl.b32 %saddr, %pair_d, 2;
    add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x1, [%saddr];
    mov.f32 %x2, %k_normed;
    mul.rn.f32 %k_rot, %x2, %c_val;
    fma.rn.f32 %k_rot, %x1, %s_val, %k_rot;
    bra L_CK_STORE;

L_CK_LO:
    add.u32 %pair_d, %d, 64;
    mov.f32 %x1, %k_normed;
    shl.b32 %saddr, %pair_d, 2;
    add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x2, [%saddr];
    neg.f32 %s_val, %s_val;
    mul.rn.f32 %k_rot, %x1, %c_val;
    fma.rn.f32 %k_rot, %x2, %s_val, %k_rot;

L_CK_STORE:
    and.b32 %rslot, %pos, %rmask;
    shl.b32 %u32v, %sid, 11;
    add.u32 %u32v, %u32v, %rslot;
    shl.b32 %u32v, %u32v, 1;
    add.u32 %u32v, %u32v, %kh;
    shl.b32 %u32v, %u32v, 7;
    add.u32 %u32v, %u32v, %d;
    mul.wide.u32 %off, %u32v, 2;

    cvt.rn.bf16.f32 %bf_k, %k_rot;
    cvt.rn.bf16.f32 %bf_v, %vv;
    add.u64 %addr, %r_kr, %off;
    st.global.u16 [%addr], %bf_k;
    add.u64 %addr, %r_vr, %off;
    st.global.u16 [%addr], %bf_v;
    ret;
}

// -----------------------------------------------------------------------------
// 3b. dflash2_qry_qk_norm_rope_f32
// In-place per-head RMSNorm (dim=128) + Neox RoPE on query Q [B*bs, 16, 128]
// (ctaid.y in 0..15) and K_qry [B*bs, 2, 128] (ctaid.y in 16..17).
// Also BF16-rounds V_qry [B*bs, 2, 128] when ctaid.y in 16..17.
// Grid: (B * bs, 18, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_qry_qk_norm_rope_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_ctx_lens,
    .param .f32 p_eps,
    .param .u32 p_block_size
) {
    .shared .f32 s_warp[4];
    .shared .f32 s_x[128];
    .reg .u64 %r_q, %r_k, %r_v, %r_qn, %r_kn, %r_cos, %r_sin, %r_cl, %r_buf, %r_nw;
    .reg .u64 %off, %addr;
    .reg .u32 %row, %hy, %h, %d, %lane, %warp, %bs, %stream, %pib, %pos, %idx, %cidx, %pair_d, %u32v, %sbase, %saddr;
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

    mov.u32 %row, %ctaid.x;
    mov.u32 %hy, %ctaid.y;
    mov.u32 %d, %tid.x;
    and.b32 %lane, %d, 31;
    shr.u32 %warp, %d, 5;

    setp.ge.u32 %p_is_k, %hy, 16;
    @%p_is_k bra L_QQ_K;
    mov.u64 %r_buf, %r_q;
    mov.u64 %r_nw, %r_qn;
    shl.b32 %idx, %row, 11;
    shl.b32 %u32v, %hy, 7;
    add.u32 %idx, %idx, %u32v;
    add.u32 %idx, %idx, %d;
    bra L_QQ_NORM;

L_QQ_K:
    sub.u32 %h, %hy, 16;
    mov.u64 %r_buf, %r_k;
    mov.u64 %r_nw, %r_kn;
    shl.b32 %idx, %row, 8;
    shl.b32 %u32v, %h, 7;
    add.u32 %idx, %idx, %u32v;
    add.u32 %idx, %idx, %d;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_v, %off;
    ld.global.f32 %vv, [%addr];
    cvt.rn.bf16.f32 %bf, %vv;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %vv, %u32v;
    st.global.f32 [%addr], %vv;

L_QQ_NORM:
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_buf, %off;
    ld.global.f32 %val, [%addr];

    mul.rn.f32 %sq, %val, %val;
    shfl.sync.bfly.b32 %tmp, %sq, 16, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 8, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 4, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 2, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 1, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2;
    add.u32 %saddr, %sbase, %saddr;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%saddr], %sq;
    bar.sync 0;

    ld.shared.f32 %sum, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12];
    add.rn.f32 %sum, %sum, %tmp;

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
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %nw, %u32v;

    mul.rn.f32 %normed, %val, %inv;
    mul.rn.f32 %normed, %normed, %nw;
    cvt.rn.bf16.f32 %bf, %normed;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %normed, %u32v;

    mov.u32 %sbase, s_x;
    shl.b32 %saddr, %d, 2;
    add.u32 %saddr, %sbase, %saddr;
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
    add.u64 %addr, %r_cos, %off;
    ld.global.f32 %c_val, [%addr];
    add.u64 %addr, %r_sin, %off;
    ld.global.f32 %s_val, [%addr];

    setp.lt.u32 %p_lo, %d, 64;
    @%p_lo bra L_QQ_LO;
    sub.u32 %pair_d, %d, 64;
    shl.b32 %saddr, %pair_d, 2;
    add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x1, [%saddr];
    mov.f32 %x2, %normed;
    mul.rn.f32 %rot, %x2, %c_val;
    fma.rn.f32 %rot, %x1, %s_val, %rot;
    bra L_QQ_STORE;

L_QQ_LO:
    add.u32 %pair_d, %d, 64;
    mov.f32 %x1, %normed;
    shl.b32 %saddr, %pair_d, 2;
    add.u32 %saddr, %sbase, %saddr;
    ld.shared.f32 %x2, [%saddr];
    neg.f32 %s_val, %s_val;
    mul.rn.f32 %rot, %x1, %c_val;
    fma.rn.f32 %rot, %x2, %s_val, %rot;

L_QQ_STORE:
    cvt.rn.bf16.f32 %bf, %rot;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %rot, %u32v;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_buf, %off;
    st.global.f32 [%addr], %rot;
    ret;
}

// -----------------------------------------------------------------------------
// 4. dflash2_sliding_gqa_f32
// 8-warp (256-thread) vectorized cooperative Split-K causal + sliding-window
// (sw=2048) GQA (16Q/2KV, hd=128).
// Each warp handles 1/8 of the logical positions (32 lanes x 4 dims = 128) with
// ld.global.v2.u32 (4 BF16s/load) and ZERO bar.sync inside the KV scan loop;
// warp 0 combines the 8 warps in fixed canonical order u=0..7 after one bar.sync.
// Row-independent and deterministic across any batch size or slot order.
// Grid: (B * bs, 16, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_sliding_gqa_f32(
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
    .param .u32 p_ring_mask
) {
    .shared .align 4  .f32 s_m[8];
    .shared .align 4  .f32 s_l[8];
    .shared .align 16 .f32 s_o[1024];

    .reg .u64 %r_q, %r_kr, %r_vr, %r_kq, %r_vq, %r_sids, %r_cl, %r_out;
    .reg .u64 %off, %addr, %ring_base;
    .reg .u32 %row, %qh, %kvh, %r_tid, %lane, %warp, %d0, %bs, %sw, %rmask;
    .reg .u32 %stream, %pib, %sid, %p_ctx, %q_abs, %p_start, %n_ctx, %n_tot, %t, %p, %rslot, %j, %qrow;
    .reg .u32 %idx, %u32v, %pk0, %pk1, %pv0, %pv1, %sb_m, %sb_l, %sb_o, %sa, %u;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %o0, %o1, %o2, %o3, %go0, %go1, %go2, %go3, %uo0, %uo1, %uo2, %uo3;
    .reg .f32 %dot, %tmp, %m_max, %l_sum, %new_m, %diff, %alpha, %w, %gm, %gl, %mu, %lu, %sc, %inv_l;
    .reg .pred %p_l0, %p_win, %p_done, %p_is_ctx, %p_w0, %p_has, %p_u_done;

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

    mov.u32 %row, %ctaid.x;
    mov.u32 %qh, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;   // 0..7
    shl.b32 %d0, %lane, 2;    // lane * 4 in 0..124
    shr.u32 %kvh, %qh, 3;

    div.u32 %stream, %row, %bs;
    rem.u32 %pib, %row, %bs;

    mul.wide.u32 %off, %stream, 4;
    add.u64 %addr, %r_sids, %off;
    ld.global.nc.u32 %sid, [%addr];
    add.u64 %addr, %r_cl, %off;
    ld.global.nc.u32 %p_ctx, [%addr];

    // Load 4 Q elements via v4.f32 and prescale by 1/sqrt(128) = 0f3db504f3
    shl.b32 %idx, %row, 11;
    shl.b32 %u32v, %qh, 7;
    add.u32 %idx, %idx, %u32v;
    add.u32 %idx, %idx, %d0;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_q, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.rn.f32 %q0, %q0, 0f3db504f3;
    mul.rn.f32 %q1, %q1, 0f3db504f3;
    mul.rn.f32 %q2, %q2, 0f3db504f3;
    mul.rn.f32 %q3, %q3, 0f3db504f3;

    add.u32 %q_abs, %p_ctx, %pib;
    add.u32 %u32v, %q_abs, 1;
    setp.gt.u32 %p_win, %u32v, %sw;
    mov.u32 %p_start, 0;
    @%p_win sub.u32 %p_start, %u32v, %sw;
    sub.u32 %n_ctx, %p_ctx, %p_start;
    add.u32 %n_tot, %n_ctx, %pib;
    add.u32 %n_tot, %n_tot, 1;

    // Ring base byte offset for (sid, kvh, d0): ((sid << 19) + (kvh << 7) + d0) * 2
    shl.b32 %u32v, %sid, 19;
    mul.wide.u32 %ring_base, %u32v, 2;
    shl.b32 %u32v, %kvh, 7;
    add.u32 %u32v, %u32v, %d0;
    mul.wide.u32 %off, %u32v, 2;
    add.u64 %ring_base, %ring_base, %off;

    mov.f32 %m_max, 0fFF800000;
    mov.f32 %l_sum, 0f00000000;
    mov.f32 %o0,    0f00000000;
    mov.f32 %o1,    0f00000000;
    mov.f32 %o2,    0f00000000;
    mov.f32 %o3,    0f00000000;

    mov.u32 %t, %warp;
L_GQA8_LOOP:
    setp.ge.u32 %p_done, %t, %n_tot;
    @%p_done bra L_GQA8_REDUCE;

    setp.lt.u32 %p_is_ctx, %t, %n_ctx;
    @!%p_is_ctx bra L_GQA8_QRY;

    // Context ring KV: 4 BF16s in one v2.u32 load!
    add.u32 %p, %p_start, %t;
    and.b32 %rslot, %p, %rmask;
    mul.wide.u32 %off, %rslot, 512;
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
    bra L_GQA8_ACCUM;

L_GQA8_QRY:
    sub.u32 %j, %t, %n_ctx;
    mad.lo.u32 %qrow, %stream, %bs, %j;
    shl.b32 %u32v, %qrow, 8;
    shl.b32 %rslot, %kvh, 7;
    add.u32 %u32v, %u32v, %rslot;
    add.u32 %u32v, %u32v, %d0;
    mul.wide.u32 %off, %u32v, 4;
    add.u64 %addr, %r_kq, %off;
    ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    add.u64 %addr, %r_vq, %off;
    ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];

L_GQA8_ACCUM:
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
    sub.rn.f32 %diff, %m_max, %new_m;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %diff;
    sub.rn.f32 %diff, %dot, %new_m;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %w, %diff;
    fma.rn.f32 %l_sum, %l_sum, %alpha, %w;
    mul.rn.f32 %o0, %o0, %alpha; fma.rn.f32 %o0, %w, %v0, %o0;
    mul.rn.f32 %o1, %o1, %alpha; fma.rn.f32 %o1, %w, %v1, %o1;
    mul.rn.f32 %o2, %o2, %alpha; fma.rn.f32 %o2, %w, %v2, %o2;
    mul.rn.f32 %o3, %o3, %alpha; fma.rn.f32 %o3, %w, %v3, %o3;
    mov.f32 %m_max, %new_m;

    add.u32 %t, %t, 8;
    bra L_GQA8_LOOP;

L_GQA8_REDUCE:
    // Publish warp partial (m_max, l_sum, o0..o3) to shared memory and sync ONCE!
    mov.u32 %sb_m, s_m;
    mov.u32 %sb_l, s_l;
    mov.u32 %sb_o, s_o;
    setp.eq.u32 %p_l0, %lane, 0;
    shl.b32 %sa, %warp, 2;
    add.u32 %u32v, %sb_m, %sa;
    @%p_l0 st.shared.f32 [%u32v], %m_max;
    add.u32 %u32v, %sb_l, %sa;
    @%p_l0 st.shared.f32 [%u32v], %l_sum;

    shl.b32 %sa, %warp, 9;      // warp * 128 * 4
    shl.b32 %u32v, %lane, 4;    // lane * 4 * 4
    add.u32 %sa, %sa, %u32v;
    add.u32 %sa, %sb_o, %sa;
    st.shared.v4.f32 [%sa], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.eq.u32 %p_w0, %warp, 0;
    @!%p_w0 bra L_GQA8_EXIT;

    // Warp 0 reduces u = 0..7 in strict canonical order
    mov.f32 %gm, 0fFF800000;
    mov.u32 %u, 0;
L_GQA8_MAX:
    setp.ge.u32 %p_u_done, %u, 8;
    @%p_u_done bra L_GQA8_COMB_INIT;
    shl.b32 %sa, %u, 2;
    add.u32 %u32v, %sb_l, %sa; ld.shared.f32 %lu, [%u32v];
    setp.gt.f32 %p_has, %lu, 0f00000000;
    add.u32 %u32v, %sb_m, %sa; ld.shared.f32 %mu, [%u32v];
    @%p_has max.f32 %gm, %gm, %mu;
    add.u32 %u, %u, 1;
    bra L_GQA8_MAX;

L_GQA8_COMB_INIT:
    mov.f32 %gl,  0f00000000;
    mov.f32 %go0, 0f00000000;
    mov.f32 %go1, 0f00000000;
    mov.f32 %go2, 0f00000000;
    mov.f32 %go3, 0f00000000;
    mov.u32 %u, 0;
L_GQA8_COMB:
    setp.ge.u32 %p_u_done, %u, 8;
    @%p_u_done bra L_GQA8_STORE;
    shl.b32 %sa, %u, 2;
    add.u32 %u32v, %sb_l, %sa; ld.shared.f32 %lu, [%u32v];
    setp.gt.f32 %p_has, %lu, 0f00000000;
    @!%p_has bra L_GQA8_COMB_NEXT;
    add.u32 %u32v, %sb_m, %sa; ld.shared.f32 %mu, [%u32v];
    sub.rn.f32 %diff, %mu, %gm;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %sc, %diff;
    fma.rn.f32 %gl, %lu, %sc, %gl;

    shl.b32 %sa, %u, 9;
    shl.b32 %u32v, %lane, 4;
    add.u32 %sa, %sa, %u32v;
    add.u32 %sa, %sb_o, %sa;
    ld.shared.v4.f32 {%uo0, %uo1, %uo2, %uo3}, [%sa];
    fma.rn.f32 %go0, %uo0, %sc, %go0;
    fma.rn.f32 %go1, %uo1, %sc, %go1;
    fma.rn.f32 %go2, %uo2, %sc, %go2;
    fma.rn.f32 %go3, %uo3, %sc, %go3;
L_GQA8_COMB_NEXT:
    add.u32 %u, %u, 1;
    bra L_GQA8_COMB;

L_GQA8_STORE:
    div.rn.f32 %go0, %go0, %gl;
    div.rn.f32 %go1, %go1, %gl;
    div.rn.f32 %go2, %go2, %gl;
    div.rn.f32 %go3, %go3, %gl;
    cvt.rn.bf16.f32 %bf, %go0; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go0, %u32v;
    cvt.rn.bf16.f32 %bf, %go1; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go1, %u32v;
    cvt.rn.bf16.f32 %bf, %go2; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go2, %u32v;
    cvt.rn.bf16.f32 %bf, %go3; mov.b16 %u16v, %bf; cvt.u32.u16 %u32v, %u16v; shl.b32 %u32v, %u32v, 16; mov.b32 %go3, %u32v;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_out, %off;
    st.global.v4.f32 [%addr], {%go0, %go1, %go2, %go3};

L_GQA8_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 5a. dflash2_topk16_part64_f32
// Partitioned exact deterministic top-K (K <= 16) over vocab V for R rows.
// Canonical tie-break: (val DESC, idx ASC).
// Grid: (64, R, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_topk16_part64_f32(
    .param .u64 p_logits,
    .param .u64 p_part_vals,
    .param .u64 p_part_ids,
    .param .u32 p_vocab,
    .param .u32 p_k
) {
    .shared .f32 s_v[128];
    .shared .u32 s_i[128];
    .shared .f32 s_pv;
    .shared .u32 s_pi;
    .reg .u64 %r_log, %r_pv, %r_pi, %row_base, %off, %addr;
    .reg .u32 %part, %row, %r_tid, %vocab, %kk, %stride, %start, %end, %i, %k, %s, %other_i, %best_i, %prev_i, %out_idx;
    .reg .u32 %sv_base, %si_base, %sv_me, %si_me, %sv_oth, %si_oth, %soff;
    .reg .f32 %v, %best_v, %other_v, %prev_v;
    .reg .pred %p_done, %p_ok, %p_lt, %p_eq, %p_gt_i, %p_better, %p_r_lt, %p_r_done, %p_t0, %p_k_done;

    ld.param.u64 %r_log, [p_logits];
    ld.param.u64 %r_pv, [p_part_vals];
    ld.param.u64 %r_pi, [p_part_ids];
    ld.param.u32 %vocab, [p_vocab];
    ld.param.u32 %kk, [p_k];

    mov.u32 %part, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    mov.u32 %r_tid, %tid.x;

    mov.u32 %sv_base, s_v;
    mov.u32 %si_base, s_i;
    shl.b32 %soff, %r_tid, 2;
    add.u32 %sv_me, %sv_base, %soff;
    add.u32 %si_me, %si_base, %soff;

    add.u32 %stride, %vocab, 63;
    shr.u32 %stride, %stride, 6;
    mul.lo.u32 %start, %part, %stride;
    add.u32 %end, %start, %stride;
    min.u32 %end, %end, %vocab;

    mul.wide.u32 %row_base, %row, %vocab;
    shl.b64 %row_base, %row_base, 2;
    add.u64 %row_base, %r_log, %row_base;

    mov.f32 %prev_v, 0f7F800000;
    mov.u32 %prev_i, 0;

    mov.u32 %k, 0;
L_TP_K:
    setp.ge.u32 %p_k_done, %k, %kk;
    @%p_k_done bra L_TP_END;

    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xffffffff;

    add.u32 %i, %start, %r_tid;
L_TP_SCAN:
    setp.ge.u32 %p_done, %i, %end;
    @%p_done bra L_TP_RED;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %row_base, %off;
    ld.global.f32 %v, [%addr];

    setp.lt.f32 %p_lt, %v, %prev_v;
    setp.eq.f32 %p_eq, %v, %prev_v;
    setp.gt.u32 %p_gt_i, %i, %prev_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_ok, %p_lt, %p_eq;
    @!%p_ok bra L_TP_NEXT;

    setp.gt.f32 %p_better, %v, %best_v;
    setp.eq.f32 %p_eq, %v, %best_v;
    setp.lt.u32 %p_gt_i, %i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %v;
    @%p_better mov.u32 %best_i, %i;

L_TP_NEXT:
    add.u32 %i, %i, 128;
    bra L_TP_SCAN;

L_TP_RED:
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
    bar.sync 0;

    mov.u32 %s, 64;
L_TP_TREE:
    setp.eq.u32 %p_r_done, %s, 0;
    @%p_r_done bra L_TP_COMMIT;
    setp.lt.u32 %p_r_lt, %r_tid, %s;
    @!%p_r_lt bra L_TP_SYNC;
    add.u32 %i, %r_tid, %s;
    shl.b32 %soff, %i, 2;
    add.u32 %sv_oth, %sv_base, %soff;
    add.u32 %si_oth, %si_base, %soff;
    ld.shared.f32 %other_v, [%sv_oth];
    ld.shared.u32 %other_i, [%si_oth];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
L_TP_SYNC:
    bar.sync 0;
    shr.u32 %s, %s, 1;
    bra L_TP_TREE;

L_TP_COMMIT:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_TP_BCAST;
    shl.b32 %out_idx, %row, 6;
    add.u32 %out_idx, %out_idx, %part;
    mul.lo.u32 %out_idx, %out_idx, %kk;
    add.u32 %out_idx, %out_idx, %k;
    mul.wide.u32 %off, %out_idx, 4;
    add.u64 %addr, %r_pv, %off;
    st.global.f32 [%addr], %best_v;
    add.u64 %addr, %r_pi, %off;
    st.global.u32 [%addr], %best_i;
    st.shared.f32 [s_pv], %best_v;
    st.shared.u32 [s_pi], %best_i;

L_TP_BCAST:
    bar.sync 0;
    ld.shared.f32 %prev_v, [s_pv];
    ld.shared.u32 %prev_i, [s_pi];
    add.u32 %k, %k, 1;
    bra L_TP_K;

L_TP_END:
    ret;
}

// -----------------------------------------------------------------------------
// 5b. dflash2_topk16_merge_f32
// Merges 64 * kk partitioned top-K candidates into exact global top-K per row.
// Grid: (R, 1, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_topk16_merge_f32(
    .param .u64 p_part_vals,
    .param .u64 p_part_ids,
    .param .u64 p_out_vals,
    .param .u64 p_out_ids,
    .param .u32 p_k
) {
    .shared .f32 s_v[128];
    .shared .u32 s_i[128];
    .shared .f32 s_pv;
    .shared .u32 s_pi;
    .reg .u64 %r_pv, %r_pi, %r_ov, %r_oi, %row_base_v, %row_base_i, %off, %addr;
    .reg .u32 %row, %r_tid, %kk, %n_cand, %j, %k, %s, %cid, %best_i, %other_i, %prev_i, %out_idx;
    .reg .u32 %sv_base, %si_base, %sv_me, %si_me, %sv_oth, %si_oth, %soff;
    .reg .f32 %v, %best_v, %other_v, %prev_v;
    .reg .pred %p_done, %p_valid, %p_ok, %p_lt, %p_eq, %p_gt_i, %p_better, %p_r_lt, %p_r_done, %p_t0, %p_k_done;

    ld.param.u64 %r_pv, [p_part_vals];
    ld.param.u64 %r_pi, [p_part_ids];
    ld.param.u64 %r_ov, [p_out_vals];
    ld.param.u64 %r_oi, [p_out_ids];
    ld.param.u32 %kk, [p_k];

    mov.u32 %row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shl.b32 %n_cand, %kk, 6;

    mov.u32 %sv_base, s_v;
    mov.u32 %si_base, s_i;
    shl.b32 %soff, %r_tid, 2;
    add.u32 %sv_me, %sv_base, %soff;
    add.u32 %si_me, %si_base, %soff;

    mul.wide.u32 %off, %row, %n_cand;
    shl.b64 %off, %off, 2;
    add.u64 %row_base_v, %r_pv, %off;
    add.u64 %row_base_i, %r_pi, %off;

    mov.f32 %prev_v, 0f7F800000;
    mov.u32 %prev_i, 0;

    mov.u32 %k, 0;
L_TM_K:
    setp.ge.u32 %p_k_done, %k, %kk;
    @%p_k_done bra L_TM_END;

    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xffffffff;

    mov.u32 %j, %r_tid;
L_TM_SCAN:
    setp.ge.u32 %p_done, %j, %n_cand;
    @%p_done bra L_TM_RED;

    mul.wide.u32 %off, %j, 4;
    add.u64 %addr, %row_base_i, %off;
    ld.global.u32 %cid, [%addr];
    setp.ne.u32 %p_valid, %cid, 0xffffffff;
    @!%p_valid bra L_TM_NEXT;

    add.u64 %addr, %row_base_v, %off;
    ld.global.f32 %v, [%addr];

    setp.lt.f32 %p_lt, %v, %prev_v;
    setp.eq.f32 %p_eq, %v, %prev_v;
    setp.gt.u32 %p_gt_i, %cid, %prev_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_ok, %p_lt, %p_eq;
    @!%p_ok bra L_TM_NEXT;

    setp.gt.f32 %p_better, %v, %best_v;
    setp.eq.f32 %p_eq, %v, %best_v;
    setp.lt.u32 %p_gt_i, %cid, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %v;
    @%p_better mov.u32 %best_i, %cid;

L_TM_NEXT:
    add.u32 %j, %j, 128;
    bra L_TM_SCAN;

L_TM_RED:
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
    bar.sync 0;

    mov.u32 %s, 64;
L_TM_TREE:
    setp.eq.u32 %p_r_done, %s, 0;
    @%p_r_done bra L_TM_COMMIT;
    setp.lt.u32 %p_r_lt, %r_tid, %s;
    @!%p_r_lt bra L_TM_SYNC;
    add.u32 %j, %r_tid, %s;
    shl.b32 %soff, %j, 2;
    add.u32 %sv_oth, %sv_base, %soff;
    add.u32 %si_oth, %si_base, %soff;
    ld.shared.f32 %other_v, [%sv_oth];
    ld.shared.u32 %other_i, [%si_oth];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
L_TM_SYNC:
    bar.sync 0;
    shr.u32 %s, %s, 1;
    bra L_TM_TREE;

L_TM_COMMIT:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_TM_BCAST;
    mul.lo.u32 %out_idx, %row, %kk;
    add.u32 %out_idx, %out_idx, %k;
    mul.wide.u32 %off, %out_idx, 4;
    add.u64 %addr, %r_ov, %off;
    st.global.f32 [%addr], %best_v;
    add.u64 %addr, %r_oi, %off;
    st.global.u32 [%addr], %best_i;
    st.shared.f32 [s_pv], %best_v;
    st.shared.u32 [s_pi], %best_i;

L_TM_BCAST:
    bar.sync 0;
    ld.shared.f32 %prev_v, [s_pv];
    ld.shared.u32 %prev_i, [s_pi];
    add.u32 %k, %k, 1;
    bra L_TM_K;

L_TM_END:
    ret;
}

// -----------------------------------------------------------------------------
// 6. dflash2_selector_walk_f32
// CandidateSelector rank-256 bilinear edge scoring + greedy walk across n_steps
// (7) positions in a single CUDA-Graph-safe launch with zero host sync.
// Grid: (B, 1, 1), Block: 256 (1 thread per selector rank r in 0..255).
// -----------------------------------------------------------------------------
.visible .entry dflash2_selector_walk_f32(
    .param .u64 p_sel_h,
    .param .u64 p_cand_ids,
    .param .u64 p_unary,
    .param .u64 p_pred_cb_bf16,
    .param .u64 p_succ_cb_bf16,
    .param .u64 p_anchor_ids,
    .param .u64 p_draft_out,
    .param .u32 p_n_steps,
    .param .u32 p_top_k
) {
    .shared .f32 s_warp[8];
    .shared .u32 s_prev_tok;
    .reg .u64 %r_sh, %r_cid, %r_un, %r_pcb, %r_scb, %r_anc, %r_out, %off, %addr;
    .reg .u32 %b, %r, %lane, %warp, %n_steps, %top_k, %s, %c, %row, %prev_tok, %cid, %best_c, %chosen, %u32v, %sbase, %saddr;
    .reg .u16 %u16v;
    .reg .f32 %sh_v, %pv, %p_vec, %sv, %prod, %tmp, %dot, %un_v, %score, %best_score;
    .reg .pred %p_t0, %p_l0, %p_s_done, %p_c_done, %p_gt;

    ld.param.u64 %r_sh, [p_sel_h];
    ld.param.u64 %r_cid, [p_cand_ids];
    ld.param.u64 %r_un, [p_unary];
    ld.param.u64 %r_pcb, [p_pred_cb_bf16];
    ld.param.u64 %r_scb, [p_succ_cb_bf16];
    ld.param.u64 %r_anc, [p_anchor_ids];
    ld.param.u64 %r_out, [p_draft_out];
    ld.param.u32 %n_steps, [p_n_steps];
    ld.param.u32 %top_k, [p_top_k];

    mov.u32 %b, %ctaid.x;
    mov.u32 %r, %tid.x;
    and.b32 %lane, %r, 31;
    shr.u32 %warp, %r, 5;
    setp.eq.u32 %p_t0, %r, 0;
    setp.eq.u32 %p_l0, %lane, 0;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2;
    add.u32 %saddr, %sbase, %saddr;

    @%p_t0 bra L_SW_INIT;
    bra L_SW_WAIT0;
L_SW_INIT:
    mul.wide.u32 %off, %b, 4;
    add.u64 %addr, %r_anc, %off;
    ld.global.u32 %prev_tok, [%addr];
    st.shared.u32 [s_prev_tok], %prev_tok;
L_SW_WAIT0:
    bar.sync 0;

    mov.u32 %s, 0;
L_SW_STEP:
    setp.ge.u32 %p_s_done, %s, %n_steps;
    @%p_s_done bra L_SW_END;

    ld.shared.u32 %prev_tok, [s_prev_tok];
    mul.lo.u32 %row, %b, %n_steps;
    add.u32 %row, %row, %s;

    shl.b32 %u32v, %row, 8;
    add.u32 %u32v, %u32v, %r;
    mul.wide.u32 %off, %u32v, 4;
    add.u64 %addr, %r_sh, %off;
    ld.global.f32 %sh_v, [%addr];

    mul.wide.u32 %off, %prev_tok, 512;
    cvt.u64.u32 %addr, %r;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %r_pcb, %addr;
    add.u64 %addr, %addr, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %pv, %u32v;

    mul.rn.f32 %p_vec, %pv, %sh_v;

    mov.f32 %best_score, 0fFF800000;
    mov.u32 %best_c, 0;

    mov.u32 %c, 0;
L_SW_CAND:
    setp.ge.u32 %p_c_done, %c, %top_k;
    @%p_c_done bra L_SW_CHOOSE;

    mul.lo.u32 %u32v, %row, %top_k;
    add.u32 %u32v, %u32v, %c;
    mul.wide.u32 %off, %u32v, 4;
    add.u64 %addr, %r_cid, %off;
    ld.global.u32 %cid, [%addr];
    add.u64 %addr, %r_un, %off;
    ld.global.f32 %un_v, [%addr];

    mul.wide.u32 %off, %cid, 512;
    cvt.u64.u32 %addr, %r;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %r_scb, %addr;
    add.u64 %addr, %addr, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %sv, %u32v;

    mul.rn.f32 %prod, %p_vec, %sv;
    shfl.sync.bfly.b32 %tmp, %prod, 16, 31, 0xffffffff;
    add.rn.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 8, 31, 0xffffffff;
    add.rn.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 4, 31, 0xffffffff;
    add.rn.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 2, 31, 0xffffffff;
    add.rn.f32 %prod, %prod, %tmp;
    shfl.sync.bfly.b32 %tmp, %prod, 1, 31, 0xffffffff;
    add.rn.f32 %prod, %prod, %tmp;

    @%p_l0 st.shared.f32 [%saddr], %prod;
    bar.sync 0;

    ld.shared.f32 %dot, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 16];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 20];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 24];
    add.rn.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [s_warp + 28];
    add.rn.f32 %dot, %dot, %tmp;

    add.rn.f32 %score, %un_v, %dot;
    setp.gt.f32 %p_gt, %score, %best_score;
    @%p_gt mov.f32 %best_score, %score;
    @%p_gt mov.u32 %best_c, %c;

    add.u32 %c, %c, 1;
    bra L_SW_CAND;

L_SW_CHOOSE:
    @!%p_t0 bra L_SW_STEP_SYNC;
    mul.lo.u32 %u32v, %row, %top_k;
    add.u32 %u32v, %u32v, %best_c;
    mul.wide.u32 %off, %u32v, 4;
    add.u64 %addr, %r_cid, %off;
    ld.global.u32 %chosen, [%addr];

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %r_out, %off;
    st.global.u32 [%addr], %chosen;
    st.shared.u32 [s_prev_tok], %chosen;

L_SW_STEP_SYNC:
    bar.sync 0;
    add.u32 %s, %s, 1;
    bra L_SW_STEP;

L_SW_END:
    ret;
}

// -----------------------------------------------------------------------------
// 7. dflash2_rmsnorm_bf16w_f32
// RMSNorm with BF16 weights (`w: BF16 [dim]`) and optional BF16 output rounding.
// Used for `hidden_norm`, `input_layernorm`, `post_attention_layernorm`, `norm`.
// Grid: (num_rows, 1, 1), Block: 256 (dim = 2048 -> 8 elements per thread).
// -----------------------------------------------------------------------------
.visible .entry dflash2_rmsnorm_bf16w_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .u32 p_round_bf16
) {
    .shared .f32 s_warp[8];
    .reg .u64 %r_x, %r_w, %r_o, %row_base, %off, %addr;
    .reg .u32 %row, %r_tid, %lane, %warp, %dim, %rbf, %c, %u32v, %sbase, %saddr;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %eps, %x, %sq, %tmp, %sum, %fdim, %mean, %inv, %nr, %w, %y;
    .reg .pred %p_done, %p_l0, %p_rbf;

    ld.param.u64 %r_x, [p_x];
    ld.param.u64 %r_w, [p_w_bf16];
    ld.param.u64 %r_o, [p_out];
    ld.param.u32 %dim, [p_dim];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %rbf, [p_round_bf16];

    mov.u32 %row, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    mul.wide.u32 %row_base, %row, %dim;
    shl.b64 %row_base, %row_base, 2;

    mov.f32 %sq, 0f00000000;
    mov.u32 %c, %r_tid;
L_RN_SUM:
    setp.ge.u32 %p_done, %c, %dim;
    @%p_done bra L_RN_RED;
    mul.wide.u32 %off, %c, 4;
    add.u64 %addr, %r_x, %row_base;
    add.u64 %addr, %addr, %off;
    ld.global.f32 %x, [%addr];
    fma.rn.f32 %sq, %x, %x, %sq;
    add.u32 %c, %c, 256;
    bra L_RN_SUM;

L_RN_RED:
    shfl.sync.bfly.b32 %tmp, %sq, 16, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 8, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 4, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 2, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;
    shfl.sync.bfly.b32 %tmp, %sq, 1, 31, 0xffffffff;
    add.rn.f32 %sq, %sq, %tmp;

    mov.u32 %sbase, s_warp;
    shl.b32 %saddr, %warp, 2;
    add.u32 %saddr, %sbase, %saddr;
    setp.eq.u32 %p_l0, %lane, 0;
    @%p_l0 st.shared.f32 [%saddr], %sq;
    bar.sync 0;

    ld.shared.f32 %sum, [s_warp + 0];
    ld.shared.f32 %tmp, [s_warp + 4];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 8];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 12];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 16];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 20];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 24];
    add.rn.f32 %sum, %sum, %tmp;
    ld.shared.f32 %tmp, [s_warp + 28];
    add.rn.f32 %sum, %sum, %tmp;

    cvt.rn.f32.u32 %fdim, %dim;
    div.rn.f32 %mean, %sum, %fdim;
    add.rn.f32 %mean, %mean, %eps;
    rsqrt.approx.f32 %inv, %mean;
    mul.rn.f32 %nr, %inv, %inv;
    mul.rn.f32 %nr, %nr, %mean;
    sub.rn.f32 %nr, 0f40400000, %nr;
    mul.rn.f32 %nr, %nr, 0f3f000000;
    mul.rn.f32 %inv, %inv, %nr;

    setp.ne.u32 %p_rbf, %rbf, 0;
    mov.u32 %c, %r_tid;
L_RN_OUT:
    setp.ge.u32 %p_done, %c, %dim;
    @%p_done bra L_RN_END;
    mul.wide.u32 %off, %c, 4;
    add.u64 %addr, %r_x, %row_base;
    add.u64 %addr, %addr, %off;
    ld.global.f32 %x, [%addr];

    mul.wide.u32 %off, %c, 2;
    add.u64 %addr, %r_w, %off;
    ld.global.u16 %u16v, [%addr];
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %w, %u32v;

    mul.rn.f32 %y, %x, %inv;
    mul.rn.f32 %y, %y, %w;
    @!%p_rbf bra L_RN_ST;
    cvt.rn.bf16.f32 %bf, %y;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %y, %u32v;
L_RN_ST:
    mul.wide.u32 %off, %c, 4;
    add.u64 %addr, %r_o, %row_base;
    add.u64 %addr, %addr, %off;
    st.global.f32 [%addr], %y;
    add.u32 %c, %c, 256;
    bra L_RN_OUT;

L_RN_END:
    ret;
}

// -----------------------------------------------------------------------------
// 8. dflash2_res_add_bf16_round_f32
// In-place residual add `res[i] = bf16_round(res[i] + delta[i])` to match the
// BF16 draft model residual stream with zero drift across 5 layers.
// Grid: ((n + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_res_add_bf16_round_f32(
    .param .u64 p_res,
    .param .u64 p_delta,
    .param .u32 p_n
) {
    .reg .u64 %r_res, %r_del, %off, %addr_r, %addr_d;
    .reg .u32 %r_cta, %r_tid, %idx, %n, %u32v;
    .reg .u16 %u16v;
    .reg .b16 %bf;
    .reg .f32 %a, %b, %s;
    .reg .pred %p_oob;

    ld.param.u64 %r_res, [p_res];
    ld.param.u64 %r_del, [p_delta];
    ld.param.u32 %n, [p_n];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %n;
    @%p_oob bra L_RA_END;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr_r, %r_res, %off;
    add.u64 %addr_d, %r_del, %off;
    ld.global.f32 %a, [%addr_r];
    ld.global.f32 %b, [%addr_d];
    add.rn.f32 %s, %a, %b;
    cvt.rn.bf16.f32 %bf, %s;
    mov.b16 %u16v, %bf;
    cvt.u32.u16 %u32v, %u16v;
    shl.b32 %u32v, %u32v, 16;
    mov.b32 %s, %u32v;
    st.global.f32 [%addr_r], %s;

L_RA_END:
    ret;
}

// -----------------------------------------------------------------------------
// 9. dflash2_extract_sample_rows_f32
// Extracts query positions 1..block_size-1 (7 rows per stream) from `src`
// (F32 [B * block_size, 2048]) into `dst` (F32 [B * (block_size - 1), 2048]).
// Grid: ((B * (block_size - 1) * 2048 + 255) / 256, 1, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_extract_sample_rows_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_b,
    .param .u32 p_block_size
) {
    .reg .u64 %r_src, %r_dst, %off, %addr;
    .reg .u32 %r_cta, %r_tid, %idx, %b, %bs, %n_steps, %tot_rows, %tot, %drow, %col, %stream, %step, %srow, %sidx;
    .reg .f32 %v;
    .reg .pred %p_oob;

    ld.param.u64 %r_src, [p_src];
    ld.param.u64 %r_dst, [p_dst];
    ld.param.u32 %b, [p_b];
    ld.param.u32 %bs, [p_block_size];

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta, 256, %r_tid;
    sub.u32 %n_steps, %bs, 1;
    mul.lo.u32 %tot_rows, %b, %n_steps;
    shl.b32 %tot, %tot_rows, 11;
    setp.ge.u32 %p_oob, %idx, %tot;
    @%p_oob bra L_EX_END;

    shr.u32 %drow, %idx, 11;
    and.b32 %col, %idx, 2047;
    div.u32 %stream, %drow, %n_steps;
    rem.u32 %step, %drow, %n_steps;
    mul.lo.u32 %srow, %stream, %bs;
    add.u32 %srow, %srow, %step;
    add.u32 %srow, %srow, 1;
    shl.b32 %sidx, %srow, 11;
    add.u32 %sidx, %sidx, %col;

    mul.wide.u32 %off, %sidx, 4;
    add.u64 %addr, %r_src, %off;
    ld.global.f32 %v, [%addr];

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %r_dst, %off;
    st.global.f32 [%addr], %v;

L_EX_END:
    ret;
}

"#;
