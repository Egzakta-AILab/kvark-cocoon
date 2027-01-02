//! Generic `ModelSpec` BlockEngine Paged GQA PTX kernels (`Factory F3`).
//!
//! Supports arbitrary `head_dim <= 256` (even), optional per-head BF16 Q/K RMSNorm
//! (standard `w` or unit-offset `1 + w`), split-half NeoX RoPE (`rot_half`),
//! 64-token `PagedKvPool` BF16 storage, causal + sliding-window attention,
//! and strictly canonical `0-ULP` batch-invariant reduction (`B = 1..=64`).
//!
//! Formal bounds and occupancy are machine-checked in `proofs/block_engine_f3_safety.lean`.

pub const PTX_BLOCK_GQA_SRC: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. block_gqa_prep_paged_f32
//    Grid:  (nq + 2*nkv, m, 1)
//    Block: 128 threads (4 warps; covers half_d = head_dim / 2 <= 128)
//    SMEM:  16 bytes (4 warps * 4 bytes)
// ============================================================================
.visible .entry block_gqa_prep_paged_f32(
    .param .u64 p_q_in,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qn,
    .param .u64 p_kn,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_rot_half,
    .param .f32 p_eps,
    .param .u32 p_unit_offset,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[4];
    .reg .u64 %pqin, %pkin, %pvin, %pqn, %pkn, %pcos, %psin, %pqout;
    .reg .u64 %pkp, %pvp, %pbt, %psids, %ppos;
    .reg .u64 %src_base, %dst_q, %norm_base, %pool_base, %off, %addr, %sptr, %soff, %elem_base;
    .reg .u32 %tx, %blk, %m, %max_blks, %nq, %nkv, %hd, %half_d, %rot_h, %unit_off, %batched;
    .reg .u32 %sid, %pos, %hidx, %kind, %lane, %warp, %mask, %j1, %tot_q, %tot_kv, %ridx;
    .reg .u32 %blk_idx, %tok_in_blk, %phys_blk, %bt_idx, %row_idx, %bf0, %bf1, %u0, %u1, %lsb;
    .reg .f32 %eps, %v0, %v1, %ss, %o, %inv, %hf, %w0, %w1, %c, %s, %r0, %r1, %neg_s;
    .reg .u16 %w16, %b0, %b1;
    .reg .pred %p, %p_act, %p_rot, %p_isq, %p_isk, %p_bat, %p_norm, %p_unit;

    ld.param.u64 %pqin, [p_q_in];
    ld.param.u64 %pkin, [p_k_in];
    ld.param.u64 %pvin, [p_v_in];
    ld.param.u64 %pqn, [p_qn];
    ld.param.u64 %pkn, [p_kn];
    ld.param.u64 %pcos, [p_cos];
    ld.param.u64 %psin, [p_sin];
    ld.param.u64 %pqout, [p_q_out];
    ld.param.u64 %pkp, [p_k_pool];
    ld.param.u64 %pvp, [p_v_pool];
    ld.param.u64 %pbt, [p_block_tables];
    ld.param.u64 %psids, [p_slot_ids];
    ld.param.u64 %ppos, [p_pos_arr];
    ld.param.u32 %max_blks, [p_max_blocks];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %rot_h, [p_rot_half];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %unit_off, [p_unit_offset];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    shr.b32 %half_d, %hd, 1;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_BP_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_BP_META_DONE;
L_BP_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_BP_META_DONE:

    // Classify CTA: kind=0 (Q), kind=1 (K), kind=2 (V)
    setp.lt.u32 %p_isq, %blk, %nq;
    @%p_isq bra L_BP_IS_Q;
    sub.u32 %hidx, %blk, %nq;
    setp.lt.u32 %p_isk, %hidx, %nkv;
    @%p_isk bra L_BP_IS_K;

    // V head
    mov.u32 %kind, 2;
    sub.u32 %hidx, %hidx, %nkv;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %m, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pvin, %off;
    mov.u64 %norm_base, 0;
    mov.u64 %pool_base, %pvp;
    bra L_BP_LOAD;

L_BP_IS_Q:
    mov.u32 %kind, 0;
    mov.u32 %hidx, %blk;
    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pqin, %off;
    add.u64 %dst_q, %pqout, %off;
    mov.u64 %norm_base, %pqn;
    mov.u64 %pool_base, 0;
    bra L_BP_LOAD;

L_BP_IS_K:
    mov.u32 %kind, 1;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %m, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pkin, %off;
    mov.u64 %norm_base, %pkn;
    mov.u64 %pool_base, %pkp;

L_BP_LOAD:
    setp.lt.u32 %p_act, %tx, %half_d;
    mov.f32 %v0, 0f00000000;
    mov.f32 %v1, 0f00000000;
    mov.f32 %ss, 0f00000000;
    add.u32 %j1, %tx, %half_d;
    @!%p_act bra L_BP_CHECK_NORM;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v0, [%addr];
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v1, [%addr];

L_BP_CHECK_NORM:
    // CTA-uniform branch: optional per-head Q/K RMSNorm
    setp.ne.u64 %p_norm, %norm_base, 0;
    @!%p_norm bra L_BP_NORM_DONE;

    @%p_act fma.rn.f32 %ss, %v0, %v0, %ss;
    @%p_act fma.rn.f32 %ss, %v1, %v1, %ss;

    mov.u32 %mask, 0xffffffff;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, %mask; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, %mask;  add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, %mask;  add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, %mask;  add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, %mask;  add.rn.f32 %ss, %ss, %o;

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
    @!%p bra L_BP_BCAST_INV;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %hd;
    div.rn.f32 %ss, %ss, %hf;
    add.rn.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    div.rn.f32 %inv, 0f3f800000, %ss;
    st.shared.f32 [smem + 0], %inv;
L_BP_BCAST_INV:
    bar.sync 0;
    @!%p_act bra L_BP_NORM_DONE;
    ld.shared.f32 %inv, [smem + 0];
    mul.rn.f32 %v0, %v0, %inv;
    mul.rn.f32 %v1, %v1, %inv;

    mul.wide.u32 %off, %tx, 2;
    add.u64 %addr, %norm_base, %off;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf0, %w16; shl.b32 %bf0, %bf0, 16; mov.b32 %w0, %bf0;
    mul.wide.u32 %off, %j1, 2;
    add.u64 %addr, %norm_base, %off;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf1, %w16; shl.b32 %bf1, %bf1, 16; mov.b32 %w1, %bf1;

    setp.ne.u32 %p_unit, %unit_off, 0;
    @%p_unit add.rn.f32 %w0, %w0, 0f3f800000;
    @%p_unit add.rn.f32 %w1, %w1, 0f3f800000;

    mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %v1, %w1;

L_BP_NORM_DONE:
    @!%p_act bra L_BP_EXIT;

    // V head: no RoPE -> store BF16 directly into paged V pool
    setp.eq.u32 %p, %kind, 2;
    @%p bra L_BP_STORE_KV;

    // Split-half NeoX RoPE for tx < rot_half
    setp.lt.u32 %p_rot, %tx, %rot_h;
    @!%p_rot bra L_BP_ROPE_DONE;
    mul.lo.u32 %ridx, %pos, %rot_h;
    add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pcos, %off;
    ld.global.f32 %c, [%addr];
    add.u64 %addr, %psin, %off;
    ld.global.f32 %s, [%addr];
    mul.rn.f32 %r0, %v0, %c;
    neg.f32 %neg_s, %s;
    fma.rn.f32 %r0, %v1, %neg_s, %r0;
    mul.rn.f32 %r1, %v1, %c;
    fma.rn.f32 %r1, %v0, %s, %r1;
    mov.f32 %v0, %r0;
    mov.f32 %v1, %r1;

L_BP_ROPE_DONE:
    setp.eq.u32 %p, %kind, 0;
    @!%p bra L_BP_STORE_KV;
    // Store Q F32
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %dst_q, %off;
    st.global.f32 [%addr], %v0;
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %dst_q, %off;
    st.global.f32 [%addr], %v1;
    ret;

L_BP_STORE_KV:
    // Paged KV lookup: phys_blk = block_tables[sid * max_blocks + (pos >> 6)]
    shr.b32 %blk_idx, %pos, 6;
    and.b32 %tok_in_blk, %pos, 63;
    mad.lo.u32 %bt_idx, %sid, %max_blks, %blk_idx;
    mul.wide.u32 %off, %bt_idx, 4;
    add.u64 %addr, %pbt, %off;
    ld.global.u32 %phys_blk, [%addr];

    shl.b32 %row_idx, %phys_blk, 6;
    add.u32 %row_idx, %row_idx, %tok_in_blk;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.wide.u32 %elem_base, %row_idx, %tot_kv;
    mul.lo.u32 %ridx, %hidx, %hd;
    cvt.u64.u32 %off, %ridx;
    add.u64 %elem_base, %elem_base, %off;

    // F32 -> BF16 round-to-nearest-even
    mov.b32 %u0, %v0;
    shr.b32 %lsb, %u0, 16; and.b32 %lsb, %lsb, 1;
    add.u32 %u0, %u0, 32767; add.u32 %u0, %u0, %lsb; shr.b32 %u0, %u0, 16;
    cvt.u16.u32 %b0, %u0;

    mov.b32 %u1, %v1;
    shr.b32 %lsb, %u1, 16; and.b32 %lsb, %lsb, 1;
    add.u32 %u1, %u1, 32767; add.u32 %u1, %u1, %lsb; shr.b32 %u1, %u1, 16;
    cvt.u16.u32 %b1, %u1;

    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %pool_base, %addr;
    st.global.u16 [%addr], %b0;

    cvt.u64.u32 %off, %j1;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 1;
    add.u64 %addr, %pool_base, %addr;
    st.global.u16 [%addr], %b1;

L_BP_EXIT:
    ret;
}

// ============================================================================
// 2. block_gqa_paged_attn_f32
//    Grid:  (nq, m, 1)
//    Block: 256 threads (8 warps; covers arbitrary head_dim <= 256)
//    SMEM:  32 bytes (8 warps * 4 bytes)
//    Order: Strictly canonical sequential t = t_start..t_end and warp 0..7
//           reduction for 0-ULP batch invariance across B = 1..64.
// ============================================================================
.visible .entry block_gqa_paged_attn_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_out,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_window,
    .param .f32 p_scale,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pq, %pkp, %pvp, %pbt, %psids, %ppos, %pout;
    .reg .u64 %off, %addr, %sptr, %soff, %elem_idx, %q_addr, %o_addr;
    .reg .u32 %tx, %hq, %m, %max_blks, %nq, %nkv, %hd, %win, %batched;
    .reg .u32 %sid, %pos, %grp, %hkv, %t, %t_end, %t_start, %lane, %warp, %mask;
    .reg .u32 %tot_q, %tot_kv, %ridx, %blk_idx, %tok_in_blk, %bt_idx, %phys_blk, %row_idx, %bf;
    .reg .f32 %scale, %q0, %k0, %v0, %acc, %dot, %o, %m_cur, %l_cur, %m_new, %alpha, %w, %diff, %inv_l;
    .reg .u16 %u16;
    .reg .pred %p, %p_act, %p_bat, %p_win;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pkp, [p_k_pool];
    ld.param.u64 %pvp, [p_v_pool];
    ld.param.u64 %pbt, [p_block_tables];
    ld.param.u64 %psids, [p_slot_ids];
    ld.param.u64 %ppos, [p_pos_arr];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %max_blks, [p_max_blocks];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %win, [p_window];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_BA_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_BA_META_DONE;
L_BA_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_BA_META_DONE:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hq, %hd, %ridx;
    add.u32 %ridx, %ridx, %tx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %q_addr, %pq, %off;
    add.u64 %o_addr, %pout, %off;

    setp.lt.u32 %p_act, %tx, %hd;
    mov.f32 %q0, 0f00000000;
    @%p_act ld.global.f32 %q0, [%q_addr];

    mul.lo.u32 %tot_kv, %nkv, %hd;

    // Causal + optional sliding-window range [t_start, t_end)
    add.u32 %t_end, %pos, 1;
    mov.u32 %t_start, 0;
    setp.gt.u32 %p_win, %win, 0;
    @!%p_win bra L_BA_NO_WIN;
    setp.gt.u32 %p, %t_end, %win;
    @%p sub.u32 %t_start, %t_end, %win;
L_BA_NO_WIN:

    mov.f32 %acc, 0f00000000;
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
L_BA_LOOP:
    setp.ge.u32 %p, %t, %t_end;
    @%p bra L_BA_DONE;

    shr.b32 %blk_idx, %t, 6;
    and.b32 %tok_in_blk, %t, 63;
    mad.lo.u32 %bt_idx, %sid, %max_blks, %blk_idx;
    mul.wide.u32 %off, %bt_idx, 4;
    add.u64 %addr, %pbt, %off;
    ld.global.u32 %phys_blk, [%addr];

    shl.b32 %row_idx, %phys_blk, 6;
    add.u32 %row_idx, %row_idx, %tok_in_blk;
    mul.wide.u32 %elem_idx, %row_idx, %tot_kv;
    mad.lo.u32 %ridx, %hkv, %hd, %tx;
    cvt.u64.u32 %off, %ridx;
    add.u64 %elem_idx, %elem_idx, %off;
    shl.b64 %elem_idx, %elem_idx, 1;

    mov.f32 %k0, 0f00000000;
    @%p_act add.u64 %addr, %pkp, %elem_idx;
    @%p_act ld.global.u16 %u16, [%addr];
    @%p_act cvt.u32.u16 %bf, %u16;
    @%p_act shl.b32 %bf, %bf, 16;
    @%p_act mov.b32 %k0, %bf;

    mul.rn.f32 %dot, %q0, %k0;

    shfl.sync.bfly.b32 %o, %dot, 16, 31, %mask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %mask;  add.rn.f32 %dot, %dot, %o;

    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_BA_BCAST;
    ld.shared.f32 %dot, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 16]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 20]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 24]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 28]; add.rn.f32 %dot, %dot, %o;
    mul.rn.f32 %dot, %dot, %scale;
    st.shared.f32 [smem + 0], %dot;
L_BA_BCAST:
    bar.sync 0;
    ld.shared.f32 %dot, [smem + 0];

    max.f32 %m_new, %m_cur, %dot;
    sub.rn.f32 %diff, %m_cur, %m_new;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b; // log2(e)
    ex2.approx.f32 %alpha, %diff;
    sub.rn.f32 %diff, %dot, %m_new;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %w, %diff;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %w;
    mov.f32 %m_cur, %m_new;

    mov.f32 %v0, 0f00000000;
    @%p_act add.u64 %addr, %pvp, %elem_idx;
    @%p_act ld.global.u16 %u16, [%addr];
    @%p_act cvt.u32.u16 %bf, %u16;
    @%p_act shl.b32 %bf, %bf, 16;
    @%p_act mov.b32 %v0, %bf;

    mul.rn.f32 %acc, %acc, %alpha;
    fma.rn.f32 %acc, %w, %v0, %acc;

    add.u32 %t, %t, 1;
    bra L_BA_LOOP;

L_BA_DONE:
    div.rn.f32 %inv_l, 0f3f800000, %l_cur;
    mul.rn.f32 %acc, %acc, %inv_l;
    @%p_act st.global.f32 [%o_addr], %acc;
    ret;
}

// ============================================================================
// 3. block_mul_sigmoid_f32
//    In-place attention output gating: y[i] *= sigmoid(gate[i]) in IEEE F32.
//    Grid:  ((n + 255) / 256, 1, 1), Block: 256 threads, SMEM: 0 bytes.
//    Verified with ptxas -arch=sm_90 -v (18 regs, 0 spills) + Lean 4.
// ============================================================================
.visible .entry block_mul_sigmoid_f32(
    .param .u64 p_y,
    .param .u64 p_gate,
    .param .u32 p_n
) {
    .reg .u64 %py, %pg, %off;
    .reg .u32 %bid, %tx, %idx, %n;
    .reg .f32 %y, %g, %ag, %e, %den, %sig, %alt;
    .reg .pred %p, %pneg;

    ld.param.u64 %py, [p_y];
    ld.param.u64 %pg, [p_gate];
    ld.param.u32 %n, [p_n];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %idx, %bid, 256, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_MS_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %py, %py, %off;
    add.u64 %pg, %pg, %off;
    ld.global.f32 %y, [%py];
    ld.global.f32 %g, [%pg];

    abs.f32 %ag, %g;
    mul.rn.f32 %e, %ag, 0fbfb8aa3b;
    ex2.approx.f32 %e, %e;
    add.rn.f32 %den, 0f3f800000, %e;
    setp.lt.f32 %pneg, %g, 0f00000000;
    selp.f32 %alt, %e, 0f3f800000, %pneg;
    div.rn.f32 %sig, %alt, %den;
    mul.rn.f32 %y, %y, %sig;
    st.global.f32 [%py], %y;
L_MS_EXIT:
    ret;
}

// ============================================================================
// 4. block_softcap_scale_mask_f32
//    Fused F32 output multiplier + tanh softcap + `-inf` masking for padded
//    vocabulary columns `[real_v, pad_v)`.
//    Grid:  ((pad_v + 255) / 256, m, 1), Block: 256 threads, SMEM: 0 bytes.
//    Verified with ptxas -arch=sm_90 -v (17 regs, 0 spills) + Lean 4.
// ============================================================================
.visible .entry block_softcap_scale_mask_f32(
    .param .u64 p_x,
    .param .f32 p_mult,
    .param .f32 p_cap,
    .param .u32 p_real_v,
    .param .u32 p_pad_v
) {
    .reg .u64 %px, %off;
    .reg .u32 %bid, %row, %tx, %col, %rv, %pv, %idx;
    .reg .f32 %mult, %cap, %v, %z, %az, %e, %num, %den, %t, %nt;
    .reg .pred %p, %pmask, %pcap, %pneg;

    ld.param.u64 %px, [p_x];
    ld.param.f32 %mult, [p_mult];
    ld.param.f32 %cap, [p_cap];
    ld.param.u32 %rv, [p_real_v];
    ld.param.u32 %pv, [p_pad_v];

    mov.u32 %bid, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    mov.u32 %tx, %tid.x;
    mad.lo.u32 %col, %bid, 256, %tx;
    setp.ge.u32 %p, %col, %pv;
    @%p bra L_SM_EXIT;

    mad.lo.u32 %idx, %row, %pv, %col;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %px, %px, %off;

    setp.ge.u32 %pmask, %col, %rv;
    @%pmask bra L_SM_NEGINF;

    ld.global.f32 %v, [%px];
    mul.rn.f32 %v, %v, %mult;
    setp.gt.f32 %pcap, %cap, 0f00000000;
    @!%pcap bra L_SM_STORE;

    div.rn.f32 %z, %v, %cap;
    abs.f32 %az, %z;
    mul.rn.f32 %e, %az, 0fc038aa3b;
    ex2.approx.f32 %e, %e;
    sub.rn.f32 %num, 0f3f800000, %e;
    add.rn.f32 %den, 0f3f800000, %e;
    div.rn.f32 %t, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %t;
    selp.f32 %t, %nt, %t, %pneg;
    mul.rn.f32 %v, %t, %cap;
L_SM_STORE:
    st.global.f32 [%px], %v;
    ret;
L_SM_NEGINF:
    st.global.u32 [%px], 0xff800000;
L_SM_EXIT:
    ret;
}

.visible .entry block_gqa_paged_attn_splitkv_hd128_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_window,
    .param .f32 p_scale,
    .param .u32 p_batched
) {
    .reg .u64 %pq, %pkp, %pvp, %pbt, %psids, %ppos, %pml, %ppo;
    .reg .u64 %off, %addr, %elem, %kv_row_stride_b, %base_k, %base_v;
    .reg .u32 %tx, %warp, %lane, %hq, %m, %split, %col;
    .reg .u32 %max_blks, %nq, %nkv, %win, %batched;
    .reg .u32 %sid, %pos, %grp, %hkv, %t, %t_end, %t_start;
    .reg .u32 %blk_idx, %prev_blk, %tok_in_blk, %phys_blk, %bt_idx;
    .reg .u32 %tot_kv, %row_idx, %slot_idx, %kraw0, %kraw1, %vraw0, %vraw1, %u0, %u1, %u2, %u3;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %dot, %tmp, %m_cur, %l_cur, %m_new, %d_old, %d_new, %alpha, %w;
    .reg .pred %p, %p_bat, %p_win, %p_same_blk, %p_l0;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pkp, [p_k_pool];
    ld.param.u64 %pvp, [p_v_pool];
    ld.param.u64 %pbt, [p_block_tables];
    ld.param.u64 %psids, [p_slot_ids];
    ld.param.u64 %ppos, [p_pos_arr];
    ld.param.u64 %pml, [p_part_ml];
    ld.param.u64 %ppo, [p_part_o];
    ld.param.u32 %max_blks, [p_max_blocks];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %win, [p_window];
    ld.param.f32 %scale, [p_scale];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    shr.u32 %warp, %tx, 5;
    and.b32 %lane, %tx, 31;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    mov.u32 %split, %ctaid.z;
    shl.b32 %split, %split, 2;
    add.u32 %split, %split, %warp;
    shl.b32 %col, %lane, 2;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_SK_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_SK_META_OK;
L_SK_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_SK_META_OK:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    // Load Q[m, hq, col..col+3] (16-byte aligned)
    mad.lo.u32 %slot_idx, %m, %nq, %hq;
    shl.b32 %u0, %slot_idx, 7;
    add.u32 %u0, %u0, %col;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pq, %off;
    ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];

    add.u32 %t_end, %pos, 1;
    mov.u32 %t_start, 0;
    setp.gt.u32 %p_win, %win, 0;
    @!%p_win bra L_SK_NW;
    setp.gt.u32 %p, %t_end, %win;
    @%p sub.u32 %t_start, %t_end, %win;
L_SK_NW:

    mov.f32 %m_cur, 0ff149f2ca;
    mov.f32 %l_cur, 0.0;
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;

    shl.b32 %tot_kv, %nkv, 7;
    mul.wide.u32 %kv_row_stride_b, %tot_kv, 2;
    shl.b32 %u1, %hkv, 7;
    add.u32 %u1, %u1, %col;
    mul.wide.u32 %off, %u1, 2;
    add.u64 %base_k, %pkp, %off;
    add.u64 %base_v, %pvp, %off;

    mov.u32 %prev_blk, 0xffffffff;
    mov.u32 %phys_blk, 0;
    add.u32 %t, %t_start, %split;

L_SK_LOOP:
    setp.ge.u32 %p, %t, %t_end;
    @%p bra L_SK_DONE;

    shr.u32 %blk_idx, %t, 6;
    and.b32 %tok_in_blk, %t, 63;
    setp.eq.u32 %p_same_blk, %blk_idx, %prev_blk;
    @%p_same_blk bra L_SK_BLK_OK;
    mad.lo.u32 %bt_idx, %sid, %max_blks, %blk_idx;
    mul.wide.u32 %off, %bt_idx, 4;
    add.u64 %addr, %pbt, %off;
    ld.global.u32 %phys_blk, [%addr];
    mov.u32 %prev_blk, %blk_idx;
L_SK_BLK_OK:

    shl.b32 %row_idx, %phys_blk, 6;
    add.u32 %row_idx, %row_idx, %tok_in_blk;
    cvt.u64.u32 %elem, %row_idx;
    mul.lo.u64 %off, %elem, %kv_row_stride_b;

    add.u64 %addr, %base_k, %off;
    ld.global.nc.v2.u32 {%kraw0, %kraw1}, [%addr];
    add.u64 %addr, %base_v, %off;
    ld.global.nc.v2.u32 {%vraw0, %vraw1}, [%addr];

    shl.b32 %u0, %kraw0, 16;         mov.b32 %k0, %u0;
    and.b32 %u1, %kraw0, 0xffff0000; mov.b32 %k1, %u1;
    shl.b32 %u2, %kraw1, 16;         mov.b32 %k2, %u2;
    and.b32 %u3, %kraw1, 0xffff0000; mov.b32 %k3, %u3;

    mul.rn.f32 %dot, %q0, %k0;
    fma.rn.f32 %dot, %q1, %k1, %dot;
    fma.rn.f32 %dot, %q2, %k2, %dot;
    fma.rn.f32 %dot, %q3, %k3, %dot;

    shfl.sync.bfly.b32 %tmp, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  8, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    shfl.sync.bfly.b32 %tmp, %dot,  1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %tmp;
    mul.rn.f32 %dot, %dot, %scale;

    max.f32 %m_new, %m_cur, %dot;
    sub.rn.f32 %d_old, %m_cur, %m_new;
    mul.rn.f32 %d_old, %d_old, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %d_old;
    sub.rn.f32 %d_new, %dot, %m_new;
    mul.rn.f32 %d_new, %d_new, 0f3fb8aa3b;
    ex2.approx.f32 %w, %d_new;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %w;
    mov.f32 %m_cur, %m_new;

    shl.b32 %u0, %vraw0, 16;         mov.b32 %v0, %u0;
    and.b32 %u1, %vraw0, 0xffff0000; mov.b32 %v1, %u1;
    shl.b32 %u2, %vraw1, 16;         mov.b32 %v2, %u2;
    and.b32 %u3, %vraw1, 0xffff0000; mov.b32 %v3, %u3;

    mul.rn.f32 %acc0, %acc0, %alpha; fma.rn.f32 %acc0, %w, %v0, %acc0;
    mul.rn.f32 %acc1, %acc1, %alpha; fma.rn.f32 %acc1, %w, %v1, %acc1;
    mul.rn.f32 %acc2, %acc2, %alpha; fma.rn.f32 %acc2, %w, %v2, %acc2;
    mul.rn.f32 %acc3, %acc3, %alpha; fma.rn.f32 %acc3, %w, %v3, %acc3;

    add.u32 %t, %t, 16;
    bra L_SK_LOOP;

L_SK_DONE:
    shl.b32 %u0, %slot_idx, 4;
    add.u32 %u0, %u0, %split;
    setp.eq.u32 %p_l0, %lane, 0;
    @!%p_l0 bra L_SK_ST_O;
    mul.wide.u32 %off, %u0, 8;
    add.u64 %addr, %pml, %off;
    st.global.v2.f32 [%addr], {%m_cur, %l_cur};
L_SK_ST_O:
    shl.b32 %u1, %u0, 7;
    add.u32 %u1, %u1, %col;
    mul.wide.u32 %off, %u1, 4;
    add.u64 %addr, %ppo, %off;
    st.global.v4.f32 [%addr], {%acc0, %acc1, %acc2, %acc3};
    ret;
}

.visible .entry block_gqa_paged_attn_merge_hd128_f32(
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u64 p_out,
    .param .u32 p_nq
) {
    .reg .u64 %pml, %ppo, %pout, %off, %ml_ptr, %o_ptr, %addr;
    .reg .u32 %lane, %col, %hq, %m, %nq, %slot_idx, %base_s, %s;
    .reg .f32 %ms, %ls, %mall, %lall, %invl, %w, %v0, %v1, %v2, %v3, %a0, %a1, %a2, %a3, %tmp;
    .reg .pred %p, %p_nz;

    ld.param.u64 %pml, [p_part_ml];
    ld.param.u64 %ppo, [p_part_o];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %nq, [p_nq];

    mov.u32 %lane, %tid.x;
    shl.b32 %col, %lane, 2;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;

    mad.lo.u32 %slot_idx, %m, %nq, %hq;
    shl.b32 %base_s, %slot_idx, 4;
    mul.wide.u32 %off, %base_s, 8;
    add.u64 %ml_ptr, %pml, %off;

    // Pass 1: exact fixed-order s=0..15 global max m_all
    mov.f32 %mall, 0ff149f2ca;
    mov.u32 %s, 0;
L_MG_MAX:
    setp.ge.u32 %p, %s, 16;
    @%p bra L_MG_SUM_INIT;
    mul.wide.u32 %off, %s, 8;
    add.u64 %addr, %ml_ptr, %off;
    ld.global.nc.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p_nz, %ls, 0.0;
    selp.f32 %tmp, %ms, 0ff149f2ca, %p_nz;
    max.f32 %mall, %mall, %tmp;
    add.u32 %s, %s, 1;
    bra L_MG_MAX;

L_MG_SUM_INIT:
    mov.f32 %lall, 0.0;
    mov.f32 %a0, 0.0;
    mov.f32 %a1, 0.0;
    mov.f32 %a2, 0.0;
    mov.f32 %a3, 0.0;
    shl.b32 %s, %base_s, 7;
    add.u32 %s, %s, %col;
    mul.wide.u32 %off, %s, 4;
    add.u64 %o_ptr, %ppo, %off;
    mov.u32 %s, 0;

L_MG_ACC:
    setp.ge.u32 %p, %s, 16;
    @%p bra L_MG_OUT;
    mul.wide.u32 %off, %s, 8;
    add.u64 %addr, %ml_ptr, %off;
    ld.global.nc.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p_nz, %ls, 0.0;
    @!%p_nz bra L_MG_NEXT;
    sub.rn.f32 %w, %ms, %mall;
    mul.rn.f32 %w, %w, 0f3fb8aa3b;
    ex2.approx.f32 %w, %w;
    fma.rn.f32 %lall, %ls, %w, %lall;
    ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%o_ptr];
    fma.rn.f32 %a0, %v0, %w, %a0;
    fma.rn.f32 %a1, %v1, %w, %a1;
    fma.rn.f32 %a2, %v2, %w, %a2;
    fma.rn.f32 %a3, %v3, %w, %a3;
L_MG_NEXT:
    add.u64 %o_ptr, %o_ptr, 512;
    add.u32 %s, %s, 1;
    bra L_MG_ACC;

L_MG_OUT:
    setp.gt.f32 %p_nz, %lall, 0.0;
    rcp.rn.f32 %invl, %lall;
    selp.f32 %invl, %invl, 0.0, %p_nz;
    mul.rn.f32 %a0, %a0, %invl;
    mul.rn.f32 %a1, %a1, %invl;
    mul.rn.f32 %a2, %a2, %invl;
    mul.rn.f32 %a3, %a3, %invl;
    shl.b32 %s, %slot_idx, 7;
    add.u32 %s, %s, %col;
    mul.wide.u32 %off, %s, 4;
    add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%a0, %a1, %a2, %a3};
    ret;
}
"#;
