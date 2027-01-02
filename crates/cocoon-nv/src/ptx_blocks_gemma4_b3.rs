//! Generic `ModelSpec` BlockEngine `B3` Gemma-4 MoE + PLE + `head_dim <= 512` PTX kernels.
//!
//! Strictly additive pure-ASCII `.version 8.0` / `.target sm_80` PTX (zero mutation of frozen
//! PTX modules, zero `bare_f32` instructions, zero atomics, strictly canonical order for
//! `0-ULP` batch invariance across `B = 1..=64`).
//!
//! Kernels:
//!   1. `blocks_gqa_prep_hd512_paged_f32`         : Q/K/V prep up to `head_dim <= 512`, optional Q/K norm,
//!                                                  parameter-free `v_norm`, `q_only` mode (KV sharing), split-half RoPE
//!   2. `blocks_gqa_paged_attn_hd512_split_f32`   : `S=16` Split-KV Paged GQA up to `head_dim <= 512`, sliding window,
//!                                                  arbitrary scale, optional `attn_logit_softcap`
//!   3. `blocks_gqa_paged_attn_hd512_merge_f32`   : `S=16` deterministic ascending merge up to `head_dim <= 512`
//!   4. `blocks_gemma4_router_prep_f32`           : parameter-free RMSNorm * `root_size` * `router.scale`
//!   5. `blocks_moe_router_softmax_topk_scaled_f32`: Softmax + deterministic Top-K (`-Inf`/`qNaN`) + renorm * `per_expert_scale`
//!   6. `blocks_ple_blend_f32`                    : `(RMSNorm(proj * inv_sqrt_h, w_proj) + tok_ple) * inv_sqrt_2`
//!   7. `blocks_ple_gelu_mul_f32`                 : `gelu_pytorch_tanh(gate) * ple_in[m, l, :]`
//!   8. `blocks_vec_scale_inplace_f32`            : `x[i] *= scalar` (`layer_scalar`)
//!
//! Formal bounds and occupancy are machine-checked in `proofs/block_engine_b3_gemma4_safety.lean`.

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_GEMMA4_B3.replace("\r\n", "\n").into_bytes()
}

pub const PTX_BLOCKS_GEMMA4_B3: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_gqa_prep_hd512_paged_f32
//    Grid:  (q_only ? nq : nq + 2*nkv, m, 1)
//    Block: 256 threads (8 warps; covers half_d = head_dim / 2 <= 256)
//    SMEM:  32 bytes (8 warps * 4 bytes)
// ============================================================================
.visible .entry blocks_gqa_prep_hd512_paged_f32(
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
    .param .u32 p_v_norm,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pqin, %pkin, %pvin, %pqn, %pkn, %pcos, %psin, %pqout;
    .reg .u64 %pkp, %pvp, %pbt, %psids, %ppos;
    .reg .u64 %src_base, %dst_q, %norm_base, %pool_base, %off, %addr, %sptr, %soff, %elem_base;
    .reg .u32 %tx, %blk, %m, %max_blks, %nq, %nkv, %hd, %half_d, %rot_h, %unit_off, %v_norm, %batched;
    .reg .u32 %sid, %pos, %hidx, %kind, %lane, %warp, %mask, %j1, %tot_q, %tot_kv, %ridx;
    .reg .u32 %blk_idx, %tok_in_blk, %phys_blk, %bt_idx, %row_idx, %bf0, %bf1, %u0, %u1, %lsb;
    .reg .f32 %eps, %v0, %v1, %ss, %o, %inv, %hf, %w0, %w1, %c, %s, %r0, %r1, %neg_s;
    .reg .u16 %w16, %b0, %b1;
    .reg .pred %p, %p_act, %p_rot, %p_isq, %p_isk, %p_bat, %p_do_rms, %p_has_w, %p_unit;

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
    ld.param.u32 %v_norm, [p_v_norm];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    shr.b32 %half_d, %hd, 1;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_B3P_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_B3P_META_DONE;
L_B3P_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_B3P_META_DONE:

    // Classify CTA (CTA-uniform): kind=0 (Q), kind=1 (K), kind=2 (V)
    setp.lt.u32 %p_isq, %blk, %nq;
    @%p_isq bra L_B3P_IS_Q;
    sub.u32 %hidx, %blk, %nq;
    setp.lt.u32 %p_isk, %hidx, %nkv;
    @%p_isk bra L_B3P_IS_K;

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
    setp.ne.u32 %p_do_rms, %v_norm, 0;
    bra L_B3P_LOAD;

L_B3P_IS_Q:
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
    setp.ne.u64 %p_do_rms, %norm_base, 0;
    bra L_B3P_LOAD;

L_B3P_IS_K:
    mov.u32 %kind, 1;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    mul.lo.u32 %ridx, %m, %tot_kv;
    mad.lo.u32 %ridx, %hidx, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %src_base, %pkin, %off;
    mov.u64 %norm_base, %pkn;
    mov.u64 %pool_base, %pkp;
    setp.ne.u64 %p_do_rms, %norm_base, 0;

L_B3P_LOAD:
    setp.lt.u32 %p_act, %tx, %half_d;
    mov.f32 %v0, 0f00000000;
    mov.f32 %v1, 0f00000000;
    mov.f32 %ss, 0f00000000;
    add.u32 %j1, %tx, %half_d;
    @!%p_act bra L_B3P_CHECK_NORM;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v0, [%addr];
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %src_base, %off;
    ld.global.f32 %v1, [%addr];

L_B3P_CHECK_NORM:
    // CTA-uniform branch: Q/K weighted RMSNorm OR parameter-free V RMSNorm
    @!%p_do_rms bra L_B3P_NORM_DONE;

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
    @!%p bra L_B3P_BCAST_INV;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 16]; add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 20]; add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 24]; add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 28]; add.rn.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %hd;
    div.rn.f32 %ss, %ss, %hf;
    add.rn.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    div.rn.f32 %inv, 0f3f800000, %ss;
    st.shared.f32 [smem + 0], %inv;
L_B3P_BCAST_INV:
    bar.sync 0;
    @!%p_act bra L_B3P_NORM_DONE;
    ld.shared.f32 %inv, [smem + 0];
    mul.rn.f32 %v0, %v0, %inv;
    mul.rn.f32 %v1, %v1, %inv;

    setp.ne.u64 %p_has_w, %norm_base, 0;
    @!%p_has_w bra L_B3P_NORM_DONE;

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

L_B3P_NORM_DONE:
    @!%p_act bra L_B3P_EXIT;

    // V head: no RoPE -> store BF16 directly into paged V pool
    setp.eq.u32 %p, %kind, 2;
    @%p bra L_B3P_STORE_KV;

    // Split-half NeoX RoPE for tx < rot_half
    setp.lt.u32 %p_rot, %tx, %rot_h;
    @!%p_rot bra L_B3P_ROPE_DONE;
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

L_B3P_ROPE_DONE:
    setp.eq.u32 %p, %kind, 0;
    @!%p bra L_B3P_STORE_KV;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %dst_q, %off;
    st.global.f32 [%addr], %v0;
    mul.wide.u32 %off, %j1, 4;
    add.u64 %addr, %dst_q, %off;
    st.global.f32 [%addr], %v1;
    ret;

L_B3P_STORE_KV:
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

L_B3P_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_gqa_paged_attn_hd512_split_f32
//    Grid:  (nq, m, 16)
//    Block: 256 threads (8 warps; covers arbitrary even head_dim <= 512)
//    SMEM:  32 bytes (8 warps * 4 bytes)
// ============================================================================
.visible .entry blocks_gqa_paged_attn_hd512_split_f32(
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
    .param .u32 p_hd,
    .param .u32 p_window,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pq, %pkp, %pvp, %pbt, %psids, %ppos, %pml, %ppo;
    .reg .u64 %off, %addr, %sptr, %soff, %elem_base, %q_base;
    .reg .u32 %tx, %d1, %hq, %m, %sp, %max_blks, %nq, %nkv, %hd, %win, %batched;
    .reg .u32 %sid, %pos, %grp, %hkv, %t_end, %t_start, %span, %chunk_t, %sp_start, %sp_end, %t;
    .reg .u32 %lane, %warp, %mask, %tot_q, %tot_kv, %ridx, %blk_idx, %tok_in_blk, %bt_idx, %phys_blk, %row_idx, %bf, %slot_sp;
    .reg .f32 %scale, %cap, %q0, %q1, %k0, %k1, %v0, %v1, %acc0, %acc1, %dot, %o;
    .reg .f32 %m_cur, %l_cur, %m_new, %alpha, %w, %diff, %z, %az, %e, %num, %den, %th, %nth;
    .reg .u16 %u16;
    .reg .pred %p, %p_act0, %p_act1, %p_bat, %p_win, %p_cap, %p_neg;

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
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %win, [p_window];
    ld.param.f32 %scale, [p_scale];
    ld.param.f32 %cap, [p_softcap];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    add.u32 %d1, %tx, 256;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    mov.u32 %sp, %ctaid.z;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_B3S_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_B3S_META_DONE;
L_B3S_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_B3S_META_DONE:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    add.u32 %t_end, %pos, 1;
    mov.u32 %t_start, 0;
    setp.ne.u32 %p_win, %win, 0;
    @!%p_win bra L_B3S_WIN_DONE;
    setp.gt.u32 %p, %t_end, %win;
    @%p sub.u32 %t_start, %t_end, %win;
L_B3S_WIN_DONE:

    sub.u32 %span, %t_end, %t_start;
    add.u32 %chunk_t, %span, 15;
    shr.b32 %chunk_t, %chunk_t, 4;
    mad.lo.u32 %sp_start, %sp, %chunk_t, %t_start;
    add.u32 %sp_end, %sp_start, %chunk_t;
    setp.gt.u32 %p, %sp_end, %t_end;
    @%p mov.u32 %sp_end, %t_end;

    setp.lt.u32 %p_act0, %tx, %hd;
    setp.lt.u32 %p_act1, %d1, %hd;

    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hq, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %q_base, %pq, %off;

    mov.f32 %q0, 0f00000000;
    mov.f32 %q1, 0f00000000;
    @!%p_act0 bra L_B3S_Q0_DONE;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %q_base, %off;
    ld.global.f32 %q0, [%addr];
L_B3S_Q0_DONE:
    @!%p_act1 bra L_B3S_Q1_DONE;
    mul.wide.u32 %off, %d1, 4;
    add.u64 %addr, %q_base, %off;
    ld.global.f32 %q1, [%addr];
L_B3S_Q1_DONE:

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.f32 %m_cur, 0fff7fffff; // -FLT_MAX
    mov.f32 %l_cur, 0f00000000;
    mov.u32 %mask, 0xffffffff;
    and.b32 %lane, %tx, 31;
    shr.b32 %warp, %tx, 5;
    mov.u64 %sptr, smem;
    cvt.u64.u32 %soff, %warp;
    shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    mul.lo.u32 %tot_kv, %nkv, %hd;
    setp.gt.f32 %p_cap, %cap, 0f00000000;

    mov.u32 %t, %sp_start;
L_B3S_LOOP:
    setp.ge.u32 %p, %t, %sp_end;
    @%p bra L_B3S_STORE;

    shr.b32 %blk_idx, %t, 6;
    and.b32 %tok_in_blk, %t, 63;
    mad.lo.u32 %bt_idx, %sid, %max_blks, %blk_idx;
    mul.wide.u32 %off, %bt_idx, 4;
    add.u64 %addr, %pbt, %off;
    ld.global.u32 %phys_blk, [%addr];

    shl.b32 %row_idx, %phys_blk, 6;
    add.u32 %row_idx, %row_idx, %tok_in_blk;
    mul.wide.u32 %elem_base, %row_idx, %tot_kv;
    mul.lo.u32 %ridx, %hkv, %hd;
    cvt.u64.u32 %off, %ridx;
    add.u64 %elem_base, %elem_base, %off;

    mov.f32 %dot, 0f00000000;
    mov.f32 %v0, 0f00000000;
    mov.f32 %v1, 0f00000000;
    @!%p_act0 bra L_B3S_KV0_DONE;
    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 1;
    add.u64 %off, %pkp, %addr;
    ld.global.u16 %u16, [%off];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %k0, %bf;
    fma.rn.f32 %dot, %q0, %k0, %dot;
    add.u64 %off, %pvp, %addr;
    ld.global.u16 %u16, [%off];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %v0, %bf;
L_B3S_KV0_DONE:
    @!%p_act1 bra L_B3S_KV1_DONE;
    cvt.u64.u32 %off, %d1;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 1;
    add.u64 %off, %pkp, %addr;
    ld.global.u16 %u16, [%off];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %k1, %bf;
    fma.rn.f32 %dot, %q1, %k1, %dot;
    add.u64 %off, %pvp, %addr;
    ld.global.u16 %u16, [%off];
    cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %v1, %bf;
L_B3S_KV1_DONE:

    shfl.sync.bfly.b32 %o, %dot, 16, 31, %mask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %mask;  add.rn.f32 %dot, %dot, %o;

    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_B3S_BCAST_DOT;
    ld.shared.f32 %dot, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 16]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 20]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 24]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 28]; add.rn.f32 %dot, %dot, %o;
    mul.rn.f32 %dot, %dot, %scale;
    @!%p_cap bra L_B3S_CAP_DONE;
    div.rn.f32 %z, %dot, %cap;
    abs.f32 %az, %z;
    mul.rn.f32 %e, %az, 0fc038aa3b; // -2.0 * log2(e)
    ex2.approx.f32 %e, %e;
    sub.rn.f32 %num, 0f3f800000, %e;
    add.rn.f32 %den, 0f3f800000, %e;
    div.rn.f32 %th, %num, %den;
    setp.lt.f32 %p_neg, %z, 0f00000000;
    neg.f32 %nth, %th;
    selp.f32 %th, %nth, %th, %p_neg;
    mul.rn.f32 %dot, %th, %cap;
L_B3S_CAP_DONE:
    st.shared.f32 [smem + 0], %dot;
L_B3S_BCAST_DOT:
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
    mul.rn.f32 %acc0, %acc0, %alpha;
    fma.rn.f32 %acc0, %w, %v0, %acc0;
    mul.rn.f32 %acc1, %acc1, %alpha;
    fma.rn.f32 %acc1, %w, %v1, %acc1;
    mov.f32 %m_cur, %m_new;

    add.u32 %t, %t, 1;
    bra L_B3S_LOOP;

L_B3S_STORE:
    mad.lo.u32 %slot_sp, %m, %nq, %hq;
    shl.b32 %slot_sp, %slot_sp, 4;
    add.u32 %slot_sp, %slot_sp, %sp;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_B3S_STORE_O;
    shl.b32 %ridx, %slot_sp, 1;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pml, %off;
    st.global.f32 [%addr], %m_cur;
    add.u64 %addr, %addr, 4;
    st.global.f32 [%addr], %l_cur;

L_B3S_STORE_O:
    mul.wide.u32 %elem_base, %slot_sp, %hd;
    @!%p_act0 bra L_B3S_O0_DONE;
    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    st.global.f32 [%addr], %acc0;
L_B3S_O0_DONE:
    @!%p_act1 bra L_B3S_EXIT;
    cvt.u64.u32 %off, %d1;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    st.global.f32 [%addr], %acc1;

L_B3S_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_gqa_paged_attn_hd512_merge_f32
//    Grid:  (nq, m, 1)
//    Block: 256 threads (covers arbitrary even head_dim <= 512)
//    SMEM:  128 bytes (16 (m_s, l_s) pairs)
// ============================================================================
.visible .entry blocks_gqa_paged_attn_hd512_merge_f32(
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u64 p_out,
    .param .u32 p_nq,
    .param .u32 p_hd
) {
    .shared .align 4 .f32 smem_m[16];
    .shared .align 4 .f32 smem_l[16];
    .reg .u64 %pml, %ppo, %pout, %off, %addr, %base_o, %sptr;
    .reg .u32 %tx, %d1, %hq, %m, %nq, %hd, %hm, %s, %slot_sp, %ridx;
    .reg .f32 %ms, %ls, %m_max, %l_sum, %w, %diff, %acc0, %acc1, %v0, %v1, %inv_l;
    .reg .pred %p, %p_act0, %p_act1;

    ld.param.u64 %pml, [p_part_ml];
    ld.param.u64 %ppo, [p_part_o];
    ld.param.u64 %pout, [p_out];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %hd, [p_hd];

    mov.u32 %tx, %tid.x;
    add.u32 %d1, %tx, 256;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    mad.lo.u32 %hm, %m, %nq, %hq;

    setp.lt.u32 %p, %tx, 16;
    @!%p bra L_B3M_SYNC;
    shl.b32 %slot_sp, %hm, 4;
    add.u32 %slot_sp, %slot_sp, %tx;
    shl.b32 %ridx, %slot_sp, 1;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pml, %off;
    ld.global.f32 %ms, [%addr];
    add.u64 %addr, %addr, 4;
    ld.global.f32 %ls, [%addr];
    mov.u64 %sptr, smem_m;
    cvt.u64.u32 %off, %tx; shl.b64 %off, %off, 2;
    add.u64 %addr, %sptr, %off;
    st.shared.f32 [%addr], %ms;
    mov.u64 %sptr, smem_l;
    add.u64 %addr, %sptr, %off;
    st.shared.f32 [%addr], %ls;

L_B3M_SYNC:
    bar.sync 0;

    setp.lt.u32 %p_act0, %tx, %hd;
    setp.lt.u32 %p_act1, %d1, %hd;
    @!%p_act0 bra L_B3M_EXIT;

    // Pass 1: exact ascending global max across s = 0..15
    mov.f32 %m_max, 0fff7fffff;
    mov.u32 %s, 0;
L_B3M_MAX:
    setp.ge.u32 %p, %s, 16;
    @%p bra L_B3M_ACC_INIT;
    mov.u64 %sptr, smem_l; cvt.u64.u32 %off, %s; shl.b64 %off, %off, 2;
    add.u64 %addr, %sptr, %off; ld.shared.f32 %ls, [%addr];
    setp.gt.f32 %p, %ls, 0f00000000;
    @!%p bra L_B3M_MAX_NEXT;
    mov.u64 %sptr, smem_m; add.u64 %addr, %sptr, %off; ld.shared.f32 %ms, [%addr];
    max.f32 %m_max, %m_max, %ms;
L_B3M_MAX_NEXT:
    add.u32 %s, %s, 1;
    bra L_B3M_MAX;

L_B3M_ACC_INIT:
    mov.f32 %l_sum, 0f00000000;
    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
    mov.u32 %s, 0;
L_B3M_ACC:
    setp.ge.u32 %p, %s, 16;
    @%p bra L_B3M_OUT;
    cvt.u64.u32 %off, %s; shl.b64 %off, %off, 2;
    mov.u64 %sptr, smem_l; add.u64 %addr, %sptr, %off; ld.shared.f32 %ls, [%addr];
    setp.gt.f32 %p, %ls, 0f00000000;
    @!%p bra L_B3M_ACC_NEXT;
    mov.u64 %sptr, smem_m; add.u64 %addr, %sptr, %off; ld.shared.f32 %ms, [%addr];
    sub.rn.f32 %diff, %ms, %m_max;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %w, %diff;
    fma.rn.f32 %l_sum, %ls, %w, %l_sum;

    shl.b32 %slot_sp, %hm, 4;
    add.u32 %slot_sp, %slot_sp, %s;
    mul.wide.u32 %base_o, %slot_sp, %hd;
    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %base_o, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    ld.global.f32 %v0, [%addr];
    fma.rn.f32 %acc0, %v0, %w, %acc0;

    @!%p_act1 bra L_B3M_ACC_NEXT;
    cvt.u64.u32 %off, %d1;
    add.u64 %addr, %base_o, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    ld.global.f32 %v1, [%addr];
    fma.rn.f32 %acc1, %v1, %w, %acc1;
L_B3M_ACC_NEXT:
    add.u32 %s, %s, 1;
    bra L_B3M_ACC;

L_B3M_OUT:
    mov.f32 %inv_l, 0f00000000;
    setp.gt.f32 %p, %l_sum, 0f00000000;
    @%p div.rn.f32 %inv_l, 0f3f800000, %l_sum;
    mul.rn.f32 %acc0, %acc0, %inv_l;
    mul.rn.f32 %acc1, %acc1, %inv_l;

    mul.wide.u32 %base_o, %hm, %hd;
    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %base_o, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %pout, %addr;
    st.global.f32 [%addr], %acc0;

    @!%p_act1 bra L_B3M_EXIT;
    cvt.u64.u32 %off, %d1;
    add.u64 %addr, %base_o, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %pout, %addr;
    st.global.f32 [%addr], %acc1;

L_B3M_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_gemma4_router_prep_f32
//    Grid:  (m, 1, 1)
//    Block: 128 threads (4 warps)
//    SMEM:  16 bytes
//    Computes: y[m, i] = (x[m, i] / sqrt(mean(x[m]^2) + eps)) * root_size * bf16(scale[i])
// ============================================================================
.visible .entry blocks_gemma4_router_prep_f32(
    .param .u64 p_x,
    .param .u64 p_scale_bf16,
    .param .u64 p_y,
    .param .u32 p_h,
    .param .f32 p_eps,
    .param .f32 p_root_size
) {
    .shared .align 4 .f32 smem[4];
    .reg .u64 %px, %ps, %py, %row_off, %addr, %sptr, %soff;
    .reg .u32 %tx, %bid, %h, %i, %lane, %warp, %mask, %bf;
    .reg .f32 %eps, %rsize, %ss, %v, %o, %inv, %hf, %wf;
    .reg .u16 %w16;
    .reg .pred %p, %p_has_s;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %ps, [p_scale_bf16];
    ld.param.u64 %py, [p_y];
    ld.param.u32 %h, [p_h];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %rsize, [p_root_size];

    mov.u32 %tx, %tid.x;
    mov.u32 %bid, %ctaid.x;
    mul.wide.u32 %row_off, %bid, %h;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %px, %px, %row_off;
    add.u64 %py, %py, %row_off;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tx;
L_RP_SUM:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RP_RED;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 128;
    bra L_RP_SUM;

L_RP_RED:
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
    cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_RP_BCAST;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %hf, %h;
    div.rn.f32 %ss, %ss, %hf;
    add.rn.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    div.rn.f32 %inv, %rsize, %ss;
    st.shared.f32 [smem + 0], %inv;
L_RP_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [smem + 0];
    setp.ne.u64 %p_has_s, %ps, 0;

    mov.u32 %i, %tx;
L_RP_OUT:
    setp.ge.u32 %p, %i, %h;
    @%p bra L_RP_EXIT;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %px, %addr;
    ld.global.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %inv;
    @!%p_has_s bra L_RP_STORE;
    mul.wide.u32 %addr, %i, 2;
    add.u64 %addr, %ps, %addr;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf, %w16; shl.b32 %bf, %bf, 16; mov.b32 %wf, %bf;
    mul.rn.f32 %v, %v, %wf;
L_RP_STORE:
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %py, %addr;
    st.global.f32 [%addr], %v;
    add.u32 %i, %i, 128;
    bra L_RP_OUT;
L_RP_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_moe_router_softmax_topk_scaled_f32
//    Grid:  (m, 1, 1)
//    Block: 32 threads (1 warp)
//    SMEM:  4096 bytes (1024 f32 probs)
//    Softmax over E <= 1024 -> deterministic Top-K <= 16 (-Inf/qNaN tie-break)
//    -> optional renorm -> optional * per_expert_scale_f32[eid]
// ============================================================================
.visible .entry blocks_moe_router_softmax_topk_scaled_f32(
    .param .u64 p_logits,
    .param .u64 p_per_exp_scale_f32,
    .param .u64 p_eids,
    .param .u64 p_ewts,
    .param .u32 p_num_exp,
    .param .u32 p_top_k,
    .param .u32 p_norm_topk
) {
    .shared .align 4 .f32 s_prob[1024];
    .reg .u64 %pl, %pes, %pe, %pw, %off, %addr, %sptr;
    .reg .u32 %lane, %tok, %ne, %tk, %norm, %e, %k, %mask, %best_id, %o_id;
    .reg .f32 %v, %mx, %o, %sum, %inv, %best_v, %o_v, %k_sum, %sc;
    .reg .pred %p, %p_gt, %p_eq, %p_lt, %p_win, %p_has_es;

    ld.param.u64 %pl, [p_logits];
    ld.param.u64 %pes, [p_per_exp_scale_f32];
    ld.param.u64 %pe, [p_eids];
    ld.param.u64 %pw, [p_ewts];
    ld.param.u32 %ne, [p_num_exp];
    ld.param.u32 %tk, [p_top_k];
    ld.param.u32 %norm, [p_norm_topk];

    mov.u32 %lane, %tid.x;
    mov.u32 %tok, %ctaid.x;
    mov.u32 %mask, 0xffffffff;

    mul.wide.u32 %off, %tok, %ne;
    shl.b64 %off, %off, 2;
    add.u64 %pl, %pl, %off;

    mul.wide.u32 %off, %tok, %tk;
    shl.b64 %off, %off, 2;
    add.u64 %pe, %pe, %off;
    add.u64 %pw, %pw, %off;

    // 1. Max logit
    mov.f32 %mx, 0fff800000; // -Inf
    mov.u32 %e, %lane;
L_RS_MAX:
    setp.ge.u32 %p, %e, %ne;
    @%p bra L_RS_MAX_RED;
    mul.wide.u32 %off, %e, 4;
    add.u64 %addr, %pl, %off;
    ld.global.f32 %v, [%addr];
    max.f32 %mx, %mx, %v;
    add.u32 %e, %e, 32;
    bra L_RS_MAX;
L_RS_MAX_RED:
    shfl.sync.bfly.b32 %o, %mx, 16, 31, %mask; max.f32 %mx, %mx, %o;
    shfl.sync.bfly.b32 %o, %mx, 8, 31, %mask;  max.f32 %mx, %mx, %o;
    shfl.sync.bfly.b32 %o, %mx, 4, 31, %mask;  max.f32 %mx, %mx, %o;
    shfl.sync.bfly.b32 %o, %mx, 2, 31, %mask;  max.f32 %mx, %mx, %o;
    shfl.sync.bfly.b32 %o, %mx, 1, 31, %mask;  max.f32 %mx, %mx, %o;

    // 2. Exp and sum into s_prob
    mov.f32 %sum, 0f00000000;
    mov.u32 %e, %lane;
L_RS_EXP:
    setp.ge.u32 %p, %e, %ne;
    @%p bra L_RS_SUM_RED;
    mul.wide.u32 %off, %e, 4;
    add.u64 %addr, %pl, %off;
    ld.global.f32 %v, [%addr];
    sub.rn.f32 %v, %v, %mx;
    mul.rn.f32 %v, %v, 0f3fb8aa3b;
    ex2.approx.f32 %v, %v;
    mov.u64 %sptr, s_prob;
    add.u64 %addr, %sptr, %off;
    st.shared.f32 [%addr], %v;
    add.rn.f32 %sum, %sum, %v;
    add.u32 %e, %e, 32;
    bra L_RS_EXP;
L_RS_SUM_RED:
    shfl.sync.bfly.b32 %o, %sum, 16, 31, %mask; add.rn.f32 %sum, %sum, %o;
    shfl.sync.bfly.b32 %o, %sum, 8, 31, %mask;  add.rn.f32 %sum, %sum, %o;
    shfl.sync.bfly.b32 %o, %sum, 4, 31, %mask;  add.rn.f32 %sum, %sum, %o;
    shfl.sync.bfly.b32 %o, %sum, 2, 31, %mask;  add.rn.f32 %sum, %sum, %o;
    shfl.sync.bfly.b32 %o, %sum, 1, 31, %mask;  add.rn.f32 %sum, %sum, %o;
    div.rn.f32 %inv, 0f3f800000, %sum;

    mov.u32 %e, %lane;
L_RS_NORM:
    setp.ge.u32 %p, %e, %ne;
    @%p bra L_RS_TOPK_INIT;
    mov.u64 %sptr, s_prob;
    mul.wide.u32 %off, %e, 4;
    add.u64 %addr, %sptr, %off;
    ld.shared.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %inv;
    st.shared.f32 [%addr], %v;
    add.u32 %e, %e, 32;
    bra L_RS_NORM;

L_RS_TOPK_INIT:
    bar.sync 0;
    mov.f32 %k_sum, 0f00000000;
    mov.u32 %k, 0;
L_RS_TOPK:
    setp.ge.u32 %p, %k, %tk;
    @%p bra L_RS_POST;

    mov.f32 %best_v, 0fff800000; // -Inf
    mov.u32 %best_id, 0xffffffff;
    mov.u32 %e, %lane;
L_RS_SCAN:
    setp.ge.u32 %p, %e, %ne;
    @%p bra L_RS_RED_K;
    mov.u64 %sptr, s_prob;
    mul.wide.u32 %off, %e, 4;
    add.u64 %addr, %sptr, %off;
    ld.shared.f32 %v, [%addr];
    setp.gt.f32 %p_gt, %v, %best_v;
    setp.eq.f32 %p_eq, %v, %best_v;
    setp.lt.u32 %p_lt, %e, %best_id;
    and.pred %p_eq, %p_eq, %p_lt;
    or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %v, %best_v, %p_win;
    selp.u32 %best_id, %e, %best_id, %p_win;
    add.u32 %e, %e, 32;
    bra L_RS_SCAN;

L_RS_RED_K:
    shfl.sync.bfly.b32 %o_v, %best_v, 16, 31, %mask; shfl.sync.bfly.b32 %o_id, %best_id, 16, 31, %mask;
    setp.gt.f32 %p_gt, %o_v, %best_v; setp.eq.f32 %p_eq, %o_v, %best_v; setp.lt.u32 %p_lt, %o_id, %best_id;
    and.pred %p_eq, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %o_v, %best_v, %p_win; selp.u32 %best_id, %o_id, %best_id, %p_win;

    shfl.sync.bfly.b32 %o_v, %best_v, 8, 31, %mask; shfl.sync.bfly.b32 %o_id, %best_id, 8, 31, %mask;
    setp.gt.f32 %p_gt, %o_v, %best_v; setp.eq.f32 %p_eq, %o_v, %best_v; setp.lt.u32 %p_lt, %o_id, %best_id;
    and.pred %p_eq, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %o_v, %best_v, %p_win; selp.u32 %best_id, %o_id, %best_id, %p_win;

    shfl.sync.bfly.b32 %o_v, %best_v, 4, 31, %mask; shfl.sync.bfly.b32 %o_id, %best_id, 4, 31, %mask;
    setp.gt.f32 %p_gt, %o_v, %best_v; setp.eq.f32 %p_eq, %o_v, %best_v; setp.lt.u32 %p_lt, %o_id, %best_id;
    and.pred %p_eq, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %o_v, %best_v, %p_win; selp.u32 %best_id, %o_id, %best_id, %p_win;

    shfl.sync.bfly.b32 %o_v, %best_v, 2, 31, %mask; shfl.sync.bfly.b32 %o_id, %best_id, 2, 31, %mask;
    setp.gt.f32 %p_gt, %o_v, %best_v; setp.eq.f32 %p_eq, %o_v, %best_v; setp.lt.u32 %p_lt, %o_id, %best_id;
    and.pred %p_eq, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %o_v, %best_v, %p_win; selp.u32 %best_id, %o_id, %best_id, %p_win;

    shfl.sync.bfly.b32 %o_v, %best_v, 1, 31, %mask; shfl.sync.bfly.b32 %o_id, %best_id, 1, 31, %mask;
    setp.gt.f32 %p_gt, %o_v, %best_v; setp.eq.f32 %p_eq, %o_v, %best_v; setp.lt.u32 %p_lt, %o_id, %best_id;
    and.pred %p_eq, %p_eq, %p_lt; or.pred %p_win, %p_gt, %p_eq;
    selp.f32 %best_v, %o_v, %best_v, %p_win; selp.u32 %best_id, %o_id, %best_id, %p_win;

    setp.eq.u32 %p, %lane, 0;
    @!%p bra L_RS_NEXT_K;
    mul.wide.u32 %off, %k, 4;
    add.u64 %addr, %pe, %off; st.global.u32 [%addr], %best_id;
    add.u64 %addr, %pw, %off; st.global.f32 [%addr], %best_v;
    add.rn.f32 %k_sum, %k_sum, %best_v;
    mov.u64 %sptr, s_prob;
    mul.wide.u32 %off, %best_id, 4;
    add.u64 %addr, %sptr, %off;
    st.shared.f32 [%addr], 0f7fc00000; // qNaN visited marker
L_RS_NEXT_K:
    bar.sync 0;
    add.u32 %k, %k, 1;
    bra L_RS_TOPK;

L_RS_POST:
    setp.eq.u32 %p, %lane, 0;
    @!%p bra L_RS_EXIT;
    mov.f32 %inv, 0f3f800000;
    setp.ne.u32 %p, %norm, 0;
    @!%p bra L_RS_SCALE_LOOP_INIT;
    setp.gt.f32 %p, %k_sum, 0f00000000;
    @%p div.rn.f32 %inv, 0f3f800000, %k_sum;
L_RS_SCALE_LOOP_INIT:
    setp.ne.u64 %p_has_es, %pes, 0;
    mov.u32 %k, 0;
L_RS_SCALE_LOOP:
    setp.ge.u32 %p, %k, %tk;
    @%p bra L_RS_EXIT;
    mul.wide.u32 %off, %k, 4;
    add.u64 %addr, %pw, %off;
    ld.global.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %inv;
    @!%p_has_es bra L_RS_SAVE_W;
    add.u64 %addr, %pe, %off;
    ld.global.u32 %best_id, [%addr];
    mul.wide.u32 %off, %best_id, 4;
    add.u64 %addr, %pes, %off;
    ld.global.f32 %sc, [%addr];
    mul.rn.f32 %v, %v, %sc;
L_RS_SAVE_W:
    mul.wide.u32 %off, %k, 4;
    add.u64 %addr, %pw, %off;
    st.global.f32 [%addr], %v;
    add.u32 %k, %k, 1;
    bra L_RS_SCALE_LOOP;

L_RS_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_ple_blend_f32
//    Grid:  (num_layers, m, 1)
//    Block: 128 threads (4 warps)
//    SMEM:  16 bytes
//    Computes per (m, l):
//      p_norm = RMSNorm(proj[m, l, :] * inv_sqrt_h, w_proj_norm, eps)
//      out[m, l, j] = (p_norm[j] + tok_ple[m, l, j]) * inv_sqrt_2
// ============================================================================
.visible .entry blocks_ple_blend_f32(
    .param .u64 p_proj,
    .param .u64 p_tok_ple,
    .param .u64 p_norm_bf16,
    .param .u64 p_out,
    .param .u32 p_num_layers,
    .param .u32 p_d_ple,
    .param .f32 p_inv_sqrt_h,
    .param .f32 p_inv_sqrt_2,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 smem[4];
    .reg .u64 %pp, %pt, %pn, %po, %row_off, %addr, %sptr, %soff;
    .reg .u32 %tx, %l, %m, %nl, %dp, %i, %lane, %warp, %mask, %bf, %ridx;
    .reg .f32 %invh, %inv2, %eps, %ss, %v, %tv, %o, %inv, %df, %wf;
    .reg .u16 %w16;
    .reg .pred %p, %p_has_n;

    ld.param.u64 %pp, [p_proj];
    ld.param.u64 %pt, [p_tok_ple];
    ld.param.u64 %pn, [p_norm_bf16];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %nl, [p_num_layers];
    ld.param.u32 %dp, [p_d_ple];
    ld.param.f32 %invh, [p_inv_sqrt_h];
    ld.param.f32 %inv2, [p_inv_sqrt_2];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %tx, %tid.x;
    mov.u32 %l, %ctaid.x;
    mov.u32 %m, %ctaid.y;

    mad.lo.u32 %ridx, %m, %nl, %l;
    mul.wide.u32 %row_off, %ridx, %dp;
    shl.b64 %row_off, %row_off, 2;
    add.u64 %pp, %pp, %row_off;
    add.u64 %pt, %pt, %row_off;
    add.u64 %po, %po, %row_off;

    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tx;
L_PB_SUM:
    setp.ge.u32 %p, %i, %dp;
    @%p bra L_PB_RED;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %pp, %addr;
    ld.global.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %invh;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 128;
    bra L_PB_SUM;

L_PB_RED:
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
    cvt.u64.u32 %soff, %warp; shl.b64 %soff, %soff, 2;
    add.u64 %sptr, %sptr, %soff;
    @%p st.shared.f32 [%sptr], %ss;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_PB_BCAST;
    ld.shared.f32 %ss, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %ss, %ss, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %ss, %ss, %o;
    cvt.rn.f32.u32 %df, %dp;
    div.rn.f32 %ss, %ss, %df;
    add.rn.f32 %ss, %ss, %eps;
    sqrt.rn.f32 %ss, %ss;
    div.rn.f32 %inv, %invh, %ss;
    st.shared.f32 [smem + 0], %inv;
L_PB_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [smem + 0];
    setp.ne.u64 %p_has_n, %pn, 0;

    mov.u32 %i, %tx;
L_PB_OUT:
    setp.ge.u32 %p, %i, %dp;
    @%p bra L_PB_EXIT;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %pp, %addr;
    ld.global.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %inv;
    @!%p_has_n bra L_PB_ADD_TOK;
    mul.wide.u32 %addr, %i, 2;
    add.u64 %addr, %pn, %addr;
    ld.global.u16 %w16, [%addr];
    cvt.u32.u16 %bf, %w16; shl.b32 %bf, %bf, 16; mov.b32 %wf, %bf;
    mul.rn.f32 %v, %v, %wf;
L_PB_ADD_TOK:
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %pt, %addr;
    ld.global.f32 %tv, [%addr];
    add.rn.f32 %v, %v, %tv;
    mul.rn.f32 %v, %v, %inv2;
    mul.wide.u32 %addr, %i, 4;
    add.u64 %addr, %po, %addr;
    st.global.f32 [%addr], %v;
    add.u32 %i, %i, 128;
    bra L_PB_OUT;
L_PB_EXIT:
    ret;
}

// ============================================================================
// 7. blocks_ple_gelu_mul_f32
//    Grid:  (ceil(d_ple / 128), m, 1), Block: 128 threads
//    out[m, j] = gelu_pytorch_tanh(gate[m, j]) * ple_in[(m * L + l) * d_ple + j]
// ============================================================================
.visible .entry blocks_ple_gelu_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_ple_in,
    .param .u64 p_out,
    .param .u32 p_num_layers,
    .param .u32 p_layer_idx,
    .param .u32 p_d_ple
) {
    .reg .u64 %pg, %pp, %po, %off, %addr;
    .reg .u32 %j, %m, %nl, %l, %dp, %ridx, %tx;
    .reg .f32 %g, %u, %g3, %z, %az, %e, %num, %den, %t, %nt, %res;
    .reg .pred %p, %pneg;

    ld.param.u64 %pg, [p_gate];
    ld.param.u64 %pp, [p_ple_in];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %nl, [p_num_layers];
    ld.param.u32 %l, [p_layer_idx];
    ld.param.u32 %dp, [p_d_ple];

    mov.u32 %j, %ctaid.x;
    shl.b32 %j, %j, 7;
    mov.u32 %tx, %tid.x;
    add.u32 %j, %j, %tx;
    setp.ge.u32 %p, %j, %dp;
    @%p bra L_PGM_EXIT;

    mov.u32 %m, %ctaid.y;
    mad.lo.u32 %ridx, %m, %dp, %j;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pg, %off;
    ld.global.f32 %g, [%addr];

    mad.lo.u32 %ridx, %m, %nl, %l;
    mad.lo.u32 %ridx, %ridx, %dp, %j;
    mul.wide.u32 %addr, %ridx, 4;
    add.u64 %addr, %pp, %addr;
    ld.global.f32 %u, [%addr];

    mul.rn.f32 %g3, %g, %g;
    mul.rn.f32 %g3, %g3, %g;
    fma.rn.f32 %z, 0f3d372713, %g3, %g;      // 0.044715f
    mul.rn.f32 %z, %z, 0f3f4c422a;           // 0.7978845608f
    abs.f32 %az, %z;
    mul.rn.f32 %e, %az, 0fc038aa3b;          // -2.0 * log2(e)
    ex2.approx.f32 %e, %e;
    sub.rn.f32 %num, 0f3f800000, %e;
    add.rn.f32 %den, 0f3f800000, %e;
    div.rn.f32 %t, %num, %den;
    setp.lt.f32 %pneg, %z, 0f00000000;
    neg.f32 %nt, %t;
    selp.f32 %t, %nt, %t, %pneg;
    add.rn.f32 %t, %t, 0f3f800000;
    mul.rn.f32 %res, %g, 0f3f000000;
    mul.rn.f32 %res, %res, %t;
    mul.rn.f32 %res, %res, %u;

    add.u64 %addr, %po, %off;
    st.global.f32 [%addr], %res;
L_PGM_EXIT:
    ret;
}

// ============================================================================
// 8. blocks_vec_scale_inplace_f32
//    Grid:  (ceil(n / 128), 1, 1), Block: 128 threads
//    x[i] *= scalar
// ============================================================================
.visible .entry blocks_vec_scale_inplace_f32(
    .param .u64 p_x,
    .param .u32 p_n,
    .param .f32 p_scalar
) {
    .reg .u64 %px, %off, %addr;
    .reg .u32 %idx, %n, %tx;
    .reg .f32 %v, %sc;
    .reg .pred %p;

    ld.param.u64 %px, [p_x];
    ld.param.u32 %n, [p_n];
    ld.param.f32 %sc, [p_scalar];

    mov.u32 %idx, %ctaid.x;
    shl.b32 %idx, %idx, 7;
    mov.u32 %tx, %tid.x;
    add.u32 %idx, %idx, %tx;
    setp.ge.u32 %p, %idx, %n;
    @%p bra L_VS_EXIT;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %px, %off;
    ld.global.f32 %v, [%addr];
    mul.rn.f32 %v, %v, %sc;
    st.global.f32 [%addr], %v;
L_VS_EXIT:
    ret;
}
"#;
