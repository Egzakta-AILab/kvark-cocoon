//! Production `BlockEngine` `B2` Standard Latent MLA + Decoupled DSA Indexer
//! + Grouped Sigmoid+Bias MoE Router PTX Kernels (`ptx_blocks_mla_b2.rs`).
//!
//! Brand-new additive pure-ASCII PTX 8.0 (`sm_80` portable across Ampere, Ada, Hopper,
//! and Blackwell; never modifies any frozen PTX module). Machine-checked hardware,
//! algebraic, memory-safety, and Split-KV bounds live in
//! `proofs/block_engine_b2_mla_dsa_safety.lean`.
//!
//! Kernels:
//!  1. `blocks_mla_kv_prep_paged_f32`: RMSNorm `c_kv[r_kv]` + RoPE `k_pe[d_rope]` -> BF16 Paged Latent Pool.
//!  2. `blocks_mla_q_absorb_f32`: Exact query absorption `q_abs = q_nope * W_UK_T` (`0-ULP` warp-butterfly).
//!  3. `blocks_mla_q_rope_copy_f32`: Apply RoPE (split-half or interleaved) to `q_pe` into `[r_kv..r_kv+d_rope)`.
//!  4. `blocks_mla_paged_attn_split_f32`: `S=16` Split-KV Latent MLA attention (unified Dense + Decoupled DSA).
//!  5. `blocks_mla_paged_attn_merge_f32`: Fixed ascending `s=0..16` Split-KV merge -> `o_lat[m, N_h, r_kv]`.
//!  6. `blocks_mla_o_unabsorb_f32`: Exact output un-absorption `o = o_lat * W_UV` (`0-ULP` warp-butterfly).
//!  7. `blocks_dsa_k_prep_paged_f32`: Decoupled DSA indexer key LayerNorm/RMSNorm + partial RoPE -> BF16 Paged Pool.
//!  8. `blocks_dsa_q_rope_f32`: Decoupled DSA indexer query partial RoPE (`0..d_rope`).
//!  9. `blocks_dsa_indexer_score_paged_f32`: Exact causal Lightning Indexer `sum_h w_h * ReLU(q_h . k_t)`.
//! 10. `blocks_dsa_topk_select_f32`: Deterministic Top-K (`K <= 2048`) with bitonic sort to ascending token order.
//! 11. `blocks_moe_router_grouped_sigmoid_topk_f32`: DeepSeek-V3/GLM-5/Kimi-K2 grouped sigmoid+bias top-k router.

/// Canonical LF-normalized source bytes for deterministic cross-platform SHA-256 provenance.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_blocks_mla_b2.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

pub const PTX_BLOCKS_MLA_B2: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_mla_kv_prep_paged_f32
//    Grid: (m, 1, 1), Block: (128, 1, 1), SMEM: 16 B
// ============================================================================
.visible .entry blocks_mla_kv_prep_paged_f32(
    .param .u64 p_kv_a,
    .param .u64 p_norm_w,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_lat_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_r_kv,
    .param .u32 p_d_rope,
    .param .f32 p_eps,
    .param .u32 p_unit_off,
    .param .u32 p_interleaved,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<6>;
    .reg .u16 %h<4>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_kv_a];
    ld.param.u64 %rd1, [p_norm_w];
    ld.param.u64 %rd2, [p_cos];
    ld.param.u64 %rd3, [p_sin];
    ld.param.u64 %rd4, [p_lat_pool];
    ld.param.u64 %rd5, [p_block_tables];
    ld.param.u64 %rd6, [p_slot_ids];
    ld.param.u64 %rd7, [p_pos_arr];
    ld.param.u32 %r10, [p_max_blocks];
    ld.param.u32 %r11, [p_r_kv];
    ld.param.u32 %r12, [p_d_rope];
    ld.param.f32 %f10, [p_eps];
    ld.param.u32 %r13, [p_unit_off];
    ld.param.u32 %r14, [p_interleaved];
    ld.param.u32 %r15, [p_batched];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;

    setp.ne.u32 %p0, %r15, 0;
    @%p0 bra L_MKP_BAT;
    ld.global.u32 %r4, [%rd6];
    ld.global.u32 %r5, [%rd7];
    add.u32 %r5, %r5, %r1;
    bra L_MKP_META;
L_MKP_BAT:
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.u32 %r4, [%rd11];
    add.u64 %rd11, %rd7, %rd10;
    ld.global.u32 %r5, [%rd11];
L_MKP_META:

    add.u32 %r16, %r11, %r12;
    mul.wide.u32 %rd12, %r1, %r16;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;

    shr.u32 %r6, %r5, 6;
    and.b32 %r7, %r5, 63;
    mad.lo.u32 %r8, %r4, %r10, %r6;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.u32 %r9, [%rd10];
    shl.b32 %r9, %r9, 6;
    add.u32 %r9, %r9, %r7;
    mul.wide.u32 %rd13, %r9, %r16;
    shl.b64 %rd13, %rd13, 1;
    add.u64 %rd13, %rd4, %rd13;

    // Pass 1: RMSNorm sum of squares over [0..r_kv)
    mov.f32 %f0, 0f00000000;
    mov.u32 %r20, %r0;
L_MKP_SS:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_MKP_SS_RED;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f1, [%rd10];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r20, %r20, 128;
    bra L_MKP_SS;

L_MKP_SS_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra L_MKP_SS_SYNC;
    mov.u64 %rd14, sm_w;
    mul.wide.u32 %rd10, %r2, 4;
    add.u64 %rd10, %rd14, %rd10;
    st.shared.f32 [%rd10], %f0;
L_MKP_SS_SYNC:
    bar.sync 0;
    mov.u64 %rd14, sm_w;
    ld.shared.f32 %f1, [%rd14];
    ld.shared.f32 %f2, [%rd14+4];
    ld.shared.f32 %f3, [%rd14+8];
    ld.shared.f32 %f4, [%rd14+12];
    add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f3, %f3, %f4;
    add.rn.f32 %f0, %f1, %f3;
    cvt.rn.f32.u32 %f5, %r11;
    div.rn.f32 %f0, %f0, %f5;
    add.rn.f32 %f0, %f0, %f10;
    sqrt.rn.f32 %f0, %f0;
    div.rn.f32 %f11, 0f3F800000, %f0;

    // Pass 2: normalize c_kv[0..r_kv) and store BF16
    setp.ne.u32 %p2, %r13, 0;
    mov.u32 %r20, %r0;
L_MKP_CKV:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_MKP_ROPE;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f1, [%rd10];
    mul.wide.u32 %rd11, %r20, 2;
    add.u64 %rd15, %rd1, %rd11;
    ld.global.nc.u16 %h0, [%rd15];
    cvt.u32.u16 %r21, %h0;
    shl.b32 %r21, %r21, 16;
    mov.b32 %f2, %r21;
    @%p2 add.rn.f32 %f2, %f2, 0f3F800000;
    mul.rn.f32 %f1, %f1, %f11;
    mul.rn.f32 %f1, %f1, %f2;
    mov.b32 %r22, %f1;
    shr.u32 %r23, %r22, 16;
    and.b32 %r23, %r23, 1;
    add.u32 %r22, %r22, 0x7fff;
    add.u32 %r22, %r22, %r23;
    shr.u32 %r22, %r22, 16;
    cvt.u16.u32 %h1, %r22;
    add.u64 %rd15, %rd13, %rd11;
    st.global.u16 [%rd15], %h1;
    add.u32 %r20, %r20, 128;
    bra L_MKP_CKV;

L_MKP_ROPE:
    // Pass 3: apply RoPE to k_pe[r_kv..r_kv+d_rope) and store BF16
    shr.u32 %r17, %r12, 1;
    mul.wide.u32 %rd16, %r5, %r17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd2, %rd16;
    add.u64 %rd18, %rd3, %rd16;
    setp.ne.u32 %p3, %r14, 0;
    mov.u32 %r20, %r0;
L_MKP_R_LOOP:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_MKP_DONE;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd11, %rd17, %rd10;
    ld.global.nc.f32 %f3, [%rd11];
    add.u64 %rd11, %rd18, %rd10;
    ld.global.nc.f32 %f4, [%rd11];
    @%p3 bra L_MKP_R_INT;
    mov.u32 %r24, %r20;
    add.u32 %r25, %r20, %r17;
    bra L_MKP_R_APPLY;
L_MKP_R_INT:
    shl.b32 %r24, %r20, 1;
    add.u32 %r25, %r24, 1;
L_MKP_R_APPLY:
    add.u32 %r26, %r11, %r24;
    add.u32 %r27, %r11, %r25;
    mul.wide.u32 %rd10, %r26, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f1, [%rd10];
    mul.wide.u32 %rd10, %r27, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f2, [%rd10];

    neg.f32 %f5, %f4;
    mul.rn.f32 %f6, %f1, %f3;
    fma.rn.f32 %f6, %f2, %f5, %f6;
    mul.rn.f32 %f7, %f2, %f3;
    fma.rn.f32 %f7, %f1, %f4, %f7;

    mov.b32 %r22, %f6;
    shr.u32 %r23, %r22, 16; and.b32 %r23, %r23, 1;
    add.u32 %r22, %r22, 0x7fff; add.u32 %r22, %r22, %r23;
    shr.u32 %r22, %r22, 16; cvt.u16.u32 %h0, %r22;
    mul.wide.u32 %rd11, %r26, 2; add.u64 %rd11, %rd13, %rd11;
    st.global.u16 [%rd11], %h0;

    mov.b32 %r22, %f7;
    shr.u32 %r23, %r22, 16; and.b32 %r23, %r23, 1;
    add.u32 %r22, %r22, 0x7fff; add.u32 %r22, %r22, %r23;
    shr.u32 %r22, %r22, 16; cvt.u16.u32 %h1, %r22;
    mul.wide.u32 %rd11, %r27, 2; add.u64 %rd11, %rd13, %rd11;
    st.global.u16 [%rd11], %h1;

    add.u32 %r20, %r20, 128;
    bra L_MKP_R_LOOP;

L_MKP_DONE:
    ret;
}

// ============================================================================
// 2. blocks_mla_q_absorb_f32
//    q_abs[tok, h, r] = sum_{d=0}^{d_nope-1} q_full[tok, h, d] * w_uk_t[h, r, d]
//    Grid: (ceil(r_kv / 4), N_h, m), Block: (128, 1, 1), SMEM: 0 B
// ============================================================================
.visible .entry blocks_mla_q_absorb_f32(
    .param .u64 p_q_full,
    .param .u64 p_w_uk_t,
    .param .u64 p_q_lat,
    .param .u32 p_nq,
    .param .u32 p_d_nope,
    .param .u32 p_d_rope,
    .param .u32 p_r_kv
) {
    .reg .pred %p<4>;
    .reg .u16 %h0;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_q_full];
    ld.param.u64 %rd1, [p_w_uk_t];
    ld.param.u64 %rd2, [p_q_lat];
    ld.param.u32 %r10, [p_nq];
    ld.param.u32 %r11, [p_d_nope];
    ld.param.u32 %r12, [p_d_rope];
    ld.param.u32 %r13, [p_r_kv];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r13;
    @%p0 bra L_MQA_EXIT;

    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ctaid.z;

    mad.lo.u32 %r6, %r5, %r10, %r4;
    add.u32 %r7, %r11, %r12;
    mul.wide.u32 %rd4, %r6, %r7;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mad.lo.u32 %r8, %r4, %r13, %r3;
    mul.wide.u32 %rd5, %r8, %r11;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd1, %rd5;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, %r2;
L_MQA_K:
    setp.ge.u32 %p1, %r9, %r11;
    @%p1 bra L_MQA_RED;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.f32 %f1, [%rd6];
    mul.wide.u32 %rd7, %r9, 2;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.u16 %h0, [%rd7];
    cvt.u32.u16 %r14, %h0;
    shl.b32 %r14, %r14, 16;
    mov.b32 %f2, %r14;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r9, %r9, 32;
    bra L_MQA_K;

L_MQA_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra L_MQA_EXIT;

    add.u32 %r15, %r13, %r12;
    mul.wide.u32 %rd8, %r6, %r15;
    cvt.u64.u32 %rd9, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;

L_MQA_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_mla_q_rope_copy_f32
//    Applies RoPE to q_full[tok, h, d_nope..d_nope+d_rope) -> q_lat[tok, h, r_kv..r_kv+d_rope)
//    Grid: (N_h, m, 1), Block: (128, 1, 1), SMEM: 0 B
// ============================================================================
.visible .entry blocks_mla_q_rope_copy_f32(
    .param .u64 p_q_full,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_lat,
    .param .u64 p_pos_arr,
    .param .u32 p_nq,
    .param .u32 p_d_nope,
    .param .u32 p_d_rope,
    .param .u32 p_r_kv,
    .param .u32 p_interleaved,
    .param .u32 p_batched
) {
    .reg .pred %p<4>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_q_full];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u64 %rd3, [p_q_lat];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u32 %r10, [p_nq];
    ld.param.u32 %r11, [p_d_nope];
    ld.param.u32 %r12, [p_d_rope];
    ld.param.u32 %r13, [p_r_kv];
    ld.param.u32 %r14, [p_interleaved];
    ld.param.u32 %r15, [p_batched];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;

    setp.ne.u32 %p0, %r15, 0;
    @%p0 bra L_MQR_BAT;
    ld.global.u32 %r3, [%rd4];
    add.u32 %r3, %r3, %r2;
    bra L_MQR_META;
L_MQR_BAT:
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd5, %rd4, %rd5;
    ld.global.u32 %r3, [%rd5];
L_MQR_META:

    shr.u32 %r4, %r12, 1;
    mad.lo.u32 %r5, %r2, %r10, %r1;
    add.u32 %r6, %r11, %r12;
    mul.wide.u32 %rd6, %r5, %r6;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;

    add.u32 %r7, %r13, %r12;
    mul.wide.u32 %rd8, %r5, %r7;
    cvt.u64.u32 %rd7, %r13;
    add.u64 %rd8, %rd8, %rd7;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd3, %rd8;

    mul.wide.u32 %rd9, %r3, %r4;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd1, %rd9;
    add.u64 %rd11, %rd2, %rd9;

    setp.ne.u32 %p1, %r14, 0;
    mov.u32 %r8, %r0;
L_MQR_LOOP:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MQR_DONE;
    mul.wide.u32 %rd12, %r8, 4;
    add.u64 %rd13, %rd10, %rd12; ld.global.nc.f32 %f2, [%rd13];
    add.u64 %rd13, %rd11, %rd12; ld.global.nc.f32 %f3, [%rd13];
    @%p1 bra L_MQR_INT;
    mov.u32 %r16, %r8;
    add.u32 %r17, %r8, %r4;
    bra L_MQR_APPLY;
L_MQR_INT:
    shl.b32 %r16, %r8, 1;
    add.u32 %r17, %r16, 1;
L_MQR_APPLY:
    mul.wide.u32 %rd12, %r16, 4;
    add.u64 %rd13, %rd6, %rd12; ld.global.f32 %f0, [%rd13];
    mul.wide.u32 %rd14, %r17, 4;
    add.u64 %rd15, %rd6, %rd14; ld.global.f32 %f1, [%rd15];

    neg.f32 %f4, %f3;
    mul.rn.f32 %f5, %f0, %f2;
    fma.rn.f32 %f5, %f1, %f4, %f5;
    mul.rn.f32 %f6, %f1, %f2;
    fma.rn.f32 %f6, %f0, %f3, %f6;

    add.u64 %rd13, %rd8, %rd12; st.global.f32 [%rd13], %f5;
    add.u64 %rd15, %rd8, %rd14; st.global.f32 [%rd15], %f6;

    add.u32 %r8, %r8, 128;
    bra L_MQR_LOOP;

L_MQR_DONE:
    ret;
}

// ============================================================================
// 4. blocks_mla_paged_attn_split_f32
//    S=16 Split-KV Paged Latent MLA Attention (Unified Dense Causal + Decoupled DSA Top-K)
//    Grid: (N_h, m, 16), Block: (128, 1, 1), SMEM: 4,112 B (sm_o[1024] + sm_w[4])
// ============================================================================
.visible .entry blocks_mla_paged_attn_split_f32(
    .param .u64 p_q_lat,
    .param .u64 p_lat_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_dsa_idx,
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_r_kv,
    .param .u32 p_d_rope,
    .param .u32 p_index_topk,
    .param .f32 p_scale,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 sm_o[1024];
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<8>;
    .reg .u16 %h<2>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q_lat];
    ld.param.u64 %rd1, [p_lat_pool];
    ld.param.u64 %rd2, [p_block_tables];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u64 %rd5, [p_dsa_idx];
    ld.param.u64 %rd6, [p_part_ml];
    ld.param.u64 %rd7, [p_part_o];
    ld.param.u32 %r10, [p_max_blocks];
    ld.param.u32 %r11, [p_nq];
    ld.param.u32 %r12, [p_r_kv];
    ld.param.u32 %r13, [p_d_rope];
    ld.param.u32 %r14, [p_index_topk];
    ld.param.f32 %f14, [p_scale];
    ld.param.u32 %r15, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ctaid.z;

    setp.ne.u32 %p0, %r15, 0;
    @%p0 bra L_MAS_BAT;
    ld.global.u32 %r6, [%rd3];
    ld.global.u32 %r7, [%rd4];
    add.u32 %r7, %r7, %r4;
    bra L_MAS_META;
L_MAS_BAT:
    mul.wide.u32 %rd10, %r4, 4;
    add.u64 %rd11, %rd3, %rd10; ld.global.u32 %r6, [%rd11];
    add.u64 %rd11, %rd4, %rd10; ld.global.u32 %r7, [%rd11];
L_MAS_META:

    add.u32 %r8, %r7, 1;
    setp.ne.u64 %p1, %rd5, 0;
    setp.gt.u32 %p2, %r14, 0;
    setp.lt.u32 %p3, %r14, %r8;
    and.pred %p1, %p1, %p2;
    and.pred %p1, %p1, %p3;
    selp.u32 %r9, %r14, %r8, %p1;

    // Zero sm_o[0..r_kv)
    mov.u64 %rd12, sm_o;
    mov.u32 %r16, %r0;
L_MAS_Z:
    setp.ge.u32 %p4, %r16, %r12;
    @%p4 bra L_MAS_Z_DONE;
    mul.wide.u32 %rd10, %r16, 4;
    add.u64 %rd10, %rd12, %rd10;
    st.shared.f32 [%rd10], 0f00000000;
    add.u32 %r16, %r16, 128;
    bra L_MAS_Z;
L_MAS_Z_DONE:
    bar.sync 0;

    add.u32 %r17, %r12, %r13;
    mad.lo.u32 %r18, %r4, %r11, %r3;
    mul.wide.u32 %rd13, %r18, %r17;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd0, %rd13;

    mul.wide.u32 %rd14, %r4, %r14;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd5, %rd14;

    mov.f32 %f10, 0fFF7FFFFF;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r20, %r5;
L_MAS_T:
    setp.ge.u32 %p4, %r20, %r9;
    @%p4 bra L_MAS_STORE;

    @!%p1 bra L_MAS_DENSE_T;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd14, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    bra L_MAS_KV_ADDR;
L_MAS_DENSE_T:
    mov.u32 %r21, %r20;
L_MAS_KV_ADDR:
    shr.u32 %r22, %r21, 6;
    and.b32 %r23, %r21, 63;
    mad.lo.u32 %r24, %r6, %r10, %r22;
    mul.wide.u32 %rd10, %r24, 4;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.u32 %r25, [%rd10];
    shl.b32 %r25, %r25, 6;
    add.u32 %r25, %r25, %r23;
    mul.wide.u32 %rd15, %r25, %r17;
    shl.b64 %rd15, %rd15, 1;
    add.u64 %rd15, %rd1, %rd15;

    // Dot product over lat_dim = r_kv + d_rope
    mov.f32 %f0, 0f00000000;
    mov.u32 %r26, %r0;
L_MAS_DOT:
    setp.ge.u32 %p5, %r26, %r17;
    @%p5 bra L_MAS_DOT_RED;
    mul.wide.u32 %rd10, %r26, 4;
    add.u64 %rd10, %rd13, %rd10;
    ld.global.nc.f32 %f1, [%rd10];
    mul.wide.u32 %rd11, %r26, 2;
    add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %h0, [%rd11];
    cvt.u32.u16 %r27, %h0;
    shl.b32 %r27, %r27, 16;
    mov.b32 %f2, %r27;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r26, %r26, 128;
    bra L_MAS_DOT;

L_MAS_DOT_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    setp.eq.u32 %p5, %r2, 0;
    @!%p5 bra L_MAS_DOT_SYNC;
    mov.u64 %rd16, sm_w;
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd10, %rd16, %rd10;
    st.shared.f32 [%rd10], %f0;
L_MAS_DOT_SYNC:
    bar.sync 0;
    mov.u64 %rd16, sm_w;
    ld.shared.f32 %f1, [%rd16];
    ld.shared.f32 %f2, [%rd16+4];
    ld.shared.f32 %f3, [%rd16+8];
    ld.shared.f32 %f4, [%rd16+12];
    add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f3, %f3, %f4;
    add.rn.f32 %f5, %f1, %f3;
    mul.rn.f32 %f5, %f5, %f14;

    // Online softmax update
    setp.eq.f32 %p6, %f11, 0f00000000;
    max.f32 %f6, %f10, %f5;
    selp.f32 %f6, %f5, %f6, %p6;

    sub.rn.f32 %f7, %f10, %f6;
    mul.rn.f32 %f7, %f7, 0f3FB8AA3B;
    ex2.approx.f32 %f7, %f7;
    selp.f32 %f7, 0f00000000, %f7, %p6;

    sub.rn.f32 %f8, %f5, %f6;
    mul.rn.f32 %f8, %f8, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f8;

    fma.rn.f32 %f11, %f11, %f7, %f8;
    mov.f32 %f10, %f6;

    // Accumulate latent value c_kv[0..r_kv) into sm_o
    mov.u32 %r26, %r0;
L_MAS_V:
    setp.ge.u32 %p5, %r26, %r12;
    @%p5 bra L_MAS_T_NEXT;
    mul.wide.u32 %rd10, %r26, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.shared.f32 %f1, [%rd10];
    mul.wide.u32 %rd11, %r26, 2;
    add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %h1, [%rd11];
    cvt.u32.u16 %r28, %h1;
    shl.b32 %r28, %r28, 16;
    mov.b32 %f2, %r28;
    mul.rn.f32 %f1, %f1, %f7;
    fma.rn.f32 %f1, %f8, %f2, %f1;
    st.shared.f32 [%rd10], %f1;
    add.u32 %r26, %r26, 128;
    bra L_MAS_V;

L_MAS_T_NEXT:
    bar.sync 0;
    add.u32 %r20, %r20, 16;
    bra L_MAS_T;

L_MAS_STORE:
    shl.b32 %r29, %r18, 4;
    add.u32 %r29, %r29, %r5;
    setp.eq.u32 %p5, %r0, 0;
    @!%p5 bra L_MAS_ST_O;
    mul.wide.u32 %rd10, %r29, 8;
    add.u64 %rd10, %rd6, %rd10;
    st.global.f32 [%rd10], %f10;
    st.global.f32 [%rd10+4], %f11;
L_MAS_ST_O:
    mul.wide.u32 %rd17, %r29, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd7, %rd17;
    mov.u32 %r26, %r0;
L_MAS_ST_LOOP:
    setp.ge.u32 %p5, %r26, %r12;
    @%p5 bra L_MAS_EXIT;
    mul.wide.u32 %rd10, %r26, 4;
    add.u64 %rd11, %rd12, %rd10;
    ld.shared.f32 %f1, [%rd11];
    add.u64 %rd11, %rd17, %rd10;
    st.global.f32 [%rd11], %f1;
    add.u32 %r26, %r26, 128;
    bra L_MAS_ST_LOOP;

L_MAS_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_mla_paged_attn_merge_f32
//    Fixed ascending s=0..16 reduction -> o_lat[m, N_h, r_kv]
//    Grid: (N_h, m, 1), Block: (128, 1, 1), SMEM: 68 B
// ============================================================================
.visible .entry blocks_mla_paged_attn_merge_f32(
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u64 p_o_lat,
    .param .u32 p_nq,
    .param .u32 p_r_kv
) {
    .shared .align 4 .f32 sm_w[17];
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_part_ml];
    ld.param.u64 %rd1, [p_part_o];
    ld.param.u64 %rd2, [p_o_lat];
    ld.param.u32 %r10, [p_nq];
    ld.param.u32 %r11, [p_r_kv];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mad.lo.u32 %r3, %r2, %r10, %r1;
    shl.b32 %r4, %r3, 4;

    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra L_MAM_SYNC;

    mov.f32 %f0, 0fFF7FFFFF;
    mov.u32 %r5, 0;
L_MAM_MAX:
    setp.ge.u32 %p1, %r5, 16;
    @%p1 bra L_MAM_WT;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 8;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd4+4];
    setp.gt.f32 %p2, %f2, 0f00000000;
    max.f32 %f3, %f0, %f1;
    selp.f32 %f0, %f3, %f0, %p2;
    add.u32 %r5, %r5, 1;
    bra L_MAM_MAX;

L_MAM_WT:
    mov.f32 %f4, 0f00000000;
    mov.u64 %rd5, sm_w;
    mov.u32 %r5, 0;
L_MAM_SUM:
    setp.ge.u32 %p1, %r5, 16;
    @%p1 bra L_MAM_NORM;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd4, %r6, 8;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd4+4];
    setp.gt.f32 %p2, %f2, 0f00000000;
    sub.rn.f32 %f3, %f1, %f0;
    mul.rn.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f3, %f3;
    selp.f32 %f3, %f3, 0f00000000, %p2;
    fma.rn.f32 %f4, %f3, %f2, %f4;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd6, %rd5, %rd6;
    st.shared.f32 [%rd6], %f3;
    add.u32 %r5, %r5, 1;
    bra L_MAM_SUM;

L_MAM_NORM:
    setp.gt.f32 %p2, %f4, 0f00000000;
    div.rn.f32 %f5, 0f3F800000, %f4;
    selp.f32 %f5, %f5, 0f00000000, %p2;
    mov.u32 %r5, 0;
L_MAM_SC:
    setp.ge.u32 %p1, %r5, 16;
    @%p1 bra L_MAM_SYNC;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd6, %rd5, %rd6;
    ld.shared.f32 %f3, [%rd6];
    mul.rn.f32 %f3, %f3, %f5;
    st.shared.f32 [%rd6], %f3;
    add.u32 %r5, %r5, 1;
    bra L_MAM_SC;

L_MAM_SYNC:
    bar.sync 0;

    mov.u64 %rd5, sm_w;
    mul.wide.u32 %rd7, %r3, %r11;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;

    mov.u32 %r7, %r0;
L_MAM_R:
    setp.ge.u32 %p1, %r7, %r11;
    @%p1 bra L_MAM_EXIT;
    mov.f32 %f6, 0f00000000;
    mov.u32 %r5, 0;
L_MAM_S:
    setp.ge.u32 %p2, %r5, 16;
    @%p2 bra L_MAM_ST;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd6, %rd5, %rd6;
    ld.shared.f32 %f7, [%rd6];
    setp.eq.f32 %p3, %f7, 0f00000000;
    @%p3 bra L_MAM_S_NEXT;
    add.u32 %r6, %r4, %r5;
    mul.wide.u32 %rd8, %r6, %r11;
    cvt.u64.u32 %rd9, %r7;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.nc.f32 %f8, [%rd8];
    fma.rn.f32 %f6, %f7, %f8, %f6;
L_MAM_S_NEXT:
    add.u32 %r5, %r5, 1;
    bra L_MAM_S;
L_MAM_ST:
    mul.wide.u32 %rd10, %r7, 4;
    add.u64 %rd10, %rd7, %rd10;
    st.global.f32 [%rd10], %f6;
    add.u32 %r7, %r7, 128;
    bra L_MAM_R;

L_MAM_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_mla_o_unabsorb_f32
//    o[tok, h, v] = sum_{r=0}^{r_kv-1} o_lat[tok, h, r] * w_uv[h, v, r]
//    Grid: (ceil(d_v / 4), N_h, m), Block: (128, 1, 1), SMEM: 0 B
// ============================================================================
.visible .entry blocks_mla_o_unabsorb_f32(
    .param .u64 p_o_lat,
    .param .u64 p_w_uv,
    .param .u64 p_o_out,
    .param .u32 p_nq,
    .param .u32 p_r_kv,
    .param .u32 p_d_v
) {
    .reg .pred %p<4>;
    .reg .u16 %h0;
    .reg .u32 %r<20>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_o_lat];
    ld.param.u64 %rd1, [p_w_uv];
    ld.param.u64 %rd2, [p_o_out];
    ld.param.u32 %r10, [p_nq];
    ld.param.u32 %r11, [p_r_kv];
    ld.param.u32 %r12, [p_d_v];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r3, %r3, %r1;
    setp.ge.u32 %p0, %r3, %r12;
    @%p0 bra L_MOU_EXIT;

    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %ctaid.z;

    mad.lo.u32 %r6, %r5, %r10, %r4;
    mul.wide.u32 %rd4, %r6, %r11;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mad.lo.u32 %r7, %r4, %r12, %r3;
    mul.wide.u32 %rd5, %r7, %r11;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd1, %rd5;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r8, %r2;
L_MOU_K:
    setp.ge.u32 %p1, %r8, %r11;
    @%p1 bra L_MOU_RED;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.f32 %f1, [%rd6];
    mul.wide.u32 %rd7, %r8, 2;
    add.u64 %rd7, %rd5, %rd7;
    ld.global.nc.u16 %h0, [%rd7];
    cvt.u32.u16 %r14, %h0;
    shl.b32 %r14, %r14, 16;
    mov.b32 %f2, %r14;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra L_MOU_K;

L_MOU_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    setp.ne.u32 %p2, %r2, 0;
    @%p2 bra L_MOU_EXIT;

    mul.wide.u32 %rd8, %r6, %r12;
    cvt.u64.u32 %rd9, %r3;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;

L_MOU_EXIT:
    ret;
}

// ============================================================================
// 7. blocks_dsa_k_prep_paged_f32
//    LayerNorm (when p_kn_bias != 0) or RMSNorm + partial RoPE (0..d_rope) -> BF16 Paged DSA Pool
//    Grid: (m, 1, 1), Block: (128, 1, 1), SMEM: 1,040 B (sm_k[256] + sm_w[4])
// ============================================================================
.visible .entry blocks_dsa_k_prep_paged_f32(
    .param .u64 p_k_raw,
    .param .u64 p_kn_w,
    .param .u64 p_kn_b,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_dsa_k_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_d_idx,
    .param .u32 p_d_rope,
    .param .f32 p_eps,
    .param .u32 p_interleaved,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 sm_k[256];
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<6>;
    .reg .u16 %h<4>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_k_raw];
    ld.param.u64 %rd1, [p_kn_w];
    ld.param.u64 %rd2, [p_kn_b];
    ld.param.u64 %rd3, [p_cos];
    ld.param.u64 %rd4, [p_sin];
    ld.param.u64 %rd5, [p_dsa_k_pool];
    ld.param.u64 %rd6, [p_block_tables];
    ld.param.u64 %rd7, [p_slot_ids];
    ld.param.u64 %rd8, [p_pos_arr];
    ld.param.u32 %r10, [p_max_blocks];
    ld.param.u32 %r11, [p_d_idx];
    ld.param.u32 %r12, [p_d_rope];
    ld.param.f32 %f10, [p_eps];
    ld.param.u32 %r13, [p_interleaved];
    ld.param.u32 %r14, [p_batched];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;

    setp.ne.u32 %p0, %r14, 0;
    @%p0 bra L_DKP_BAT;
    ld.global.u32 %r4, [%rd7];
    ld.global.u32 %r5, [%rd8];
    add.u32 %r5, %r5, %r1;
    bra L_DKP_META;
L_DKP_BAT:
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd11, %rd7, %rd10; ld.global.u32 %r4, [%rd11];
    add.u64 %rd11, %rd8, %rd10; ld.global.u32 %r5, [%rd11];
L_DKP_META:

    mul.wide.u32 %rd12, %r1, %r11;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;

    shr.u32 %r6, %r5, 6;
    and.b32 %r7, %r5, 63;
    mad.lo.u32 %r8, %r4, %r10, %r6;
    mul.wide.u32 %rd10, %r8, 4;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.u32 %r9, [%rd10];
    shl.b32 %r9, %r9, 6;
    add.u32 %r9, %r9, %r7;
    mul.wide.u32 %rd13, %r9, %r11;
    shl.b64 %rd13, %rd13, 1;
    add.u64 %rd13, %rd5, %rd13;

    // Mean if LayerNorm (p_kn_b != 0), else mean = 0
    mov.f32 %f11, 0f00000000;
    setp.ne.u64 %p2, %rd2, 0;
    @!%p2 bra L_DKP_VAR;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r20, %r0;
L_DKP_MEAN:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_DKP_MEAN_RED;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f1, [%rd10];
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r20, %r20, 128;
    bra L_DKP_MEAN;
L_DKP_MEAN_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra L_DKP_MEAN_SYNC;
    mov.u64 %rd14, sm_w;
    mul.wide.u32 %rd10, %r2, 4; add.u64 %rd10, %rd14, %rd10;
    st.shared.f32 [%rd10], %f0;
L_DKP_MEAN_SYNC:
    bar.sync 0;
    mov.u64 %rd14, sm_w;
    ld.shared.f32 %f1, [%rd14]; ld.shared.f32 %f2, [%rd14+4];
    ld.shared.f32 %f3, [%rd14+8]; ld.shared.f32 %f4, [%rd14+12];
    add.rn.f32 %f1, %f1, %f2; add.rn.f32 %f3, %f3, %f4; add.rn.f32 %f0, %f1, %f3;
    cvt.rn.f32.u32 %f5, %r11;
    div.rn.f32 %f11, %f0, %f5;
    bar.sync 0;

L_DKP_VAR:
    mov.f32 %f0, 0f00000000;
    mov.u32 %r20, %r0;
L_DKP_VLOOP:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_DKP_VRED;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd12, %rd10;
    ld.global.f32 %f1, [%rd10];
    sub.rn.f32 %f1, %f1, %f11;
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r20, %r20, 128;
    bra L_DKP_VLOOP;
L_DKP_VRED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    setp.eq.u32 %p1, %r3, 0;
    @!%p1 bra L_DKP_VSYNC;
    mov.u64 %rd14, sm_w;
    mul.wide.u32 %rd10, %r2, 4; add.u64 %rd10, %rd14, %rd10;
    st.shared.f32 [%rd10], %f0;
L_DKP_VSYNC:
    bar.sync 0;
    mov.u64 %rd14, sm_w;
    ld.shared.f32 %f1, [%rd14]; ld.shared.f32 %f2, [%rd14+4];
    ld.shared.f32 %f3, [%rd14+8]; ld.shared.f32 %f4, [%rd14+12];
    add.rn.f32 %f1, %f1, %f2; add.rn.f32 %f3, %f3, %f4; add.rn.f32 %f0, %f1, %f3;
    cvt.rn.f32.u32 %f5, %r11;
    div.rn.f32 %f0, %f0, %f5;
    add.rn.f32 %f0, %f0, %f10;
    sqrt.rn.f32 %f0, %f0;
    div.rn.f32 %f12, 0f3F800000, %f0;

    // Write normalized values to sm_k[0..d_idx)
    mov.u64 %rd15, sm_k;
    setp.ne.u64 %p3, %rd1, 0;
    mov.u32 %r20, %r0;
L_DKP_NORM:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_DKP_NSYNC;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd11, %rd12, %rd10;
    ld.global.f32 %f1, [%rd11];
    sub.rn.f32 %f1, %f1, %f11;
    mul.rn.f32 %f1, %f1, %f12;
    @!%p3 bra L_DKP_NB;
    mul.wide.u32 %rd16, %r20, 2; add.u64 %rd16, %rd1, %rd16;
    ld.global.nc.u16 %h0, [%rd16];
    cvt.u32.u16 %r21, %h0; shl.b32 %r21, %r21, 16; mov.b32 %f2, %r21;
    mul.rn.f32 %f1, %f1, %f2;
L_DKP_NB:
    @!%p2 bra L_DKP_SMK;
    mul.wide.u32 %rd16, %r20, 2; add.u64 %rd16, %rd2, %rd16;
    ld.global.nc.u16 %h1, [%rd16];
    cvt.u32.u16 %r21, %h1; shl.b32 %r21, %r21, 16; mov.b32 %f3, %r21;
    add.rn.f32 %f1, %f1, %f3;
L_DKP_SMK:
    add.u64 %rd11, %rd15, %rd10;
    st.shared.f32 [%rd11], %f1;
    add.u32 %r20, %r20, 128;
    bra L_DKP_NORM;
L_DKP_NSYNC:
    bar.sync 0;

    // Apply partial RoPE on [0..d_rope)
    shr.u32 %r15, %r12, 1;
    mul.wide.u32 %rd16, %r5, %r15;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd3, %rd16;
    add.u64 %rd18, %rd4, %rd16;
    setp.ne.u32 %p4, %r13, 0;
    mov.u32 %r20, %r0;
L_DKP_RLOOP:
    setp.ge.u32 %p1, %r20, %r15;
    @%p1 bra L_DKP_RSYNC;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd11, %rd17, %rd10; ld.global.nc.f32 %f3, [%rd11];
    add.u64 %rd11, %rd18, %rd10; ld.global.nc.f32 %f4, [%rd11];
    @%p4 bra L_DKP_RINT;
    mov.u32 %r24, %r20;
    add.u32 %r25, %r20, %r15;
    bra L_DKP_RAPP;
L_DKP_RINT:
    shl.b32 %r24, %r20, 1;
    add.u32 %r25, %r24, 1;
L_DKP_RAPP:
    mul.wide.u32 %rd10, %r24, 4; add.u64 %rd19, %rd15, %rd10; ld.shared.f32 %f1, [%rd19];
    mul.wide.u32 %rd11, %r25, 4; add.u64 %rd20, %rd15, %rd11; ld.shared.f32 %f2, [%rd20];
    neg.f32 %f5, %f4;
    mul.rn.f32 %f6, %f1, %f3; fma.rn.f32 %f6, %f2, %f5, %f6;
    mul.rn.f32 %f7, %f2, %f3; fma.rn.f32 %f7, %f1, %f4, %f7;
    st.shared.f32 [%rd19], %f6;
    st.shared.f32 [%rd20], %f7;
    add.u32 %r20, %r20, 128;
    bra L_DKP_RLOOP;
L_DKP_RSYNC:
    bar.sync 0;

    // Store BF16 to d_dsa_k_pool
    mov.u32 %r20, %r0;
L_DKP_ST:
    setp.ge.u32 %p1, %r20, %r11;
    @%p1 bra L_DKP_EXIT;
    mul.wide.u32 %rd10, %r20, 4; add.u64 %rd10, %rd15, %rd10;
    ld.shared.f32 %f1, [%rd10];
    mov.b32 %r22, %f1;
    shr.u32 %r23, %r22, 16; and.b32 %r23, %r23, 1;
    add.u32 %r22, %r22, 0x7fff; add.u32 %r22, %r22, %r23;
    shr.u32 %r22, %r22, 16; cvt.u16.u32 %h0, %r22;
    mul.wide.u32 %rd11, %r20, 2; add.u64 %rd11, %rd13, %rd11;
    st.global.u16 [%rd11], %h0;
    add.u32 %r20, %r20, 128;
    bra L_DKP_ST;

L_DKP_EXIT:
    ret;
}

// ============================================================================
// 8. blocks_dsa_q_rope_f32
//    In-place partial RoPE (0..d_rope) on q_idx[m, H_I, d_idx]
//    Grid: (H_I, m, 1), Block: (128, 1, 1), SMEM: 0 B
// ============================================================================
.visible .entry blocks_dsa_q_rope_f32(
    .param .u64 p_q_idx,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_pos_arr,
    .param .u32 p_h_idx,
    .param .u32 p_d_idx,
    .param .u32 p_d_rope,
    .param .u32 p_interleaved,
    .param .u32 p_batched
) {
    .reg .pred %p<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_q_idx];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u64 %rd3, [p_pos_arr];
    ld.param.u32 %r10, [p_h_idx];
    ld.param.u32 %r11, [p_d_idx];
    ld.param.u32 %r12, [p_d_rope];
    ld.param.u32 %r13, [p_interleaved];
    ld.param.u32 %r14, [p_batched];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;

    setp.ne.u32 %p0, %r14, 0;
    @%p0 bra L_DQR_BAT;
    ld.global.u32 %r3, [%rd3];
    add.u32 %r3, %r3, %r2;
    bra L_DQR_META;
L_DQR_BAT:
    mul.wide.u32 %rd4, %r2, 4; add.u64 %rd4, %rd3, %rd4;
    ld.global.u32 %r3, [%rd4];
L_DQR_META:

    shr.u32 %r4, %r12, 1;
    mad.lo.u32 %r5, %r2, %r10, %r1;
    mul.wide.u32 %rd5, %r5, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;

    mul.wide.u32 %rd6, %r3, %r4;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;

    setp.ne.u32 %p1, %r13, 0;
    mov.u32 %r6, %r0;
L_DQR_LOOP:
    setp.ge.u32 %p2, %r6, %r4;
    @%p2 bra L_DQR_EXIT;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd10, %rd7, %rd9; ld.global.nc.f32 %f2, [%rd10];
    add.u64 %rd10, %rd8, %rd9; ld.global.nc.f32 %f3, [%rd10];
    @%p1 bra L_DQR_INT;
    mov.u32 %r15, %r6;
    add.u32 %r16, %r6, %r4;
    bra L_DQR_APP;
L_DQR_INT:
    shl.b32 %r15, %r6, 1;
    add.u32 %r16, %r15, 1;
L_DQR_APP:
    mul.wide.u32 %rd9, %r15, 4; add.u64 %rd10, %rd5, %rd9; ld.global.f32 %f0, [%rd10];
    mul.wide.u32 %rd11, %r16, 4; add.u64 %rd12, %rd5, %rd11; ld.global.f32 %f1, [%rd12];
    neg.f32 %f4, %f3;
    mul.rn.f32 %f5, %f0, %f2; fma.rn.f32 %f5, %f1, %f4, %f5;
    mul.rn.f32 %f6, %f1, %f2; fma.rn.f32 %f6, %f0, %f3, %f6;
    st.global.f32 [%rd10], %f5;
    st.global.f32 [%rd12], %f6;
    add.u32 %r6, %r6, 128;
    bra L_DQR_LOOP;

L_DQR_EXIT:
    ret;
}

// ============================================================================
// 9. blocks_dsa_indexer_score_paged_f32
//    Exact causal Lightning Indexer score I[tok, t] = sum_{h=0}^{H_I-1} w[tok,h] * ReLU(q[tok,h] . k[t])
//    Grid: (64, m, 1), Block: (128, 1, 1) (256 warps/tok, 100% CUDA-Graph safe), SMEM: 0 B
// ============================================================================
.visible .entry blocks_dsa_indexer_score_paged_f32(
    .param .u64 p_q_idx,
    .param .u64 p_w_idx,
    .param .u64 p_dsa_k_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_scores,
    .param .u32 p_max_blocks,
    .param .u32 p_h_idx,
    .param .u32 p_d_idx,
    .param .u32 p_index_topk,
    .param .u32 p_score_stride,
    .param .u32 p_batched
) {
    .reg .pred %p<5>;
    .reg .u16 %h0;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_q_idx];
    ld.param.u64 %rd1, [p_w_idx];
    ld.param.u64 %rd2, [p_dsa_k_pool];
    ld.param.u64 %rd3, [p_block_tables];
    ld.param.u64 %rd4, [p_slot_ids];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u64 %rd6, [p_scores];
    ld.param.u32 %r10, [p_max_blocks];
    ld.param.u32 %r11, [p_h_idx];
    ld.param.u32 %r12, [p_d_idx];
    ld.param.u32 %r13, [p_index_topk];
    ld.param.u32 %r14, [p_score_stride];
    ld.param.u32 %r15, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 2;
    add.u32 %r3, %r3, %r1;
    mov.u32 %r4, %ctaid.y;

    setp.ne.u32 %p0, %r15, 0;
    @%p0 bra L_DIS_BAT;
    ld.global.u32 %r5, [%rd4];
    ld.global.u32 %r6, [%rd5];
    add.u32 %r6, %r6, %r4;
    bra L_DIS_META;
L_DIS_BAT:
    mul.wide.u32 %rd10, %r4, 4;
    add.u64 %rd11, %rd4, %rd10; ld.global.u32 %r5, [%rd11];
    add.u64 %rd11, %rd5, %rd10; ld.global.u32 %r6, [%rd11];
L_DIS_META:

    // Exact short-circuit when pos + 1 <= index_topk
    add.u32 %r7, %r6, 1;
    setp.le.u32 %p1, %r7, %r13;
    @%p1 bra L_DIS_EXIT;

    mul.lo.u32 %r8, %r4, %r11;
    mul.wide.u32 %rd12, %r8, %r12;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;

    mul.wide.u32 %rd13, %r8, 4;
    add.u64 %rd13, %rd1, %rd13;

    mul.wide.u32 %rd14, %r4, %r14;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd6, %rd14;

    mov.u32 %r20, %r3;
L_DIS_T:
    setp.ge.u32 %p1, %r20, %r7;
    @%p1 bra L_DIS_EXIT;

    shr.u32 %r21, %r20, 6;
    and.b32 %r22, %r20, 63;
    mad.lo.u32 %r23, %r5, %r10, %r21;
    mul.wide.u32 %rd10, %r23, 4; add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u32 %r24, [%rd10];
    shl.b32 %r24, %r24, 6;
    add.u32 %r24, %r24, %r22;
    mul.wide.u32 %rd15, %r24, %r12;
    shl.b64 %rd15, %rd15, 1;
    add.u64 %rd15, %rd2, %rd15;

    mov.f32 %f6, 0f00000000;
    mov.u32 %r25, 0;
L_DIS_H:
    setp.ge.u32 %p2, %r25, %r11;
    @%p2 bra L_DIS_ST;

    mul.wide.u32 %rd16, %r25, %r12;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd12, %rd16;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r26, %r2;
L_DIS_D:
    setp.ge.u32 %p3, %r26, %r12;
    @%p3 bra L_DIS_RED;
    mul.wide.u32 %rd10, %r26, 4; add.u64 %rd10, %rd16, %rd10;
    ld.global.nc.f32 %f1, [%rd10];
    mul.wide.u32 %rd11, %r26, 2; add.u64 %rd11, %rd15, %rd11;
    ld.global.nc.u16 %h0, [%rd11];
    cvt.u32.u16 %r27, %h0; shl.b32 %r27, %r27, 16; mov.b32 %f2, %r27;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r26, %r26, 32;
    bra L_DIS_D;

L_DIS_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    max.f32 %f0, %f0, 0f00000000;
    mul.wide.u32 %rd10, %r25, 4; add.u64 %rd10, %rd13, %rd10;
    ld.global.nc.f32 %f4, [%rd10];
    fma.rn.f32 %f6, %f4, %f0, %f6;

    add.u32 %r25, %r25, 1;
    bra L_DIS_H;

L_DIS_ST:
    setp.ne.u32 %p3, %r2, 0;
    @%p3 bra L_DIS_T_NEXT;
    mul.wide.u32 %rd10, %r20, 4; add.u64 %rd10, %rd14, %rd10;
    st.global.f32 [%rd10], %f6;
L_DIS_T_NEXT:
    add.u32 %r20, %r20, 256;
    bra L_DIS_T;

L_DIS_EXIT:
    ret;
}

// ============================================================================
// 10. blocks_dsa_topk_select_f32
//     Exact deterministic Top-K (K <= 2048) with tie-break by smaller token idx,
//     sorted to canonical ascending token order via in-place bitonic sort.
//     Grid: (m, 1, 1), Block: (128, 1, 1), SMEM: 8,224 B
// ============================================================================
.visible .entry blocks_dsa_topk_select_f32(
    .param .u64 p_scores,
    .param .u64 p_pos_arr,
    .param .u64 p_out_idx,
    .param .u32 p_index_topk,
    .param .u32 p_score_stride,
    .param .u32 p_batched
) {
    .shared .align 4 .u32 sm_sel[2048];
    .shared .align 4 .f32 sm_v[4];
    .shared .align 4 .u32 sm_i[4];
    .reg .pred %p<8>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_pos_arr];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u32 %r10, [p_index_topk];
    ld.param.u32 %r11, [p_score_stride];
    ld.param.u32 %r12, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;

    setp.ne.u32 %p0, %r12, 0;
    @%p0 bra L_DTS_BAT;
    ld.global.u32 %r4, [%rd1];
    add.u32 %r4, %r4, %r3;
    bra L_DTS_META;
L_DTS_BAT:
    mul.wide.u32 %rd4, %r3, 4; add.u64 %rd4, %rd1, %rd4;
    ld.global.u32 %r4, [%rd4];
L_DTS_META:

    add.u32 %r5, %r4, 1;
    setp.le.u32 %p1, %r5, %r10;
    @%p1 bra L_DTS_EXIT;

    mul.wide.u32 %rd5, %r3, %r11;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;

    mov.u64 %rd6, sm_sel;
    mov.u64 %rd7, sm_v;
    mov.u64 %rd8, sm_i;

    mov.u32 %r15, 0;
L_DTS_K:
    setp.ge.u32 %p1, %r15, %r10;
    @%p1 bra L_DTS_SORT_PREP;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r16, 0xFFFFFFFF;
    mov.u32 %r17, %r0;
L_DTS_SCAN:
    setp.ge.u32 %p2, %r17, %r5;
    @%p2 bra L_DTS_WRED;
    mul.wide.u32 %rd10, %r17, 4; add.u64 %rd10, %rd5, %rd10;
    ld.global.f32 %f1, [%rd10];
    setp.gt.f32 %p3, %f1, %f0;
    setp.eq.f32 %p4, %f1, %f0;
    setp.lt.u32 %p5, %r17, %r16;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f0, %f1, %f0, %p3;
    selp.u32 %r16, %r17, %r16, %p3;
    add.u32 %r17, %r17, 128;
    bra L_DTS_SCAN;

L_DTS_WRED:
    // 32-lane deterministic (val, min-idx) warp butterfly
    mov.u32 %r18, 16;
L_DTS_SHFL:
    setp.eq.u32 %p2, %r18, 0;
    @%p2 bra L_DTS_WR_SM;
    shfl.sync.bfly.b32 %f2, %f0, %r18, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %r19, %r16, %r18, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f2, %f0;
    setp.eq.f32 %p4, %f2, %f0;
    setp.lt.u32 %p5, %r19, %r16;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f0, %f2, %f0, %p3;
    selp.u32 %r16, %r19, %r16, %p3;
    shr.u32 %r18, %r18, 1;
    bra L_DTS_SHFL;

L_DTS_WR_SM:
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra L_DTS_W_SYNC;
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;
    add.u64 %rd11, %rd8, %rd10; st.shared.u32 [%rd11], %r16;
L_DTS_W_SYNC:
    bar.sync 0;

    setp.ne.u32 %p2, %r0, 0;
    @%p2 bra L_DTS_K_SYNC;

    ld.shared.f32 %f3, [%rd7];
    ld.shared.u32 %r20, [%rd8];
    mov.u32 %r21, 1;
L_DTS_4W:
    setp.ge.u32 %p3, %r21, 4;
    @%p3 bra L_DTS_MARK;
    mul.wide.u32 %rd10, %r21, 4;
    add.u64 %rd11, %rd7, %rd10; ld.shared.f32 %f4, [%rd11];
    add.u64 %rd11, %rd8, %rd10; ld.shared.u32 %r22, [%rd11];
    setp.gt.f32 %p4, %f4, %f3;
    setp.eq.f32 %p5, %f4, %f3;
    setp.lt.u32 %p6, %r22, %r20;
    and.pred %p5, %p5, %p6;
    or.pred %p4, %p4, %p5;
    selp.f32 %f3, %f4, %f3, %p4;
    selp.u32 %r20, %r22, %r20, %p4;
    add.u32 %r21, %r21, 1;
    bra L_DTS_4W;

L_DTS_MARK:
    mul.wide.u32 %rd10, %r15, 4;
    add.u64 %rd10, %rd6, %rd10;
    st.shared.u32 [%rd10], %r20;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd5, %rd10;
    st.global.f32 [%rd10], 0f7FC00000;

L_DTS_K_SYNC:
    bar.sync 0;
    add.u32 %r15, %r15, 1;
    bra L_DTS_K;

L_DTS_SORT_PREP:
    // Compute power-of-two P >= index_topk (P <= 2048) and pad tail with 0xFFFFFFFF
    mov.u32 %r24, 1;
L_DTS_POW2:
    setp.ge.u32 %p1, %r24, %r10;
    @%p1 bra L_DTS_PAD;
    shl.b32 %r24, %r24, 1;
    bra L_DTS_POW2;

L_DTS_PAD:
    add.u32 %r25, %r10, %r0;
L_DTS_PAD_L:
    setp.ge.u32 %p1, %r25, %r24;
    @%p1 bra L_DTS_PAD_SYNC;
    mul.wide.u32 %rd10, %r25, 4; add.u64 %rd10, %rd6, %rd10;
    st.shared.u32 [%rd10], 0xFFFFFFFF;
    add.u32 %r25, %r25, 128;
    bra L_DTS_PAD_L;
L_DTS_PAD_SYNC:
    bar.sync 0;

    // Parallel bitonic sort sm_sel[0..P) into strictly ascending order
    mov.u32 %r26, 2;
L_DTS_BS_SZ:
    setp.gt.u32 %p1, %r26, %r24;
    @%p1 bra L_DTS_WRITE;
    shr.u32 %r27, %r26, 1;
L_DTS_BS_ST:
    setp.eq.u32 %p2, %r27, 0;
    @%p2 bra L_DTS_BS_NEXT_SZ;
    mov.u32 %r28, %r0;
L_DTS_BS_I:
    setp.ge.u32 %p3, %r28, %r24;
    @%p3 bra L_DTS_BS_SYNC;
    xor.b32 %r29, %r28, %r27;
    setp.le.u32 %p4, %r29, %r28;
    @%p4 bra L_DTS_BS_I_NEXT;
    mul.wide.u32 %rd10, %r28, 4; add.u64 %rd10, %rd6, %rd10;
    mul.wide.u32 %rd11, %r29, 4; add.u64 %rd11, %rd6, %rd11;
    ld.shared.u32 %r30, [%rd10];
    ld.shared.u32 %r31, [%rd11];
    and.b32 %r32, %r28, %r26;
    setp.eq.u32 %p5, %r32, 0;
    setp.gt.u32 %p6, %r30, %r31;
    setp.lt.u32 %p7, %r30, %r31;
    and.pred %p6, %p5, %p6;
    not.pred %p5, %p5;
    and.pred %p7, %p5, %p7;
    or.pred %p6, %p6, %p7;
    @!%p6 bra L_DTS_BS_I_NEXT;
    st.shared.u32 [%rd10], %r31;
    st.shared.u32 [%rd11], %r30;
L_DTS_BS_I_NEXT:
    add.u32 %r28, %r28, 128;
    bra L_DTS_BS_I;
L_DTS_BS_SYNC:
    bar.sync 0;
    shr.u32 %r27, %r27, 1;
    bra L_DTS_BS_ST;
L_DTS_BS_NEXT_SZ:
    shl.b32 %r26, %r26, 1;
    bra L_DTS_BS_SZ;

L_DTS_WRITE:
    mul.wide.u32 %rd12, %r3, %r10;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd2, %rd12;
    mov.u32 %r28, %r0;
L_DTS_WR_L:
    setp.ge.u32 %p1, %r28, %r10;
    @%p1 bra L_DTS_EXIT;
    mul.wide.u32 %rd10, %r28, 4;
    add.u64 %rd11, %rd6, %rd10; ld.shared.u32 %r30, [%rd11];
    add.u64 %rd11, %rd12, %rd10; st.global.u32 [%rd11], %r30;
    add.u32 %r28, %r28, 128;
    bra L_DTS_WR_L;

L_DTS_EXIT:
    ret;
}

// ============================================================================
// 11. blocks_moe_router_grouped_sigmoid_topk_f32
//     DeepSeek-V3 / GLM-5 / Kimi-K2 grouped sigmoid + e_score_correction_bias top-k router.
//     Grid: (m, 1, 1), Block: (32, 1, 1), SMEM: 8,448 B
// ============================================================================
.visible .entry blocks_moe_router_grouped_sigmoid_topk_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_eids,
    .param .u64 p_ewts,
    .param .u32 p_num_exp,
    .param .u32 p_top_k,
    .param .u32 p_n_group,
    .param .u32 p_topk_group,
    .param .u32 p_norm_topk,
    .param .f32 p_route_scale
) {
    .shared .align 4 .f32 sm_s[1024];
    .shared .align 4 .f32 sm_c[1024];
    .shared .align 4 .f32 sm_g[32];
    .shared .align 4 .u32 sm_gok[32];
    .reg .pred %p<7>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_ewts];
    ld.param.u32 %r10, [p_num_exp];
    ld.param.u32 %r11, [p_top_k];
    ld.param.u32 %r12, [p_n_group];
    ld.param.u32 %r13, [p_topk_group];
    ld.param.u32 %r14, [p_norm_topk];
    ld.param.f32 %f10, [p_route_scale];

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;

    mul.wide.u32 %rd4, %r1, %r10;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mov.u64 %rd5, sm_s;
    mov.u64 %rd6, sm_c;
    setp.ne.u64 %p0, %rd1, 0;

    mov.u32 %r2, %r0;
L_MGS_SIG:
    setp.ge.u32 %p1, %r2, %r10;
    @%p1 bra L_MGS_SYNC;
    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.nc.f32 %f0, [%rd8];
    neg.f32 %f1, %f0;
    mul.rn.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    add.rn.f32 %f1, %f1, 0f3F800000;
    div.rn.f32 %f2, 0f3F800000, %f1;
    mov.f32 %f3, %f2;
    @!%p0 bra L_MGS_ST_S;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd8];
    add.rn.f32 %f3, %f2, %f4;
L_MGS_ST_S:
    add.u64 %rd8, %rd5, %rd7; st.shared.f32 [%rd8], %f2;
    add.u64 %rd8, %rd6, %rd7; st.shared.f32 [%rd8], %f3;
    add.u32 %r2, %r2, 32;
    bra L_MGS_SIG;

L_MGS_SYNC:
    bar.sync 0;
    setp.ne.u32 %p1, %r0, 0;
    @%p1 bra L_MGS_EXIT;

    // Group filtering when n_group > 1 and topk_group < n_group
    setp.gt.u32 %p2, %r12, 1;
    setp.lt.u32 %p3, %r13, %r12;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_MGS_TOPK;

    mov.u64 %rd9, sm_g;
    mov.u64 %rd10, sm_gok;
    div.u32 %r15, %r10, %r12;

    // Compute group score = sum of top-2 scores_for_choice in each group
    mov.u32 %r3, 0;
L_MGS_G:
    setp.ge.u32 %p1, %r3, %r12;
    @%p1 bra L_MGS_GPICK;
    mul.lo.u32 %r4, %r3, %r15;
    add.u32 %r5, %r4, %r15;
    mov.f32 %f5, 0fFF800000;
    mov.f32 %f6, 0fFF800000;
    mov.u32 %r6, %r4;
L_MGS_GE:
    setp.ge.u32 %p2, %r6, %r5;
    @%p2 bra L_MGS_G_ST;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd7, %rd6, %rd7;
    ld.shared.f32 %f0, [%rd7];
    setp.gt.f32 %p3, %f0, %f5;
    @%p3 bra L_MGS_NEW1;
    setp.gt.f32 %p4, %f0, %f6;
    selp.f32 %f6, %f0, %f6, %p4;
    bra L_MGS_GE_N;
L_MGS_NEW1:
    mov.f32 %f6, %f5;
    mov.f32 %f5, %f0;
L_MGS_GE_N:
    add.u32 %r6, %r6, 1;
    bra L_MGS_GE;
L_MGS_G_ST:
    setp.eq.u32 %p2, %r15, 1;
    add.rn.f32 %f7, %f5, %f6;
    selp.f32 %f7, %f5, %f7, %p2;
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd8, %rd9, %rd7; st.shared.f32 [%rd8], %f7;
    add.u64 %rd8, %rd10, %rd7; st.shared.u32 [%rd8], 0;
    add.u32 %r3, %r3, 1;
    bra L_MGS_G;

L_MGS_GPICK:
    mov.u32 %r3, 0;
L_MGS_GK:
    setp.ge.u32 %p1, %r3, %r13;
    @%p1 bra L_MGS_GMASK;
    mov.f32 %f5, 0fFF800000;
    mov.u32 %r7, 0;
    mov.u32 %r4, 0;
L_MGS_GSCAN:
    setp.ge.u32 %p2, %r4, %r12;
    @%p2 bra L_MGS_GMARK;
    mul.wide.u32 %rd7, %r4, 4; add.u64 %rd7, %rd9, %rd7;
    ld.shared.f32 %f0, [%rd7];
    setp.gt.f32 %p3, %f0, %f5;
    selp.f32 %f5, %f0, %f5, %p3;
    selp.u32 %r7, %r4, %r7, %p3;
    add.u32 %r4, %r4, 1;
    bra L_MGS_GSCAN;
L_MGS_GMARK:
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd9, %rd7; st.shared.f32 [%rd8], 0f7FC00000;
    add.u64 %rd8, %rd10, %rd7; st.shared.u32 [%rd8], 1;
    add.u32 %r3, %r3, 1;
    bra L_MGS_GK;

L_MGS_GMASK:
    mov.u32 %r3, 0;
L_MGS_GML:
    setp.ge.u32 %p1, %r3, %r12;
    @%p1 bra L_MGS_TOPK;
    mul.wide.u32 %rd7, %r3, 4; add.u64 %rd7, %rd10, %rd7;
    ld.shared.u32 %r8, [%rd7];
    setp.ne.u32 %p2, %r8, 0;
    @%p2 bra L_MGS_GML_N;
    mul.lo.u32 %r4, %r3, %r15;
    add.u32 %r5, %r4, %r15;
    mov.u32 %r6, %r4;
L_MGS_GM_E:
    setp.ge.u32 %p3, %r6, %r5;
    @%p3 bra L_MGS_GML_N;
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd7, %rd6, %rd7;
    st.shared.f32 [%rd7], 0f7FC00000;
    add.u32 %r6, %r6, 1;
    bra L_MGS_GM_E;
L_MGS_GML_N:
    add.u32 %r3, %r3, 1;
    bra L_MGS_GML;

L_MGS_TOPK:
    mul.wide.u32 %rd11, %r1, %r11;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd2, %rd11;
    add.u64 %rd13, %rd3, %rd11;

    mov.f32 %f8, 0f00000000;
    mov.u32 %r3, 0;
L_MGS_TK:
    setp.ge.u32 %p1, %r3, %r11;
    @%p1 bra L_MGS_FIN;
    mov.f32 %f5, 0fFF800000;
    mov.u32 %r7, 0;
    mov.u32 %r4, 0;
L_MGS_ESCAN:
    setp.ge.u32 %p2, %r4, %r10;
    @%p2 bra L_MGS_EPICK;
    mul.wide.u32 %rd7, %r4, 4; add.u64 %rd7, %rd6, %rd7;
    ld.shared.f32 %f0, [%rd7];
    setp.gt.f32 %p3, %f0, %f5;
    selp.f32 %f5, %f0, %f5, %p3;
    selp.u32 %r7, %r4, %r7, %p3;
    add.u32 %r4, %r4, 1;
    bra L_MGS_ESCAN;
L_MGS_EPICK:
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd6, %rd7; st.shared.f32 [%rd8], 0f7FC00000;
    add.u64 %rd8, %rd5, %rd7; ld.shared.f32 %f9, [%rd8];
    add.rn.f32 %f8, %f8, %f9;
    mul.wide.u32 %rd14, %r3, 4;
    add.u64 %rd15, %rd12, %rd14; st.global.u32 [%rd15], %r7;
    add.u64 %rd15, %rd13, %rd14; st.global.f32 [%rd15], %f9;
    add.u32 %r3, %r3, 1;
    bra L_MGS_TK;

L_MGS_FIN:
    setp.ne.u32 %p1, %r14, 0;
    add.rn.f32 %f11, %f8, 0f1E3CE508;
    div.rn.f32 %f12, %f10, %f11;
    selp.f32 %f12, %f12, %f10, %p1;
    mov.u32 %r3, 0;
L_MGS_SCALE:
    setp.ge.u32 %p2, %r3, %r11;
    @%p2 bra L_MGS_EXIT;
    mul.wide.u32 %rd14, %r3, 4;
    add.u64 %rd15, %rd13, %rd14;
    ld.global.f32 %f0, [%rd15];
    mul.rn.f32 %f0, %f0, %f12;
    st.global.f32 [%rd15], %f0;
    add.u32 %r3, %r3, 1;
    bra L_MGS_SCALE;

L_MGS_EXIT:
    ret;
}
"#;
