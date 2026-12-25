//! Enterprise Server (`ENT`) Batched `MTP=3` (`B = 1..256`) & Hopper 2D-Grid M-Tiled WGMMA Kernels.
//!
//! Standalone PTX module loaded optionally alongside Wave 1 modules — ZERO Wave 1 PTX files
//! or SHA-256 hashes are modified. Pure ASCII PTX (`0x00..=0x7F`), zero external crates,
//! 100% `0-ULP` batch-invariant (`B = 1..=256`).
//!
//! Two PTX modules:
//! 1. `ptx_ent_mtp_sm80()` (`.version 8.0`, `.target sm_80`, loads on sm_80..sm_121 including Hopper):
//!    - `ent_dflash2_{gdn_f32, gdn_bf16s, conv1d_silu, qsa_prep}_verify_k_s0`: register-resident
//!      1-pass `snap_step_cap=1` verify kernels (loads/stores GDN state ONCE instead of 4x).
//!    - `ent_mtp_chain_step_batched_f32`: batched GPU argmax + pos++ + BF16->F32 embed gather
//!      enabling single-CUDA-Graph `k=3` draft chains with ZERO intermediate host syncs.
//!    - `ent_{ple, conv1d, gdn_bf16s, qsa_tail}_rollback_replay_s0`: 1-pass CUDA-Graph-capturable
//!      `snap_step_cap=1` selective rollback+replay (zero host syncs, zero extra HBM passes).
//! 2. `ptx_ent_hopper_mtile()` (`.version 8.4`, `.target sm_90a`, Hopper only):
//!    - `ent_wgmma_bf16_gemm_decode_n32_sk_4s_mtile`: 2D-grid `(ceil(M/64), N/32, sk)` L2-shared `out_proj` & `hc.down`.
//!    - `ent_wgmma_bf16_gemm_decode_n64_sk_4s_mtile`: 2D-grid `(ceil(M/64), N/64, sk)` wide-BN `out_proj` & `hc.down` (`M >= 128`, exact `sk` -> `0-ULP`).
//!    - `ent_wgmma_bf16_multi_decode_128_4s_mtile`: 2D-grid `(ceil(M/64), N/128, 1)` L2-shared `lm_head`.
//!    - `ent_wgmma_bf16_multi_decode_32_4s_mtile`: 2D-grid `(ceil(M/64), N/32, 1)` L2-shared QKVZ/Full-QKV.
//!    - `ent_wgmma_bf16_router_shared_gu_sk_4s_b32_mtile`: 2D-grid `(ceil(M/64), total_tiles, sk)` L2-shared router+shared_gu+scalar+b32 quant.
//!    - `ent_wgmma_bf16_shared_down_raw_sk_n16_mtile`: 2D-grid `(ceil(M/64), H/16, 1)` L2-shared `shared_down`.

use std::fmt::Write;

const PTX_ENT_CHAIN_AND_RB_SM80: &str = r#"
// ============================================================================
// 1. ent_mtp_chain_step_batched_f32
//    Grid: (B, 1, 1), Block: (128, 1, 1).
//    Exact strict-> argmax over 64 partials per batch row bi = ctaid.x,
//    stores best_id -> p_draft_ids[p_step_s * p_B + bi], increments
//    p_pos_arr[bi] (if non-null), and gathers BF16 embed -> F32 p_out_emb[bi].
// ============================================================================
.visible .entry ent_mtp_chain_step_batched_f32(
    .param .u64 p_am_vals,
    .param .u64 p_am_idxs,
    .param .u64 p_emb_bf16,
    .param .u64 p_out_emb,
    .param .u64 p_pos_arr,
    .param .u64 p_draft_ids,
    .param .u32 p_step_s,
    .param .u32 p_B,
    .param .u32 p_h,
    .param .u32 p_vocab
)
{
    .shared .align 4 .u32 s_best_id;
    .reg .pred %p<5>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_am_vals];
    ld.param.u64 %rd1, [p_am_idxs];
    ld.param.u64 %rd2, [p_emb_bf16];
    ld.param.u64 %rd3, [p_out_emb];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u64 %rd5, [p_draft_ids];
    ld.param.u32 %r0,  [p_step_s];
    ld.param.u32 %r13, [p_B];
    ld.param.u32 %r1,  [p_h];
    ld.param.u32 %r2,  [p_vocab];

    mov.u32 %r14, %ctaid.x; // bi in 0..B-1
    mov.u32 %r3,  %tid.x;
    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_EMTP_SYNC;

    cvt.u64.u32 %rd12, %r14;
    shl.b64 %rd12, %rd12, 8; // bi * 64 * 4 bytes
    add.u64 %rd0, %rd0, %rd12;
    add.u64 %rd1, %rd1, %rd12;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r4, 0;
    mov.u32 %r5, 0;
L_EMTP_RED:
    setp.ge.u32 %p1, %r5, 64;
    @%p1 bra L_EMTP_STORE;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];
    ld.global.u32 %r6, [%rd8];
    setp.gt.f32 %p2, %f1, %f0;
    @%p2 mov.f32 %f0, %f1;
    @%p2 mov.u32 %r4, %r6;
    add.u32 %r5, %r5, 1;
    bra L_EMTP_RED;

L_EMTP_STORE:
    mad.lo.u32 %r15, %r0, %r13, %r14; // step_s * B + bi
    cvt.u64.u32 %rd6, %r15;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd5, %rd6;
    st.global.u32 [%rd7], %r4;

    setp.eq.u64 %p3, %rd4, 0;
    @%p3 bra L_EMTP_CLAMP;
    cvt.u64.u32 %rd6, %r14;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.u32 %r7, [%rd7];
    add.u32 %r7, %r7, 1;
    st.global.u32 [%rd7], %r7;

L_EMTP_CLAMP:
    sub.u32 %r8, %r2, 1;
    min.u32 %r9, %r4, %r8;
    st.shared.u32 [s_best_id], %r9;

L_EMTP_SYNC:
    bar.sync 0;

    setp.eq.u64 %p3, %rd2, 0;
    @%p3 bra L_EMTP_EXIT;
    setp.eq.u64 %p4, %rd3, 0;
    @%p4 bra L_EMTP_EXIT;

    ld.shared.u32 %r9, [s_best_id];
    mul.wide.u32 %rd6, %r9, %r1;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;

    mul.wide.u32 %rd13, %r14, %r1;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd3, %rd3, %rd13; // &out_emb[bi, 0]

    mov.u32 %r10, %r3;
L_EMTP_EMB:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra L_EMTP_EXIT;
    cvt.u64.u32 %rd8, %r10;
    shl.b64 %rd9, %rd8, 1;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.nc.u16 %r11, [%rd10];
    shl.b32 %r12, %r11, 16;
    shl.b64 %rd11, %rd8, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.u32 [%rd11], %r12;
    add.u32 %r10, %r10, 128;
    bra L_EMTP_EMB;

L_EMTP_EXIT:
    ret;
}

// ============================================================================
// 2. ent_ple_rollback_replay_s0_f32
//    Grid: (ceil(C/128), B, 1), Block: (128, 1, 1).
//    Restores 9-tap PLE conv buffer from snap_ple[bi] and replays r=1..=nm
//    shifts of p_gvn_save[r*B + bi, c] in registers -> 1 write to states[sid].
//    Skips immediately if nm >= k (zero HBM traffic for accepted slots!).
// ============================================================================
.visible .entry ent_ple_rollback_replay_s0_f32(
    .param .u64 p_snap_ple,
    .param .u64 p_states_base,
    .param .u64 p_gvn_save,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_C,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_snap_ple];
    ld.param.u64 %rd1, [p_states_base];
    ld.param.u64 %rd2, [p_gvn_save];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_nm_b];
    ld.param.u32 %r1,  [p_C];
    ld.param.u32 %r2,  [p_B];
    ld.param.u32 %r3,  [p_k];
    ld.param.u64 %rd5, [p_slot_stride_bytes];

    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_PLERB_EXIT;

    mov.u32 %r6, %ctaid.y; // bi
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.nc.u32 %r7, [%rd7]; // nm = nm_b[bi]
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_PLERB_EXIT;

    add.u64 %rd7, %rd3, %rd6; ld.global.nc.u32 %r8, [%rd7]; // sid = slot_ids[bi]

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; // C * 4
    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; // c * 4

    cvt.u64.u32 %rd9, %r6; mul.lo.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9; add.u64 %rd9, %rd9, %rd8;
    ld.global.f32 %f0, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f1, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f2, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f3, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f4, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f5, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f6, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f7, [%rd9]; add.u64 %rd9, %rd9, %rd7;
    ld.global.f32 %f8, [%rd9];

    mov.u32 %r9, 1; // r = 1..=nm
L_PLERB_LOOP:
    setp.gt.u32 %p2, %r9, %r7;
    @%p2 bra L_PLERB_STORE;
    mad.lo.u32 %r10, %r9, %r2, %r6; // row = r * B + bi
    cvt.u64.u32 %rd10, %r10; mul.lo.u64 %rd10, %rd10, %rd7; add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.f32 %f9, [%rd10];
    mov.f32 %f0, %f1; mov.f32 %f1, %f2; mov.f32 %f2, %f3; mov.f32 %f3, %f4;
    mov.f32 %f4, %f5; mov.f32 %f5, %f6; mov.f32 %f6, %f7; mov.f32 %f7, %f8;
    mov.f32 %f8, %f9;
    add.u32 %r9, %r9, 1;
    bra L_PLERB_LOOP;

L_PLERB_STORE:
    cvt.u64.u32 %rd11, %r8; mul.lo.u64 %rd11, %rd11, %rd5; add.u64 %rd11, %rd1, %rd11; add.u64 %rd11, %rd11, %rd8;
    st.global.f32 [%rd11], %f0; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f1; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f2; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f3; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f4; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f5; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f6; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f7; add.u64 %rd11, %rd11, %rd7;
    st.global.f32 [%rd11], %f8;

L_PLERB_EXIT:
    ret;
}

// ============================================================================
// 3. ent_conv1d_rollback_replay_s0_f32
//    Grid: (ceil(C/128), B, 1), Block: (128, 1, 1).
//    Restores 3-tap conv1d state from snap_c[bi], replays r=0..nm-1 over
//    save_qkv[r*B+bi] writing exact conv1d+SiLU -> out_qkv_conv[r*B+bi]
//    for the subsequent GDN replay kernel, and stores final state ONCE.
// ============================================================================
.visible .entry ent_conv1d_rollback_replay_s0_f32(
    .param .u64 p_snap_c,
    .param .u64 p_states_base,
    .param .u64 p_save_qkv,
    .param .u64 p_w_bf16,
    .param .u64 p_out_qkv_conv,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_C,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0,  [p_snap_c];
    ld.param.u64 %rd1,  [p_states_base];
    ld.param.u64 %rd2,  [p_save_qkv];
    ld.param.u64 %rd3,  [p_w_bf16];
    ld.param.u64 %rd4,  [p_out_qkv_conv];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_nm_b];
    ld.param.u32 %r1,   [p_C];
    ld.param.u32 %r2,   [p_B];
    ld.param.u32 %r3,   [p_k];
    ld.param.u64 %rd7,  [p_slot_stride_bytes];

    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_CVRB_EXIT;

    mov.u32 %r6, %ctaid.y; // bi
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; ld.global.nc.u32 %r7, [%rd9]; // nm = nm_b[bi]
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_CVRB_EXIT;

    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u32 %r8, [%rd9]; // sid

    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // C * 4
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2; // c * 4

    // Load 3-tap snapshot state ONCE
    cvt.u64.u32 %rd12, %r6; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd0, %rd12; add.u64 %rd12, %rd12, %rd11;
    ld.global.f32 %f4, [%rd12];
    add.u64 %rd13, %rd12, %rd10; ld.global.f32 %f5, [%rd13];
    add.u64 %rd14, %rd13, %rd10; ld.global.f32 %f6, [%rd14];

    setp.eq.u32 %p2, %r7, 0;
    @%p2 bra L_CVRB_STORE;

    // Load 4 BF16 weights ONCE
    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd15];
    shl.b32 %r11, %r9,  16;         mov.b32 %f0, %r11;
    and.b32 %r11, %r9,  0xFFFF0000; mov.b32 %f1, %r11;
    shl.b32 %r11, %r10, 16;         mov.b32 %f2, %r11;
    and.b32 %r11, %r10, 0xFFFF0000; mov.b32 %f3, %r11;

    cvt.u64.u32 %rd16, %r2; mul.lo.u64 %rd16, %rd16, %rd10; // step stride B * C * 4
    cvt.u64.u32 %rd17, %r6; mul.lo.u64 %rd17, %rd17, %rd10; add.u64 %rd17, %rd17, %rd11; // bi*C*4 + c*4

    mov.u32 %r12, 0; // r = 0..nm-1
L_CVRB_STEP:
    add.u64 %rd18, %rd2, %rd17; ld.global.nc.f32 %f7, [%rd18];
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    add.u64 %rd18, %rd4, %rd17; st.global.f32 [%rd18], %f8;

    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u32 %r12, %r12, 1;
    setp.lt.u32 %p3, %r12, %r7;
    add.u64 %rd17, %rd17, %rd16;
    @%p3 bra L_CVRB_STEP;

L_CVRB_STORE:
    cvt.u64.u32 %rd12, %r8; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd1, %rd12; add.u64 %rd12, %rd12, %rd11;
    st.global.f32 [%rd12], %f4;
    add.u64 %rd13, %rd12, %rd10; st.global.f32 [%rd13], %f5;
    add.u64 %rd14, %rd13, %rd10; st.global.f32 [%rd14], %f6;

L_CVRB_EXIT:
    ret;
}

// ============================================================================
// 4. ent_qsa_tail_rollback_replay_s0_f32
//    Grid: (B, 1, 1), Block: (128, 1, 1).
//    Restores 4-slot QSA raw_k_tail from snap_tail[bi] and replays r=0..nm-1
//    (cur_pos = base_pos[bi] + r + 1), pooling completed 4-tok blocks into
//    p_k_pool_bf16 identically to L_QVK_K_STEP, and stores final tail ONCE.
// ============================================================================
.visible .entry ent_qsa_tail_rollback_replay_s0_f32(
    .param .u64 p_snap_tail,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_save_qk,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_k_pool_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_base_pos,
    .param .u64 p_nm_b,
    .param .u32 p_max_blocks,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<10>;
    .reg .b16  %h<3>;
    .reg .u32  %r<30>;
    .reg .u64  %rd<24>;
    .reg .f32  %f<18>;
    .reg .f32  %ft0, %ft1, %ft2, %ft3;

    ld.param.u64 %rd0,  [p_snap_tail];
    ld.param.u64 %rd1,  [p_raw_k_tail_base];
    ld.param.u64 %rd2,  [p_save_qk];
    ld.param.u64 %rd3,  [p_knorm_bf16];
    ld.param.u64 %rd4,  [p_cos];
    ld.param.u64 %rd5,  [p_sin];
    ld.param.u64 %rd6,  [p_k_pool_bf16];
    ld.param.u64 %rd7,  [p_block_tables];
    ld.param.u64 %rd8,  [p_slot_ids];
    ld.param.u64 %rd9,  [p_base_pos];
    ld.param.u64 %rd10, [p_nm_b];
    ld.param.u32 %r16,  [p_max_blocks];
    ld.param.u32 %r21,  [p_B];
    ld.param.u32 %r22,  [p_k];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r2, %ctaid.x; // bi
    mov.u32 %r3, %tid.x;   // d in 0..127
    shr.u32 %r4, %r3, 5;   // warp 0..3
    and.b32 %r5, %r3, 31;  // lane 0..31

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11; ld.global.nc.u32 %r23, [%rd12]; // nm
    setp.ge.u32 %p0, %r23, %r22;
    @%p0 bra L_QTRB_EXIT;

    add.u64 %rd12, %rd8, %rd11; ld.global.nc.u32 %r20, [%rd12]; // sid
    add.u64 %rd12, %rd9, %rd11; ld.global.nc.u32 %r24, [%rd12]; // base_pos[bi]

    cvt.u64.u32 %rd19, %r3; shl.b64 %rd19, %rd19, 2; // d * 4
    cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 11; add.u64 %rd13, %rd0, %rd13; add.u64 %rd13, %rd13, %rd19;
    ld.global.f32 %ft0, [%rd13 +    0];
    ld.global.f32 %ft1, [%rd13 +  512];
    ld.global.f32 %ft2, [%rd13 + 1024];
    ld.global.f32 %ft3, [%rd13 + 1536];

    setp.eq.u32 %p1, %r23, 0;
    @%p1 bra L_QTRB_STORE;

    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.u16 %r25, [%rd13]; shl.b32 %r25, %r25, 16; mov.b32 %f15, %r25;
    add.rn.f32 %f15, %f15, 1.0;

    mov.u64 %rd15, s_vec; add.u64 %rd15, %rd15, %rd19;
    mov.u32 %r26, 0; // r = 0..nm-1
L_QTRB_STEP:
    add.u32 %r7, %r24, %r26; add.u32 %r7, %r7, 1; // cur_pos = base_pos + r + 1
    mad.lo.u32 %r27, %r26, %r21, %r2;             // row = r * B + bi
    mul.lo.u32 %r8, %r27, 640; add.u32 %r8, %r8, 512; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.nc.f32 %f3, [%rd12];

    and.b32 %r9, %r7, 3;
    setp.eq.u32 %p2, %r9, 0; @%p2 mov.f32 %ft0, %f3;
    setp.eq.u32 %p3, %r9, 1; @%p3 mov.f32 %ft1, %f3;
    setp.eq.u32 %p4, %r9, 2; @%p4 mov.f32 %ft2, %f3;
    setp.eq.u32 %p5, %r9, 3; @!%p5 bra L_QTRB_NEXT;

    add.rn.f32 %f0, %ft0, %ft1; add.rn.f32 %f2, %ft2, %f3; add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p6, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p6 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];     ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000; add.rn.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f15;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;
    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    shr.u32 %r6, %r7, 2;
    shl.b32 %r10, %r6, 2;
    setp.ge.u32 %p7, %r3, 32;
    @%p7 bra L_QTRB_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd4, %rd14; ld.global.nc.f32 %f8, [%rd16];
    add.u64 %rd16, %rd5, %rd14; ld.global.nc.f32 %f9, [%rd16];
    ld.shared.f32 %f10, [%rd15]; ld.shared.f32 %f11, [%rd15 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd15],       %f12;
    st.shared.f32 [%rd15 + 128], %f13;

L_QTRB_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    cvt.rn.bf16.f32 %h2, %f0;

    shr.u32 %r15, %r6, 4;
    and.b32 %r12, %r6, 15;
    mul.lo.u32 %r11, %r20, %r16; add.u32 %r11, %r11, %r15;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd7, %rd16;
    ld.global.u32 %r13, [%rd16];
    cvt.u64.u32 %rd17, %r13; shl.b64 %rd17, %rd17, 12;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 8; add.u64 %rd17, %rd17, %rd16;
    cvt.u64.u32 %rd16, %r3;  shl.b64 %rd16, %rd16, 1; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd17, %rd6, %rd17;
    st.global.b16 [%rd17], %h2;

L_QTRB_NEXT:
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p8, %r26, %r23;
    @%p8 bra L_QTRB_STEP;

L_QTRB_STORE:
    cvt.u64.u32 %rd20, %r20; shl.b64 %rd20, %rd20, 11; add.u64 %rd20, %rd1, %rd20; add.u64 %rd20, %rd20, %rd19;
    st.global.f32 [%rd20 +    0], %ft0;
    st.global.f32 [%rd20 +  512], %ft1;
    st.global.f32 [%rd20 + 1024], %ft2;
    st.global.f32 [%rd20 + 1536], %ft3;

L_QTRB_EXIT:
    ret;
}
"#;

/// Emit `ent_gdn_rollback_replay_s0_bf16s`: 1-pass register-resident BF16 GDN state rollback+replay
/// (0-ULP bit-identical to `q38_gdn_step_batched_pdl_bf16s`, skipping unneeded Q output).
fn emit_ent_gdn_rollback_replay_s0_bf16s(out: &mut String) {
    out.push_str(
r#"
// ============================================================================
// 5. ent_gdn_rollback_replay_s0_bf16s
//    Grid: (nv=32, 2, B), Block: (128, 1, 1).
//    Skips immediately if nm >= k. Else loads 64 BF16 state elems ONCE from
//    snap_g[bi], replays r=0..nm-1 with exact BF16 round-trip per step, and
//    writes final state ONCE to states_base[sid].
// ============================================================================
.visible .entry ent_gdn_rollback_replay_s0_bf16s(
    .param .u64 p_qkv_conv,
    .param .u64 p_save_a,
    .param .u64 p_save_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_snap_g,
    .param .u64 p_states_base,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_B,
    .param .u32 p_k
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_wsum[4];
    .shared .align 16 .f32 s_meta[4];
    .shared .align 8  .u64 s_dst;

    .reg .pred %p<8>;
    .reg .b32  %pk<2>;
    .reg .b32  %ps<32>;
    .reg .u32  %r<36>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>, %ft<2>, %fk<4>;

    ld.param.u64 %rd22, [p_snap_g];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u64 %rd6,  [p_nm_b];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];
    ld.param.u32 %r32,  [p_k];

    mov.u32 %r13, %ctaid.z; // bi
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd6, %rd20; ld.global.nc.u32 %r31, [%rd21]; // nm
    setp.ge.u32 %p0, %r31, %r32;
    @%p0 bra L_GDRB_EXIT;

    add.u64 %rd21, %rd18, %rd20; ld.global.nc.u32 %r19, [%rd21]; // sid

    mov.u32 %r1, %ctaid.x; // vh
    mov.u32 %r2, %ctaid.y; // v_half 0..1
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;   // warp 0..3
    and.b32 %r6, %r4, 31;  // lane 0..31
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6; add.u32 %r7, %r7, %r28;
    shl.b32 %r8,  %r5, 5;

    // CTA-uniform base + per-thread tile offset within one slot's BF16 GDN state
    shl.b32 %r9, %r1, 14; shl.b32 %r10, %r2, 6; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    cvt.u64.u32 %rd9,  %r19; mul.lo.u64 %rd9,  %rd9,  %rd19; add.u64 %rd9,  %rd5,  %rd9;  add.u64 %rd9,  %rd9,  %rd25;
    setp.eq.u32 %p3, %r4, 0;
    @%p3 st.shared.u64 [s_dst], %rd9;

    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd26, %r10; shl.b64 %rd26, %rd26, 1;
    cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19; add.u64 %rd24, %rd22, %rd24; add.u64 %rd24, %rd24, %rd25; add.u64 %rd24, %rd24, %rd26;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.cs.b32 %ps{i}, [%rd24 + {off:4}];");
    }
    out.push_str(
r#"
    bar.sync 0;
    setp.eq.u32 %p0, %r31, 0;
    @%p0 bra L_GDRB_STORE;

    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22;
    shl.b32 %r22, %r20, 7; // nk * 128
    shl.b32 %r23, %r21, 7; // nv * 128
    shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23; // total qkv stride

    @!%p3 bra L_GDRB_SKIP_W;
    ld.param.u64 %rd3, [p_w0];
    ld.param.u64 %rd4, [p_w1];
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;
    st.shared.f32 [s_meta + 8],  %f12;
    st.shared.f32 [s_meta + 12], %f13;
L_GDRB_SKIP_W:
    setp.eq.u32 %p1, %r6, 0;

    mov.u32 %r33, 0; // r = 0..nm-1
L_GDRB_LOOP:
    ld.param.u64 %rd0, [p_qkv_conv];
    ld.param.u32 %r30, [p_B];
    mad.lo.u32 %r34, %r33, %r30, %r13; // row = r * B + bi
    mul.lo.u32 %r14, %r34, %r24;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f1, [%rd11]; // k[row, kh, d]

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f16;

    setp.lt.u32 %p4, %r4, 64;
    @!%p4 bra L_GDRB_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GDRB_META:
    @!%p3 bra L_GDRB_SYNC1;
    ld.param.u64 %rd1, [p_save_a];
    ld.param.u64 %rd2, [p_save_b];
    ld.param.u32 %r18, [p_nv];
    ld.shared.f32 %f12, [s_meta + 8];
    ld.shared.f32 %f13, [s_meta + 12];
    mul.lo.u32 %r18, %r34, %r18; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GDRB_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GDRB_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GDRB_SYNC1:
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.warp.sync 0xffffffff;

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %ft0, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %ft1, %pk1; mul.rn.f32 %ft0, %ft0, %f14; mul.rn.f32 %ft1, %ft1, %f14; fma.rn.f32 %f0, %ft0, %fk{j}, %f0; fma.rn.f32 %f16, %ft1, %fk{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 3; add.u64 %rd14, %rd14, %rd15;
    ld.shared.v2.f32 {%f6, %f7}, [%rd14];
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %ft0, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %ft1, %pk1; mul.rn.f32 %ft0, %ft0, %f14; mul.rn.f32 %ft1, %ft1, %f14; fma.rn.f32 %f2, %fk{j}, %f6, %ft0; fma.rn.f32 %f3, %fk{j}, %f7, %ft1; cvt.rn.bf16x2.f32 %ps{i}, %f3, %f2;"
            );
        }
    }
    out.push_str(
r#"
    add.u32 %r33, %r33, 1;
    setp.lt.u32 %p5, %r33, %r31;
    @!%p5 bra L_GDRB_STORE;
    bar.sync 0;
    bra L_GDRB_LOOP;

L_GDRB_STORE:
    ld.shared.u64 %rd9, [s_dst];
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd26, %r10; shl.b64 %rd26, %rd26, 1;
    add.u64 %rd9, %rd9, %rd26;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    st.global.cs.b32 [%rd9 + {off:4}], %ps{i};");
    }
    out.push_str(
r#"
L_GDRB_EXIT:
    ret;
}
"#
    );
}

/// Emit Ping-Pong 4-way `v`-split BF16 GDN verify + rollback + parity-flip + sync kernels.
/// - `ent_dflash2_gdn_verify_k_pingpong_bf16s`: Grid `(nv=32, 4, B)`, Block `128`.
///   Only 32 F32 state regs (`%fa0..%fa31`, ~52 regs total -> ~2x H200 SM occupancy!),
///   reads pre-s0 state from `buf[par]` (UNTOUCHED!), writes post-sK state ONCE to `buf[1-par]`
///   (ZERO `snap_g` write -> -33% verify HBM!), 100% 0-ULP identical 4-warp k-reduction order.
/// - `ent_gdn_rollback_pingpong_bf16s`: Grid `(nv=32, 4, B)`, Block `128`.
///   Exits immediately when `nm >= k` (0 HBM). Otherwise reloads untouched pre-s0 state from
///   `buf[par]`, replays `r = 0..=nm` from `p_qkv_conv` / `save_a` / `save_b`, writes back to `buf[par]`.
/// - `ent_flip_gdn_parity_u32`: Grid `(ceil(B/256), 1, 1)`, Block `256`.
///   Flips `parity[sid] ^= 1` for slots with `nm >= k && sid < max_batch`.
/// - `ent_sync_gdn_parity_bf16s`: Grid `(nv=32, 4, B)`, Block `128`.
///   Copies `buf[1] -> buf[0]` for any slot with `parity[sid] != 0` before MTP=0 fallback.
fn emit_ent_gdn_pingpong_bf16s(out: &mut String) {
    out.push_str(
r#"
// ============================================================================
// 6. ent_conv1d_rollback_replay_pre0_f32
//    Grid: (ceil(C/128), B, 1), Block: (128, 1, 1).
//    Loads PRE-s0 3-tap conv1d state from snap_c[bi], replays r = 0..=nm over
//    save_qkv[r*B+bi] writing exact conv1d+SiLU -> out_qkv_conv[r*B+bi], and
//    stores final post-nm state ONCE to states_base[sid]. Exits immediately if nm >= k.
// ============================================================================
.visible .entry ent_conv1d_rollback_replay_pre0_f32(
    .param .u64 p_snap_c,
    .param .u64 p_states_base,
    .param .u64 p_save_qkv,
    .param .u64 p_w_bf16,
    .param .u64 p_out_qkv_conv,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_C,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0,  [p_snap_c];
    ld.param.u64 %rd1,  [p_states_base];
    ld.param.u64 %rd2,  [p_save_qkv];
    ld.param.u64 %rd3,  [p_w_bf16];
    ld.param.u64 %rd4,  [p_out_qkv_conv];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_nm_b];
    ld.param.u32 %r1,   [p_C];
    ld.param.u32 %r2,   [p_B];
    ld.param.u32 %r3,   [p_k];
    ld.param.u64 %rd7,  [p_slot_stride_bytes];

    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_CVP0_EXIT;

    mov.u32 %r6, %ctaid.y; // bi
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; ld.global.nc.u32 %r7, [%rd9]; // nm = nm_b[bi]
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_CVP0_EXIT;

    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u32 %r8, [%rd9]; // sid

    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // C * 4
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2; // c * 4

    // Load PRE-s0 3-tap snapshot state ONCE
    cvt.u64.u32 %rd12, %r6; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd0, %rd12; add.u64 %rd12, %rd12, %rd11;
    ld.global.f32 %f4, [%rd12];
    add.u64 %rd13, %rd12, %rd10; ld.global.f32 %f5, [%rd13];
    add.u64 %rd14, %rd13, %rd10; ld.global.f32 %f6, [%rd14];

    // Load 4 BF16 weights ONCE
    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd15];
    shl.b32 %r11, %r9,  16;         mov.b32 %f0, %r11;
    and.b32 %r11, %r9,  0xFFFF0000; mov.b32 %f1, %r11;
    shl.b32 %r11, %r10, 16;         mov.b32 %f2, %r11;
    and.b32 %r11, %r10, 0xFFFF0000; mov.b32 %f3, %r11;

    cvt.u64.u32 %rd16, %r2; mul.lo.u64 %rd16, %rd16, %rd10; // step stride B * C * 4
    cvt.u64.u32 %rd17, %r6; mul.lo.u64 %rd17, %rd17, %rd10; add.u64 %rd17, %rd17, %rd11; // bi*C*4 + c*4

    mov.u32 %r12, 0; // r = 0..=nm
L_CVP0_STEP:
    add.u64 %rd18, %rd2, %rd17; ld.global.nc.f32 %f7, [%rd18];
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    add.u64 %rd18, %rd4, %rd17; st.global.f32 [%rd18], %f8;

    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u32 %r12, %r12, 1;
    setp.le.u32 %p3, %r12, %r7;
    add.u64 %rd17, %rd17, %rd16;
    @%p3 bra L_CVP0_STEP;

    cvt.u64.u32 %rd12, %r8; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd1, %rd12; add.u64 %rd12, %rd12, %rd11;
    st.global.f32 [%rd12], %f4;
    add.u64 %rd13, %rd12, %rd10; st.global.f32 [%rd13], %f5;
    add.u64 %rd14, %rd13, %rd10; st.global.f32 [%rd14], %f6;

L_CVP0_EXIT:
    ret;
}

// ============================================================================
// 7. ent_dflash2_gdn_verify_k_pingpong_bf16s
//    Grid: (nv=32, 2, B), Block: (128, 1, 1).
//    Wave-1-style 2-col 128B-coalesced ld/st.global.b32 + unpacked %fa/%fb F32
//    state (0B spill, zero double-unpack/double-decay, 0-ULP bit-exact):
//    reads pre-s0 state from buf[par] (untouched!), writes post-sK ONCE to buf[1-par].
// ============================================================================
.visible .entry ent_dflash2_gdn_verify_k_pingpong_bf16s(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_states_alt,
    .param .u64 p_parity,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_batch_b,
    .param .u32 p_k
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_red2[256];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];
    .shared .align 8  .u64 s_dst;

    .reg .pred %p<10>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<36>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>, %fa<32>, %fb<32>, %fk<4>, %fq<4>;

    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_states_alt];
    ld.param.u64 %rd26, [p_parity];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r1,  %ctaid.x; // vh 0..31
    mov.u32 %r2,  %ctaid.y; // v_half 0..1
    mov.u32 %r13, %ctaid.z; // bi 0..B-1
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;   // warp 0..3
    and.b32 %r6,  %r4, 31;  // lane 0..31
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6; add.u32 %r7, %r7, %r28; // v_col = v_half*64 + lane*2 (even)
    shl.b32 %r8,  %r5, 5;   // k_start = warp*32
    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22; // kh
    shl.b32 %r22, %r20, 7;   // nk*128
    shl.b32 %r23, %r21, 7;   // nv*128
    shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23; // qkv stride

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;
    setp.eq.u32 %p3, %r4, 0;

    @!%p3 bra L_GPP_SKIP_W;
    ld.param.u64 %rd3, [p_w0];
    ld.param.u64 %rd4, [p_w1];
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;
    st.shared.f32 [s_meta + 8],  %f12;
    st.shared.f32 [s_meta + 12], %f13;
L_GPP_SKIP_W:

    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r19, [%rd20]; // sid
    cvt.u64.u32 %rd20, %r19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.u32 %r27, [%rd20]; // parity[sid]
    setp.eq.u32 %p6, %r27, 0;

    // CTA-uniform base ptrs for src=buf[par], dst=buf[1-par]
    shl.b32 %r9, %r1, 14; shl.b32 %r10, %r2, 6; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    cvt.u64.u32 %rd20, %r19; mul.lo.u64 %rd20, %rd20, %rd19; add.u64 %rd20, %rd20, %rd25;
    add.u64 %rd21, %rd5,  %rd20; // buf0_cta
    add.u64 %rd24, %rd22, %rd20; // buf1_cta
    selp.u64 %rd9,  %rd21, %rd24, %p6; // src_cta = buf[par]
    selp.u64 %rd27, %rd24, %rd21, %p6; // dst_cta = buf[1 - par]
    @%p3 st.shared.u64 [s_dst], %rd27;

    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd9, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.f32 %fa{i}, [%rd9 + {off:4}];");
    }
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    mov.b32 %pk0, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    mov.u32 %r33, 0;
L_GPP_LOOP:
    ld.param.u64 %rd0, [p_qkv];
    ld.param.u32 %r30, [p_batch_b];
    mad.lo.u32 %r34, %r33, %r30, %r13;
    mul.lo.u32 %r14, %r34, %r24;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f1, [%rd11];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;

    setp.lt.u32 %p4, %r4, 64;
    @!%p4 bra L_GPP_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GPP_META:
    @!%p3 bra L_GPP_SYNC1;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r18, [p_nv];
    ld.shared.f32 %f12, [s_meta + 8];
    ld.shared.f32 %f13, [s_meta + 12];
    mul.lo.u32 %r18, %r34, %r18; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GPP_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GPP_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GPP_SYNC1:
    bar.sync 0;

    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum+16]; ld.shared.f32 %f3, [s_wsum+20]; ld.shared.f32 %f4, [s_wsum+24]; ld.shared.f32 %f5, [s_wsum+28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.warp.sync 0xffffffff;

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{i}, %fa{i}, %f14; mul.rn.f32 %fb{i}, %fb{i}, %f14; fma.rn.f32 %f0, %fa{i}, %fk{j}, %f0; fma.rn.f32 %f16, %fb{i}, %fk{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 3; add.u64 %rd14, %rd14, %rd15;
    ld.shared.v2.f32 {%f6, %f7}, [%rd14];
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15;

    mov.u64 %rd14, s_q; add.u64 %rd14, %rd14, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}]; ld.shared.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd14 + {off:3}];"
        );
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fa{i}, %fk{j}, %f6, %fa{i}; fma.rn.f32 %f0, %fa{i}, %fq{j}, %f0; fma.rn.f32 %fb{i}, %fk{j}, %f7, %fb{i}; fma.rn.f32 %f16, %fb{i}, %fq{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;

    @!%p2 bra L_GPP_STEP_END;
    ld.param.u64 %rd6, [p_out];
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;
    mul.lo.u32 %r16, %r34, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v2.f32 [%rd15], {%f2, %f3};

L_GPP_STEP_END:
    ld.param.u32 %r32, [p_k];
    setp.eq.u32 %p5, %r33, %r32;
    @%p5 bra L_GPP_STORE_FINAL;
"#
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    add.u32 %r33, %r33, 1;
    bra L_GPP_LOOP;

L_GPP_STORE_FINAL:
    ld.shared.u64 %rd27, [s_dst];
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd27, %rd27, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; st.global.cs.b32 [%rd27 + {off:4}], %pk0;"
        );
    }
    out.push_str(
r#"
    ret;
}

// ============================================================================
// 7b. ent_dflash2_gdn_verify_k_pingpong_bf16s_v2
//     Grid: (nv=32, 1, B), Block: (256, 1, 1) -- 2 WGs share 1 CTA per (vh, bi):
//     wg=0 handles v_half=0 (cols 0..63), wg=1 handles v_half=1 (cols 64..127).
//     Computes q/k/a/b/meta ONCE per head (2x less metadata HBM & reduction),
//     uses named partial barriers (bar.sync 1/2, 128) on s_red, and pairs adjacent
//     128B halves of every 256B state row on the same SM. 0-ULP bit-exact!
// ============================================================================
.visible .entry ent_dflash2_gdn_verify_k_pingpong_bf16s_v2(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_states_alt,
    .param .u64 p_parity,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_batch_b,
    .param .u32 p_k
)
.maxntid 256, 1, 1
.minnctapersm 4
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[128];
    .shared .align 16 .f32 s_red[512];
    .shared .align 16 .f32 s_red2[512];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];
    .shared .align 8  .u64 s_dst[2];

    .reg .pred %p<10>, %p_wg;
    .reg .b32  %pk<2>;
    .reg .b32  %ps<32>;
    .reg .u32  %r<38>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>, %ft<2>, %fk<4>, %fq<4>;

    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_states_alt];
    ld.param.u64 %rd26, [p_parity];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r1,  %ctaid.x; // vh 0..31
    mov.u32 %r13, %ctaid.z; // bi 0..B-1
    mov.u32 %r36, %tid.x;   // 0..255
    shr.u32 %r2,  %r36, 7;  // v_half / wg in {0, 1}
    and.b32 %r4,  %r36, 127;// ltid 0..127
    setp.ne.u32 %p_wg, %r2, 0;
    shr.u32 %r5,  %r4, 5;   // local warp 0..3
    and.b32 %r6,  %r4, 31;  // lane 0..31
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6; add.u32 %r7, %r7, %r28; // v_col = wg*64 + lane*2
    shl.b32 %r8,  %r5, 5;   // k_start = warp*32
    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22; // kh
    shl.b32 %r22, %r20, 7;   // nk*128
    shl.b32 %r23, %r21, 7;   // nv*128
    shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23; // qkv stride

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;
    setp.eq.u32 %p3, %r36, 0;

    @!%p3 bra L_GPP2_SKIP_W;
    ld.param.u64 %rd3, [p_w0];
    ld.param.u64 %rd4, [p_w1];
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;
    st.shared.f32 [s_meta + 8],  %f12;
    st.shared.f32 [s_meta + 12], %f13;
L_GPP2_SKIP_W:

    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r19, [%rd20]; // sid
    cvt.u64.u32 %rd20, %r19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.u32 %r27, [%rd20]; // parity[sid]
    setp.eq.u32 %p6, %r27, 0;

    shl.b32 %r9, %r1, 14; shl.b32 %r10, %r2, 6; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    cvt.u64.u32 %rd20, %r19; mul.lo.u64 %rd20, %rd20, %rd19; add.u64 %rd20, %rd20, %rd25;
    add.u64 %rd21, %rd5,  %rd20;
    add.u64 %rd24, %rd22, %rd20;
    selp.u64 %rd9,  %rd21, %rd24, %p6;
    selp.u64 %rd27, %rd24, %rd21, %p6;
    setp.eq.u32 %p4, %r4, 0;
    @!%p4 bra L_GPP2_DST_OK;
    mov.u64 %rd11, s_dst; cvt.u64.u32 %rd12, %r2; shl.b64 %rd12, %rd12, 3; add.u64 %rd11, %rd11, %rd12;
    st.shared.u64 [%rd11], %rd27;
L_GPP2_DST_OK:

    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd9, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.cs.b32 %ps{i}, [%rd9 + {off:4}];");
    }
    out.push_str(
r#"
    mov.u32 %r33, 0;
L_GPP2_LOOP:
    ld.param.u64 %rd0, [p_qkv];
    ld.param.u32 %r30, [p_batch_b];
    mad.lo.u32 %r34, %r33, %r30, %r13;
    mul.lo.u32 %r14, %r34, %r24;

    // wg=0 loads q/k and reduces norms; wg=1 loads ALL 128 floats of v in 1 coalesced 512B transaction!
    @%p_wg bra L_GPP2_LDV;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f1, [%rd11];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;

    @!%p3 bra L_GPP2_SYNC1;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r18, [p_nv];
    ld.shared.f32 %f12, [s_meta + 8];
    ld.shared.f32 %f13, [s_meta + 12];
    mul.lo.u32 %r18, %r34, %r18; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GPP2_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GPP2_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
    bra L_GPP2_SYNC1;

L_GPP2_LDV:
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GPP2_SYNC1:
    bar.sync 0;

    @%p_wg bra L_GPP2_SYNC2;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum+16]; ld.shared.f32 %f3, [s_wsum+20]; ld.shared.f32 %f4, [s_wsum+24]; ld.shared.f32 %f5, [s_wsum+28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

L_GPP2_SYNC2:
    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.sync 0;

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %ft0, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %ft1, %pk1; mul.rn.f32 %ft0, %ft0, %f14; mul.rn.f32 %ft1, %ft1, %f14; fma.rn.f32 %f0, %ft0, %fk{j}, %f0; fma.rn.f32 %f16, %ft1, %fk{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    shl.b32 %r37, %r2, 10; cvt.u64.u32 %rd15, %r37; // wg * 1024B
    mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd15;
    cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    @!%p_wg bar.sync 1, 128;
    @%p_wg  bar.sync 2, 128;
    mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd15;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd16, %r7; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;
    ld.shared.v2.f32 {%f6, %f7}, [%rd14];
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15;

    mov.u64 %rd14, s_q; add.u64 %rd14, %rd14, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}]; ld.shared.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd14 + {off:3}];"
        );
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %ft0, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %ft1, %pk1; mul.rn.f32 %ft0, %ft0, %f14; mul.rn.f32 %ft1, %ft1, %f14; fma.rn.f32 %f3, %fk{j}, %f6, %ft0; fma.rn.f32 %f0, %f3, %fq{j}, %f0; fma.rn.f32 %f4, %fk{j}, %f7, %ft1; fma.rn.f32 %f16, %f4, %fq{j}, %f16; cvt.rn.bf16x2.f32 %ps{i}, %f4, %f3;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd15;
    cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;

    @!%p2 bra L_GPP2_STEP_END;
    ld.param.u64 %rd6, [p_out];
    mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd15;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;
    mul.lo.u32 %r16, %r34, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v2.f32 [%rd15], {%f2, %f3};

L_GPP2_STEP_END:
    ld.param.u32 %r32, [p_k];
    setp.eq.u32 %p5, %r33, %r32;
    @%p5 bra L_GPP2_STORE_FINAL;
    add.u32 %r33, %r33, 1;
    bra L_GPP2_LOOP;

L_GPP2_STORE_FINAL:
    mov.u64 %rd11, s_dst; cvt.u64.u32 %rd12, %r2; shl.b64 %rd12, %rd12, 3; add.u64 %rd11, %rd11, %rd12;
    ld.shared.u64 %rd27, [%rd11];
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd27, %rd27, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    st.global.cs.b32 [%rd27 + {off:4}], %ps{i};");
    }
    out.push_str(
r#"
    ret;
}

// ============================================================================
// 8. ent_gdn_rollback_pingpong_bf16s
//    Grid: (nv=32, 2, B), Block: (128, 1, 1).
//    Wave-1-style 2-col 128B-coalesced ld/st.global.b32 + unpacked %fa/%fb F32
//    state (0B spill, zero double-unpack/double-decay, 0-ULP bit-exact):
//    Exits immediately if nm >= k (0 HBM). Otherwise reloads untouched pre-s0 state
//    from buf[par], replays r = 0..=nm with exact BF16 round-trip, writes back to buf[par].
// ============================================================================
.visible .entry ent_gdn_rollback_pingpong_bf16s(
    .param .u64 p_qkv_conv,
    .param .u64 p_save_a,
    .param .u64 p_save_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_states_alt,
    .param .u64 p_parity,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_B,
    .param .u32 p_k
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_wsum[4];
    .shared .align 16 .f32 s_meta[4];
    .shared .align 8  .u64 s_dst;

    .reg .pred %p<8>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<36>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>, %fa<32>, %fb<32>, %fk<4>;

    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_states_alt];
    ld.param.u64 %rd26, [p_parity];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u64 %rd6,  [p_nm_b];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];
    ld.param.u32 %r32,  [p_k];

    mov.u32 %r13, %ctaid.z; // bi
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd6, %rd20; ld.global.nc.u32 %r31, [%rd21]; // nm
    setp.ge.u32 %p0, %r31, %r32;
    @%p0 bra L_GPRB_EXIT;

    add.u64 %rd21, %rd18, %rd20; ld.global.nc.u32 %r19, [%rd21]; // sid
    cvt.u64.u32 %rd20, %r19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.u32 %r27, [%rd20]; // par
    setp.eq.u32 %p6, %r27, 0;

    mov.u32 %r1, %ctaid.x; // vh
    mov.u32 %r2, %ctaid.y; // v_half 0..1
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;   // warp 0..3
    and.b32 %r6, %r4, 31;  // lane 0..31
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6; add.u32 %r7, %r7, %r28;
    shl.b32 %r8,  %r5, 5;
    setp.eq.u32 %p3, %r4, 0;

    shl.b32 %r9, %r1, 14; shl.b32 %r10, %r2, 6; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    cvt.u64.u32 %rd20, %r19; mul.lo.u64 %rd20, %rd20, %rd19; add.u64 %rd20, %rd20, %rd25;
    add.u64 %rd21, %rd5,  %rd20;
    add.u64 %rd24, %rd22, %rd20;
    selp.u64 %rd9, %rd21, %rd24, %p6; // CTA-uniform src = dst = buf[par]
    @%p3 st.shared.u64 [s_dst], %rd9;

    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd9, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.cs.f32 %fa{i}, [%rd9 + {off:4}];");
    }
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    mov.b32 %pk0, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22;
    shl.b32 %r22, %r20, 7;
    shl.b32 %r23, %r21, 7;
    shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;

    @!%p3 bra L_GPRB_SKIP_W;
    ld.param.u64 %rd3, [p_w0];
    ld.param.u64 %rd4, [p_w1];
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;
    st.shared.f32 [s_meta + 8],  %f12;
    st.shared.f32 [s_meta + 12], %f13;
L_GPRB_SKIP_W:
    setp.eq.u32 %p1, %r6, 0;

    mov.u32 %r33, 0; // r = 0..=nm
L_GPRB_LOOP:
    ld.param.u64 %rd0, [p_qkv_conv];
    ld.param.u32 %r30, [p_B];
    mad.lo.u32 %r34, %r33, %r30, %r13; // row = r * B + bi
    mul.lo.u32 %r14, %r34, %r24;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f1, [%rd11];

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f16;

    setp.lt.u32 %p4, %r4, 64;
    @!%p4 bra L_GPRB_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GPRB_META:
    @!%p3 bra L_GPRB_SYNC1;
    ld.param.u64 %rd1, [p_save_a];
    ld.param.u64 %rd2, [p_save_b];
    ld.param.u32 %r18, [p_nv];
    ld.shared.f32 %f12, [s_meta + 8];
    ld.shared.f32 %f13, [s_meta + 12];
    mul.lo.u32 %r18, %r34, %r18; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GPRB_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GPRB_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GPRB_SYNC1:
    bar.sync 0;
    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.warp.sync 0xffffffff;

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{i}, %fa{i}, %f14; mul.rn.f32 %fb{i}, %fb{i}, %f14; fma.rn.f32 %f0, %fa{i}, %fk{j}, %f0; fma.rn.f32 %f16, %fb{i}, %fk{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 3; add.u64 %rd14, %rd14, %rd15;
    ld.shared.v2.f32 {%f6, %f7}, [%rd14];
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15;
"#
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fa{i}, %fk{j}, %f6, %fa{i}; fma.rn.f32 %fb{i}, %fk{j}, %f7, %fb{i};"
            );
        }
    }
    out.push_str(
r#"
    setp.eq.u32 %p5, %r33, %r31;
    @%p5 bra L_GPRB_STORE;
"#
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    add.u32 %r33, %r33, 1;
    bar.sync 0;
    bra L_GPRB_LOOP;

L_GPRB_STORE:
    ld.shared.u64 %rd9, [s_dst];
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd9, %rd25;
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; st.global.cs.b32 [%rd9 + {off:4}], %pk0;"
        );
    }
    out.push_str(
r#"
L_GPRB_EXIT:
    ret;
}

// ============================================================================
// 9. ent_flip_gdn_parity_u32
//    Grid: (ceil(B/256), 1, 1), Block: (256, 1, 1).
//    For each active bi < B: if nm_b[bi] >= k and sid < max_batch, parity[sid] ^= 1.
// ============================================================================
.visible .entry ent_flip_gdn_parity_u32(
    .param .u64 p_parity,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .u32 p_max_batch
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<6>;

    ld.param.u64 %rd0, [p_parity];
    ld.param.u64 %rd1, [p_slot_ids];
    ld.param.u64 %rd2, [p_nm_b];
    ld.param.u32 %r1,  [p_B];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_max_batch];

    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 8; mov.u32 %r4, %tid.x; add.u32 %r0, %r0, %r4;
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra L_FGP_EXIT;

    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd2, %rd3; ld.global.nc.u32 %r5, [%rd4]; // nm
    setp.lt.u32 %p1, %r5, %r2;
    @%p1 bra L_FGP_EXIT;

    add.u64 %rd4, %rd1, %rd3; ld.global.nc.u32 %r6, [%rd4]; // sid
    setp.ge.u32 %p2, %r6, %r3;
    @%p2 bra L_FGP_EXIT;

    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.u32 %r7, [%rd5];
    xor.b32 %r7, %r7, 1;
    st.global.u32 [%rd5], %r7;

L_FGP_EXIT:
    ret;
}

// ============================================================================
// 10. ent_sync_gdn_parity_bf16s
//     Grid: (nv=32, 2, B), Block: (128, 1, 1).
//     If parity[sid] != 0, copies buf[1] -> buf[0] (128B-coalesced b32) so MTP=0 sees buf[0].
// ============================================================================
.visible .entry ent_sync_gdn_parity_bf16s(
    .param .u64 p_states_base,
    .param .u64 p_states_alt,
    .param .u64 p_parity,
    .param .u64 p_slot_ids,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;

    ld.param.u64 %rd0, [p_states_base];
    ld.param.u64 %rd1, [p_states_alt];
    ld.param.u64 %rd2, [p_parity];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_slot_stride_bytes];

    mov.u32 %r0, %ctaid.z;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd3, %rd5;
    ld.global.nc.u32 %r1, [%rd5]; // sid
    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    ld.global.nc.u32 %r2, [%rd6];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_SGP_EXIT;

    mov.u32 %r3, %ctaid.x; // vh
    mov.u32 %r4, %ctaid.y; // v_half 0..1
    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r5, 5;   // warp
    and.b32 %r7, %r5, 31;  // lane
    shl.b32 %r12, %r7, 1;
    shl.b32 %r8, %r4, 6; add.u32 %r8, %r8, %r12;
    shl.b32 %r9, %r6, 5;
    shl.b32 %r10, %r3, 14; shl.b32 %r11, %r9, 7; add.u32 %r10, %r10, %r11; add.u32 %r10, %r10, %r8;
    cvt.u64.u32 %rd7, %r10; shl.b64 %rd7, %rd7, 1;
    cvt.u64.u32 %rd8, %r1; mul.lo.u64 %rd8, %rd8, %rd4; add.u64 %rd8, %rd8, %rd7;
    add.u64 %rd9,  %rd1, %rd8; // src = alt
    add.u64 %rd10, %rd0, %rd8; // dst = base
"#
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.cs.b32 %pk0, [%rd9 + {off:4}]; st.global.cs.b32 [%rd10 + {off:4}], %pk0;");
    }
    out.push_str(
r#"
L_SGP_EXIT:
    ret;
}
"#
    );
}

/// Extract a single `.visible .entry <name>(...) { ... }` kernel from a PTX source string.
fn extract_ptx_kernel(src: &str, name: &str) -> String {
    let needle = format!(".visible .entry {name}(");
    let start = src
        .find(&needle)
        .unwrap_or_else(|| panic!("ptx_ent_mtp: missing kernel {name}"));
    let tail = &src[start..];
    // Find the first '{' opening the kernel body, then match balanced braces.
    let open_rel = tail
        .find('{')
        .unwrap_or_else(|| panic!("ptx_ent_mtp: missing opening brace for {name}"));
    let bytes = tail.as_bytes();
    let mut depth = 0i32;
    let mut end_rel = None;
    for (i, &b) in bytes.iter().enumerate().skip(open_rel) {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                end_rel = Some(i + 1);
                break;
            }
        }
    }
    let end = end_rel.unwrap_or_else(|| panic!("ptx_ent_mtp: unbalanced braces in {name}"));
    tail[..end].replace("\r\n", "\n")
}

fn replace_once(src: String, target: &str, replacement: &str, ctx: &str) -> String {
    let count = src.matches(target).count();
    assert!(
        count == 1,
        "ptx_ent_mtp ({ctx}): expected 1 match for {target:?}, found {count}"
    );
    src.replacen(target, replacement, 1)
}

/// Complete `sm_80+` PTX module for ENT batched MTP (`B = 1..256`), `verify_k_s0`, and 1-pass rollback+replay.
/// Does NOT modify `ptx_sm120_fast14.rs`; slices its four verified `verify_k_s0` entries cleanly.
pub fn ptx_ent_mtp_sm80() -> String {
    let mut out = String::with_capacity(96 * 1024);
    out.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    let f14_src = crate::ptx_sm120_fast14::build_portable_ptx(9, 0);
    for kname in [
        "sm120_dflash2_gdn_verify_k_s0_f32",
        "sm120_dflash2_conv1d_silu_verify_k_s0_f32",
        "sm120_dflash2_qsa_prep_verify_k_s0_f32",
        "sm120_dflash2_gdn_verify_k_s0_bf16s",
    ] {
        let mut k = extract_ptx_kernel(&f14_src, kname).replace("sm120_dflash2_", "ent_dflash2_");
        if kname == "sm120_dflash2_gdn_verify_k_s0_bf16s" {
            // Compact 32-reg packed BF16x2 state (%ps0..%ps31) + explicit .minnctapersm 7
            // (prevents ptxas CSE from hoisting 64 F32 values across bar.sync: 116 -> <=72 regs,
            // ~2x H200 SM occupancy + streaming .cs cache hints, 100% 0-ULP identical FMA/BF16).
            k = replace_once(
                k,
                "    .param .u32 p_k\n) {",
                "    .param .u32 p_k\n)\n.maxntid 128, 1, 1\n{",
                "gdn_verify_k_s0_bf16s maxntid128",
            );
            k = replace_once(
                k,
                "    .reg .f32  %fa<32>, %fb<32>;",
                "    .reg .b32  %ps<32>;",
                "gdn_verify_k_s0_bf16s reg ps32",
            );
            let mut old_ld = String::new();
            let mut new_ld = String::new();
            for i in 0..32usize {
                let off = i * 256;
                let sp = if i < 10 { " " } else { "" };
                let _ = writeln!(
                    old_ld,
                    "    ld.global.b32 %pk0, [%rd9 + {off:4}]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i},{sp} %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i},{sp} %pk1;"
                );
                let _ = writeln!(new_ld, "    ld.global.cs.b32 %ps{i}, [%rd9 + {off:4}];");
            }
            k = replace_once(k, &old_ld, &new_ld, "gdn_verify_k_s0_bf16s packed loads");

            let mut old_p1 = String::new();
            let mut new_p1 = String::new();
            for i in 0..32usize {
                let off = i * 4;
                let sp = if i < 10 { " " } else { "" };
                let _ = writeln!(
                    old_p1,
                    "    mul.rn.f32 %fa{i},{sp} %fa{i},{sp} %f14; mul.rn.f32 %fb{i},{sp} %fb{i},{sp} %f14; ld.shared.f32 %f1, [%rd11 + {off:3}]; fma.rn.f32 %f0, %fa{i},{sp} %f1, %f0; fma.rn.f32 %f16, %fb{i},{sp} %f1, %f16;"
                );
                let _ = writeln!(
                    new_p1,
                    "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %f2, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %f3, %pk1; mul.rn.f32 %f2, %f2, %f14; mul.rn.f32 %f3, %f3, %f14; ld.shared.f32 %f1, [%rd11 + {off:3}]; fma.rn.f32 %f0, %f2, %f1, %f0; fma.rn.f32 %f16, %f3, %f1, %f16;"
                );
            }
            k = replace_once(k, &old_p1, &new_p1, "gdn_verify_k_s0_bf16s pass1 packed");

            let mut old_p2 = String::new();
            let mut new_p2 = String::new();
            for i in 0..32usize {
                let off = i * 4;
                let sp = if i < 10 { " " } else { "" };
                let _ = writeln!(
                    old_p2,
                    "    ld.shared.f32 %f1, [%rd11 + {off:3}]; ld.shared.f32 %f2, [%rd14 + {off:3}]; fma.rn.f32 %fa{i},{sp} %f1, %f6, %fa{i};{sp} fma.rn.f32 %f0, %fa{i},{sp} %f2, %f0; fma.rn.f32 %fb{i},{sp} %f1, %f7, %fb{i};{sp} fma.rn.f32 %f16, %fb{i},{sp} %f2, %f16;"
                );
                let _ = writeln!(
                    new_p2,
                    "    shl.b32 %pk0, %ps{i}, 16; mov.b32 %f3, %pk0; and.b32 %pk1, %ps{i}, 0xFFFF0000; mov.b32 %f4, %pk1; mul.rn.f32 %f3, %f3, %f14; mul.rn.f32 %f4, %f4, %f14; ld.shared.f32 %f1, [%rd11 + {off:3}]; ld.shared.f32 %f2, [%rd14 + {off:3}]; fma.rn.f32 %f3, %f1, %f6, %f3; fma.rn.f32 %f0, %f3, %f2, %f0; fma.rn.f32 %f4, %f1, %f7, %f4; fma.rn.f32 %f16, %f4, %f2, %f16; cvt.rn.bf16x2.f32 %ps{i}, %f4, %f3;"
                );
            }
            k = replace_once(k, &old_p2, &new_p2, "gdn_verify_k_s0_bf16s pass2 packed");

            let mut old_snap = String::new();
            let mut new_snap = String::from("    @!%p8 bra L_GBVK_RT_DONE;\n");
            for i in 0..32usize {
                let off = i * 256;
                let sp = if i < 10 { " " } else { "" };
                let _ = writeln!(
                    old_snap,
                    "    cvt.rn.bf16x2.f32 %pk0, %fb{i},{sp} %fa{i};{sp} @%p8 st.global.b32 [%rd27 + {off:4}], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i},{sp} %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i},{sp} %pk1;"
                );
                let _ = writeln!(new_snap, "    st.global.cs.b32 [%rd27 + {off:4}], %ps{i};");
            }
            new_snap.push_str("L_GBVK_RT_DONE:\n");
            k = replace_once(k, &old_snap, &new_snap, "gdn_verify_k_s0_bf16s snap packed");

            let mut old_fin = String::new();
            let mut new_fin = String::new();
            for i in 0..32usize {
                let off = i * 256;
                let sp = if i < 10 { " " } else { "" };
                let _ = writeln!(
                    old_fin,
                    "    cvt.rn.bf16x2.f32 %pk0, %fb{i},{sp} %fa{i};{sp} st.global.b32 [%rd9 + {off:4}], %pk0;"
                );
                let _ = writeln!(new_fin, "    st.global.cs.b32 [%rd9 + {off:4}], %ps{i};");
            }
            k = replace_once(k, &old_fin, &new_fin, "gdn_verify_k_s0_bf16s final packed");
        }
        out.push_str(&k);
        out.push_str("\n\n");
    }
    // Emit ent_dflash2_conv1d_silu_verify_k_pre0_f32 (saves PRE-s0 3-tap conv1d state to snap_ring[bi]!)
    {
        let mut kc = extract_ptx_kernel(&f14_src, "sm120_dflash2_conv1d_silu_verify_k_s0_f32")
            .replace("sm120_dflash2_conv1d_silu_verify_k_s0_f32", "ent_dflash2_conv1d_silu_verify_k_pre0_f32");
        kc = replace_once(
            kc,
            "    mov.u32 %r12, 0; // s = 0..=k",
            "    setp.ne.u64 %p2, %rd16, 0;\n\
             \x20   @!%p2 bra L_CVP0_SKIP_SNAP;\n\
             \x20   cvt.u64.u32 %rd18, %r7; mul.lo.u64 %rd18, %rd18, %rd13; add.u64 %rd18, %rd16, %rd18; add.u64 %rd19, %rd18, %rd7;\n\
             \x20   st.global.f32 [%rd19], %f4; add.u64 %rd19, %rd19, %rd6; st.global.f32 [%rd19], %f5; add.u64 %rd19, %rd19, %rd6; st.global.f32 [%rd19], %f6;\n\
             L_CVP0_SKIP_SNAP:\n\
             \x20   mov.u32 %r12, 0; // s = 0..=k",
            "conv1d_pre0 insert pre-s0 snap",
        );
        kc = replace_once(
            kc,
            "    // If s < k and snap_ring != 0: store snapshot (f4, f5, f6) directly from registers!\n\
             \x20   setp.eq.u32 %p1, %r12, 0;\n\
             \x20   setp.ne.u64 %p2, %rd16, 0;\n\
             \x20   and.pred %p1, %p1, %p2;\n\
             \x20   @!%p1 bra L_CVK_NEXT;\n\
             \n\
             \x20   mad.lo.u32 %r13, %r12, %r10, %r7; // s * max_b + bi\n\
             \x20   cvt.u64.u32 %rd18, %r13; mul.lo.u64 %rd18, %rd18, %rd13;\n\
             \x20   add.u64 %rd18, %rd16, %rd18;\n\
             \x20   add.u64 %rd19, %rd18, %rd7;\n\
             \x20   st.global.f32 [%rd19], %f4;\n\
             \x20   add.u64 %rd19, %rd19, %rd6;\n\
             \x20   st.global.f32 [%rd19], %f5;\n\
             \x20   add.u64 %rd19, %rd19, %rd6;\n\
             \x20   st.global.f32 [%rd19], %f6;",
            "    // Pre-s0 snapshot already written before loop.",
            "conv1d_pre0 drop post-s0 snap",
        );
        out.push_str(&kc);
        out.push_str("\n\n");
    }
    out.push_str(PTX_ENT_CHAIN_AND_RB_SM80);
    emit_ent_gdn_rollback_replay_s0_bf16s(&mut out);
    emit_ent_gdn_pingpong_bf16s(&mut out);
    out
}


pub fn ptx_ent_hopper_mtile() -> String {
    let mut out = String::with_capacity(128 * 1024);
    out.push_str(".version 8.4\n.target sm_90a\n.address_size 64\n\n.extern .shared .align 1024 .b8 s_dyn[];\n\n");

    let wgmma_src = crate::ptx_hopper_wgmma::COCOON_NV_HOPPER_WGMMA_PTX;
    let b32_pre_src = crate::ptx_hopper_b32_prefill::COCOON_NV_HOPPER_B32_PREFILL_PTX;
    let b32_opt_src = crate::ptx_hopper_b32_opt::COCOON_NV_HOPPER_B32_OPT_PTX;
    let r35_src = crate::ptx_hopper_r35::COCOON_NV_HOPPER_R35_PTX;

    // 1. ent_wgmma_bf16_gemm_decode_n32_sk_4s_mtile: Grid = (ceil(M/64), N/32, sk)
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_gemm_decode_n32_sk_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_gemm_decode_n32_sk_4s(",
            ".visible .entry ent_wgmma_bf16_gemm_decode_n32_sk_4s_mtile(",
            "n32_sk name",
        );
        k = replace_once(
            k,
            "mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5;  // cta_n = ctaid.x * 32",
            "mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 5;  // cta_n = ctaid.y * 32",
            "n32_sk cta_n",
        );
        k = replace_once(
            k,
            "    sub.u32 %r31, %r10, 1;",
            "    mul.wide.u32 %rd8, %r10, %r11; cvt.u64.u32 %rd9, %r34; mul.lo.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r12; shl.b64 %rd8, %rd8, 1; add.u64 %rd0, %rd0, %rd8;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   cvt.u64.u32 %rd8, %r31; shl.b64 %rd8, %rd8, 2; setp.ne.u64 %p9, %rd5, 0; @%p9 add.u64 %rd5, %rd5, %rd8;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "n32_sk m0",
        );
        k = replace_once(
            k,
            "    mul.wide.u32 %rd8, %r10, %r11; mul.lo.u64 %rd8, %rd8, 1; cvt.u64.u32 %rd9, %r34; mul.lo.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n",
            "",
            "n32_sk drop old split_off",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 1b. ent_wgmma_bf16_gemm_decode_n64_sk_4s_mtile: Grid = (ceil(M/64), N/64, sk)
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_gemm_decode_sk_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_gemm_decode_sk_4s(",
            ".visible .entry ent_wgmma_bf16_gemm_decode_n64_sk_4s_mtile(",
            "n64_sk name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;",
            "    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 6;",
            "n64_sk swap cta_x/y",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 2. ent_wgmma_bf16_multi_decode_128_4s_mtile: Grid = (ceil(M/64), total_n/128, 1)
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_multi_decode_128_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_multi_decode_128_4s(",
            ".visible .entry ent_wgmma_bf16_multi_decode_128_4s_mtile(",
            "m128 name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r34, %ctaid.x;",
            "    mov.u32 %r34, %ctaid.y;",
            "m128 cta_n",
        );
        k = replace_once(
            k,
            "    sub.u32 %r31, %r10, 1;",
            "    mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r12; shl.b64 %rd8, %rd8, 1; add.u64 %rd0, %rd0, %rd8;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "m128 m0",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 3. ent_wgmma_bf16_multi_decode_32_4s_mtile: Grid = (ceil(M/64), total_n/32, 1)
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_multi_decode_32_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_multi_decode_32_4s(",
            ".visible .entry ent_wgmma_bf16_multi_decode_32_4s_mtile(",
            "m32 name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r34, %ctaid.x;",
            "    mov.u32 %r34, %ctaid.y;",
            "m32 cta_n",
        );
        k = replace_once(
            k,
            "    sub.u32 %r31, %r10, 1;",
            "    mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r12; shl.b64 %rd8, %rd8, 1; add.u64 %rd0, %rd0, %rd8;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "m32 m0",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 4. ent_wgmma_bf16_router_shared_gu_sk_4s_b32_mtile: Grid = (ceil(M/64), total_tiles, sh_sk)
    {
        let mut k = extract_ptx_kernel(b32_pre_src, "q4_wgmma_bf16_router_shared_gu_sk_4s_b32");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_router_shared_gu_sk_4s_b32(",
            ".visible .entry ent_wgmma_bf16_router_shared_gu_sk_4s_b32_mtile(",
            "rsgu name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r21, %ctaid.x;",
            "    mov.u32 %r21, %ctaid.y;",
            "rsgu cta_tile",
        );
        k = replace_once(
            k,
            "    sub.u32 %r31, %r10, 1;",
            "    mul.wide.u32 %rd8, %r10, %r11; cvt.u64.u32 %rd9, %r34; mul.lo.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r12; shl.b64 %rd8, %rd8, 1; add.u64 %rd0, %rd0, %rd8;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "rsgu wgmma m0",
        );
        k = replace_once(
            k,
            "    mul.lo.u32 %r38, %r34, %r10;",
            "    mov.u32 %r38, 0;",
            "rsgu zero split_row",
        );
        k = replace_once(
            k,
            "    @%p0 bra L_BR32_SC_EXIT;\n    shl.b32 %r22, %r34, 2;",
            "    @%p0 bra L_BR32_SC_EXIT;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd6, %r31, %r12; shl.b64 %rd6, %rd6, 2; add.u64 %rd1, %rd1, %rd6;\n\
             \x20   cvt.u64.u32 %rd6, %r31; shl.b64 %rd6, %rd6, 2; add.u64 %rd4, %rd4, %rd6;\n\
             \x20   sub.u32 %r10, %r10, %r31; min.u32 %r10, %r10, 64;\n\
             \x20   shl.b32 %r22, %r34, 2;",
            "rsgu scalar m0",
        );
        k = replace_once(
            k,
            "    @%p0 bra L_BR32_Q_EXIT;\n    sub.u32 %r24, %r21, %r23;",
            "    @%p0 bra L_BR32_Q_EXIT;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd6, %r31, %r12; shl.b64 %rd7, %rd6, 2; add.u64 %rd1, %rd1, %rd7;\n\
             \x20   add.u64 %rd2, %rd2, %rd6;\n\
             \x20   shr.u32 %r30, %r12, 5; mul.wide.u32 %rd6, %r31, %r30; shl.b64 %rd6, %rd6, 2; add.u64 %rd4, %rd4, %rd6;\n\
             \x20   sub.u32 %r10, %r10, %r31; min.u32 %r10, %r10, 64;\n\
             \x20   sub.u32 %r24, %r21, %r23;",
            "rsgu quant m0",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 5. ent_wgmma_bf16_shared_down_raw_sk_n16_mtile: Grid = (ceil(M/64), H/16, 1)
    {
        let mut k = extract_ptx_kernel(r35_src, "q4_wgmma_bf16_shared_down_raw_sk_n16");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_shared_down_raw_sk_n16(",
            ".visible .entry ent_wgmma_bf16_shared_down_raw_sk_n16_mtile(",
            "shdn name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4; // cta_n = ctaid.x * 16",
            "    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 4; // cta_n = ctaid.y * 16",
            "shdn cta_n",
        );
        k = replace_once(
            k,
            "    sub.u32 %r31, %r10, 1;",
            "    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 11;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   setp.eq.u32 %p10, %r35, 0;\n\
             \x20   cvt.u64.u32 %rd15, %r31; shl.b64 %rd16, %rd15, 10; shl.b64 %rd17, %rd15, 11;\n\
             \x20   selp.u64 %rd15, %rd16, %rd17, %p10;\n\
             \x20   add.u64 %rd0, %rd0, %rd15;\n\
             \x20   @!%p10 add.u64 %rd1, %rd1, %rd15;\n\
             \x20   mul.wide.u32 %rd15, %r31, %r11; shl.b64 %rd15, %rd15, 2; add.u64 %rd4, %rd4, %rd15;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "shdn m0",
        );
        k = replace_once(
            k,
            "    // Inline 4-wide SK-reduce + SwiGLU -> swizzled s_x\n    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 11;\n",
            "    // Inline 4-wide SK-reduce + SwiGLU -> swizzled s_x\n",
            "shdn drop old rd14",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 6. ent_tc_qsa_gqa_paged_splitk_fp8kv_l2: L2-grouped verify Grid = (1+k, num_splits, 2*B)
    //    (p_row_off holds B; all 1+k verify tokens of the same (bi, kvh, split) co-execute in L2 -> 4x less KV HBM, 0-ULP!)
    {
        let v115_src = crate::ptx_v115_fast::COCOON_NV_V115_FAST_PTX;
        let mut k = extract_ptx_kernel(v115_src, "q4_tc_qsa_gqa_paged_splitk_fp8kv");
        k = replace_once(
            k,
            ".visible .entry q4_tc_qsa_gqa_paged_splitk_fp8kv(",
            ".visible .entry ent_tc_qsa_gqa_paged_splitk_fp8kv_l2(",
            "qsa_gqa_l2 name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r5, %ctaid.y;\n    mov.u32 %r6, %ctaid.x;\n    mov.u32 %r48, %ctaid.z;\n    add.u32 %r7, %r10, %r6;",
            "    mov.u32 %r48, %ctaid.y;\n    mov.u32 %r7, %ctaid.z;\n    and.b32 %r5, %r7, 1;\n    shr.u32 %r7, %r7, 1;\n    mov.u32 %r6, %ctaid.x;\n    mad.lo.u32 %r6, %r6, %r10, %r7;\n    mov.u32 %r7, %r6;",
            "qsa_gqa_l2 ctaid swizzle",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 6b. ent_tc_qsa_gqa_paged_sk16exact_bf16_fp8kv:
    //     Grid = (width, 2, B), Block = 128.
    //     Fuses exact left-to-right Split-K=16 online-softmax merge in registers + sigmoid(gate) + BF16 pack
    //     directly into d_bf16_x (0-ULP bit-identical to q4_tc_qsa_gqa_paged_splitk_fp8kv + q38_gqa_paged_reduce_bf16!),
    //     deleting 7.05 GB/cycle of part_o HBM traffic, 10-13 reduce launches/cycle, 403K extra CTAs, and 280+ MiB VRAM!
    {
        let v115_src = crate::ptx_v115_fast::COCOON_NV_V115_FAST_PTX;
        let mut k = extract_ptx_kernel(v115_src, "q4_tc_qsa_gqa_paged_splitk_fp8kv");
        k = replace_once(
            k,
            ".visible .entry q4_tc_qsa_gqa_paged_splitk_fp8kv(",
            ".visible .entry ent_tc_qsa_gqa_paged_sk16exact_bf16_fp8kv(",
            "qsa_sk16ex name",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<10>;\n\
             \x20   .reg .b16  %h<8>;\n\
             \x20   .reg .b32  %qb<8>, %ra<4>, %pb<2>, %e4a, %e4b, %hb<4>;\n\
             \x20   .reg .u32  %r<55>;\n\
             \x20   .reg .u64  %rd<36>, %rd_ks, %rd_vs, %rd_kr, %rd_vr, %rd_sc, %rd_ksc, %rd_vsc;\n\
             \x20   .reg .f32  %fo<16>, %fs<4>, %fp<4>, %fm, %fl, %fa, %ft<8>;",
            "    .reg .pred %p<10>, %p_sp, %p_z, %p_first, %p_ev;\n\
             \x20   .reg .b16  %h<8>;\n\
             \x20   .reg .b32  %qb<8>, %ra<4>, %pb<2>, %e4a, %e4b, %hb<4>;\n\
             \x20   .reg .u32  %r<55>, %r_cnt;\n\
             \x20   .reg .u64  %rd<36>, %rd_ks, %rd_vs, %rd_kr, %rd_vr, %rd_sc, %rd_ksc, %rd_vsc;\n\
             \x20   .reg .f32  %fo<16>, %fe<8>, %fom<8>, %fme, %fle, %fmo, %flo, %fs<4>, %fp<4>, %fm, %fl, %fa, %ft<8>;",
            "qsa_sk16ex regs",
        );
        k = replace_once(
            k,
            "    mov.u32 %r5, %ctaid.y;\n    mov.u32 %r6, %ctaid.x;\n    mov.u32 %r48, %ctaid.z;\n    add.u32 %r7, %r10, %r6;",
            "    mov.u32 %r5, %ctaid.y;\n    mov.u32 %r6, %ctaid.x;\n    mov.u32 %r48, %ctaid.z;\n    mad.lo.u32 %r6, %r6, %r10, %r48;\n    mov.u32 %r7, %r6;",
            "qsa_sk16ex ctaid",
        );
        k = replace_once(
            k,
            "    // @PDL_WAIT",
            "    griddepcontrol.wait;",
            "qsa_sk16ex pdl_wait",
        );
        k = replace_once(
            k,
            "    mul.lo.u32 %r49, %r48, %r53;\n\
             \x20   add.u32 %r50, %r49, %r53; min.u32 %r50, %r50, %r52;\n\
             \x20   shl.b32 %r49, %r49, 4;\n\
             \x20   shl.b32 %r50, %r50, 4; min.u32 %r50, %r50, %r19;\n\
             \n\
             \x20   mov.f32 %fm, 0fF149F2CA;\n\
             \x20   mov.f32 %fl, 0.0;\n\
             \x20   setp.ge.u32 %p3, %r49, %r50;\n\
             \x20   @%p3 bra L_TQS8_EMPTY;",
            "    mov.u32 %r49, 0;\n\
             \x20   mov.u32 %r50, %r19;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   mov.f32 %fm, 0fF149F2CA;\n\
             \x20   mov.f32 %fl, 0.0;\n\
             \x20   mov.f32 %fme, 0fFF7FFFFF; mov.f32 %fle, 0.0;\n\
             \x20   mov.f32 %fmo, 0fFF7FFFFF; mov.f32 %flo, 0.0;\n\
             \x20   mov.f32 %fe0,  0.0; mov.f32 %fe1,  0.0; mov.f32 %fe2,  0.0; mov.f32 %fe3,  0.0;\n\
             \x20   mov.f32 %fe4,  0.0; mov.f32 %fe5,  0.0; mov.f32 %fe6,  0.0; mov.f32 %fe7,  0.0;\n\
             \x20   mov.f32 %fom0, 0.0; mov.f32 %fom1, 0.0; mov.f32 %fom2, 0.0; mov.f32 %fom3, 0.0;\n\
             \x20   mov.f32 %fom4, 0.0; mov.f32 %fom5, 0.0; mov.f32 %fom6, 0.0; mov.f32 %fom7, 0.0;\n\
             \x20   setp.ge.u32 %p3, %r49, %r50;\n\
             \x20   @%p3 bra L_TQS8_EARLY_EXIT;",
            "qsa_sk16ex init",
        );
        let tail_idx = k.find("    @!%p3 bra L_TQS8_STORE;").expect("qsa_sk16ex tail");
        k.truncate(tail_idx);
        let mut epi = String::from(
            "    add.u32 %r_cnt, %r_cnt, 1;\n\
             \x20   setp.ge.u32 %p_sp, %r_cnt, %r53;\n\
             \x20   @%p_sp bra L_TQS8_MERGE;\n\
             \x20   @%p3 bra L_TQS8_NEXT;\n\
             L_TQS8_MERGE:\n",
        );
        for i in 0..16usize {
            let _ = writeln!(epi, "    mul.rn.f32 %fo{i}, %fo{i}, 0f3C800000;");
        }
        epi.push_str(
            "    shfl.sync.idx.b32 %ft0, %fm, %r34, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %ft1, %fl, %r34, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %ft2, %fm, %r35, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %ft3, %fl, %r35, 0x1f, 0xffffffff;\n\
             \x20   setp.eq.f32 %p_z, %ft1, 0.0;\n\
             \x20   @%p_z bra L_TQS8_ME_DONE;\n\
             \x20   setp.eq.f32 %p_first, %fle, 0.0;\n\
             \x20   @!%p_first bra L_TQS8_ME_ADD;\n\
             \x20   mov.f32 %fme, %ft0; mov.f32 %fle, %ft1;\n\
             \x20   mov.f32 %fe0, %fo0; mov.f32 %fe1, %fo2; mov.f32 %fe2, %fo4;  mov.f32 %fe3, %fo6;\n\
             \x20   mov.f32 %fe4, %fo8; mov.f32 %fe5, %fo10; mov.f32 %fe6, %fo12; mov.f32 %fe7, %fo14;\n\
             \x20   bra L_TQS8_ME_DONE;\n\
             L_TQS8_ME_ADD:\n\
             \x20   max.f32 %ft4, %fme, %ft0;\n\
             \x20   sub.f32 %ft5, %fme, %ft4; mul.f32 %ft5, %ft5, 0f3FB8AA3B; ex2.approx.f32 %ft5, %ft5;\n\
             \x20   sub.f32 %ft6, %ft0, %ft4; mul.f32 %ft6, %ft6, 0f3FB8AA3B; ex2.approx.f32 %ft6, %ft6;\n",
        );
        for i in 0..8usize {
            let fo_idx = i * 2;
            let _ = writeln!(epi, "    mul.f32 %fe{i}, %fe{i}, %ft5; fma.rn.f32 %fe{i}, %fo{fo_idx}, %ft6, %fe{i};");
        }
        epi.push_str(
            "    mul.f32 %fle, %fle, %ft5; fma.rn.f32 %fle, %ft1, %ft6, %fle;\n\
             \x20   mov.f32 %fme, %ft4;\n\
             L_TQS8_ME_DONE:\n\
             \x20   setp.eq.f32 %p_z, %ft3, 0.0;\n\
             \x20   @%p_z bra L_TQS8_MO_DONE;\n\
             \x20   setp.eq.f32 %p_first, %flo, 0.0;\n\
             \x20   @!%p_first bra L_TQS8_MO_ADD;\n\
             \x20   mov.f32 %fmo, %ft2; mov.f32 %flo, %ft3;\n\
             \x20   mov.f32 %fom0, %fo1; mov.f32 %fom1, %fo3; mov.f32 %fom2, %fo5;  mov.f32 %fom3, %fo7;\n\
             \x20   mov.f32 %fom4, %fo9; mov.f32 %fom5, %fo11; mov.f32 %fom6, %fo13; mov.f32 %fom7, %fo15;\n\
             \x20   bra L_TQS8_MO_DONE;\n\
             L_TQS8_MO_ADD:\n\
             \x20   max.f32 %ft4, %fmo, %ft2;\n\
             \x20   sub.f32 %ft5, %fmo, %ft4; mul.f32 %ft5, %ft5, 0f3FB8AA3B; ex2.approx.f32 %ft5, %ft5;\n\
             \x20   sub.f32 %ft6, %ft2, %ft4; mul.f32 %ft6, %ft6, 0f3FB8AA3B; ex2.approx.f32 %ft6, %ft6;\n",
        );
        for i in 0..8usize {
            let fo_idx = i * 2 + 1;
            let _ = writeln!(epi, "    mul.f32 %fom{i}, %fom{i}, %ft5; fma.rn.f32 %fom{i}, %fo{fo_idx}, %ft6, %fom{i};");
        }
        epi.push_str(
            "    mul.f32 %flo, %flo, %ft5; fma.rn.f32 %flo, %ft3, %ft6, %flo;\n\
             \x20   mov.f32 %fmo, %ft4;\n\
             L_TQS8_MO_DONE:\n\
             \x20   @!%p3 bra L_TQS8_STORE;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   mov.f32 %fm, 0fF149F2CA;\n\
             \x20   mov.f32 %fl, 0.0;\n\
             \x20   mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;\n\
             \x20   mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;\n\
             \x20   mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;\n\
             \x20   mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;\n\
             L_TQS8_NEXT:\n\
             \x20   bar.sync 0;\n\
             \x20   mov.u32 %r36, %r46;\n\
             \x20   xor.b32 %r45, %r45, 1;\n\
             \x20   bra L_TQS8_LOOP;\n\
             L_TQS8_STORE:\n\
             \x20   rcp.approx.f32 %ft0, %fle;\n\
             \x20   rcp.approx.f32 %ft1, %flo;\n",
        );
        for i in 0..8usize {
            let _ = writeln!(epi, "    mul.f32 %fe{i}, %fe{i}, %ft0; mul.f32 %fom{i}, %fom{i}, %ft1;");
        }
        epi.push_str(
            "    bar.sync 0;\n\
             \x20   shl.b32 %r37, %r6, 4; shl.b32 %r38, %r5, 3; add.u32 %r37, %r37, %r38;\n\
             \x20   cvt.u64.u32 %rd33, %r37;\n\
             \x20   shl.b64 %rd34, %rd33, 9;  add.u64 %rd34, %rd1, %rd34;\n\
             \x20   shl.b64 %rd33, %rd33, 10; add.u64 %rd33, %rd8, %rd33;\n\
             \x20   shl.b32 %r38, %r0, 4; cvt.u64.u32 %rd28, %r38;\n\
             \x20   add.u64 %rd33, %rd33, %rd28;\n\
             \x20   mov.u64 %rd35, s_k; add.u64 %rd35, %rd35, %rd28;\n",
        );
        for off in [0usize, 2048, 4096, 6144] {
            let _ = writeln!(
                epi,
                "    ld.global.v4.f32 {{%ft0, %ft1, %ft2, %ft3}}, [%rd33 + {off}];\n\
                 \x20   mul.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
                 \x20   mul.f32 %ft1, %ft1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1;\n\
                 \x20   mul.f32 %ft2, %ft2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2;\n\
                 \x20   mul.f32 %ft3, %ft3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3;\n\
                 \x20   st.shared.v4.f32 [%rd35 + {off}], {{%ft0, %ft1, %ft2, %ft3}};"
            );
        }
        epi.push_str(
            "    bar.sync 0;\n\
             \x20   shl.b32 %r39, %r4, 11; shl.b32 %r40, %r1, 8; add.u32 %r39, %r39, %r40; shl.b32 %r40, %r3, 2; add.u32 %r39, %r39, %r40;\n\
             \x20   cvt.u64.u32 %rd35, %r39; mov.u64 %rd25, s_k; add.u64 %rd35, %rd25, %rd35;\n\
             \x20   add.u64 %rd26, %rd35, 1024;\n",
        );
        for i in 0..8usize {
            let off = i * 32;
            let _ = writeln!(
                epi,
                "    ld.shared.f32 %ft0, [%rd35 + {off}]; mul.f32 %fe{i}, %fe{i}, %ft0;\n\
                 \x20   ld.shared.f32 %ft1, [%rd26 + {off}]; mul.f32 %fom{i}, %fom{i}, %ft1;"
            );
        }
        epi.push_str(
            "    and.b32 %r41, %r3, 1; setp.eq.u32 %p_ev, %r41, 0;\n\
             \x20   shl.b32 %r39, %r4, 10; shl.b32 %r40, %r1, 7; add.u32 %r39, %r39, %r40; shl.b32 %r40, %r3, 1; add.u32 %r39, %r39, %r40;\n\
             \x20   cvt.u64.u32 %rd35, %r39; mov.u64 %rd25, s_v; add.u64 %rd35, %rd25, %rd35;\n\
             \x20   add.u64 %rd26, %rd35, 512;\n",
        );
        for i in 0..8usize {
            let off = i * 16;
            let _ = writeln!(
                epi,
                "    shfl.sync.bfly.b32 %ft0, %fe{i}, 4, 0x1f, 0xffffffff; cvt.rn.bf16x2.f32 %hb0, %ft0, %fe{i}; @%p_ev st.shared.b32 [%rd35 + {off}], %hb0;\n\
                 \x20   shfl.sync.bfly.b32 %ft1, %fom{i}, 4, 0x1f, 0xffffffff; cvt.rn.bf16x2.f32 %hb1, %ft1, %fom{i}; @%p_ev st.shared.b32 [%rd26 + {off}], %hb1;"
            );
        }
        epi.push_str(
            "    bar.sync 0;\n\
             \x20   griddepcontrol.launch_dependents;\n\
             \x20   mov.u64 %rd35, s_v; add.u64 %rd35, %rd35, %rd28;\n\
             \x20   add.u64 %rd34, %rd34, %rd28;\n\
             \x20   ld.shared.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd35 +    0]; st.global.v4.b32 [%rd34 +    0], {%hb0, %hb1, %hb2, %hb3};\n\
             \x20   ld.shared.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd35 + 2048]; st.global.v4.b32 [%rd34 + 2048], {%hb0, %hb1, %hb2, %hb3};\n\
             \x20   ret;\n\
             L_TQS8_EARLY_EXIT:\n\
             \x20   griddepcontrol.launch_dependents;\n\
             \x20   ret;\n}\n",
        );
        k.push_str(&epi);
        k = k.replace("L_TQS8_", "L_TQEX_");
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 6c. ent_tc_qsa_gqa_paged_splitk_q4_fp8kv:
    //     Grid = (num_splits, 2, B), Block = 128.
    //     Processes all width = 1+k <= 4 verify tokens of the same (bi, kvh, split) inside ONE CTA:
    //     on dense ctx <= 2048 (95%+ of chat), shares 1x KV cp.async, 1x FP8->FP16 dequant, 1x K/V SMEM reads,
    //     and 1x barriers across all 4 queries (3.5-4x faster QSA verify, 100% 0-ULP bit-identical to splitk_fp8kv!).
    //     Falls back per-sequence inside the CTA on sparse ctx > 2048 or cps boundary for 100% mixed-batch 0-ULP!
    out.push_str(&build_ent_qsa_splitk_q4_fp8kv_ptx());
    out.push_str("\n\n");

    // 7. ent_qsa_scores_pdl_f32_l2: L2-grouped verify Grid = (1+k, gx_sc, B)
    //    (p_row_off holds B; all 1+k verify tokens of slot bi share QSA compressed K in L2, 0-ULP!)
    {
        let v115_src = crate::ptx_v115_fast::COCOON_NV_V115_FAST_PTX;
        let mut k = extract_ptx_kernel(v115_src, "q4_qsa_scores_pdl_f32");
        k = replace_once(
            k,
            ".visible .entry q4_qsa_scores_pdl_f32(",
            ".visible .entry ent_qsa_scores_pdl_f32_l2(",
            "qsa_scores_l2 name",
        );
        k = replace_once(
            k,
            "    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 2; add.u32 %r7, %r7, %r5;\n    mov.u32 %r22, %nctaid.x; shl.b32 %r22, %r22, 2;\n    mov.u32 %r8, %ctaid.y;\n    add.u32 %r9, %r0, %r8;",
            "    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 2; add.u32 %r7, %r7, %r5;\n    mov.u32 %r22, %nctaid.y; shl.b32 %r22, %r22, 2;\n    mov.u32 %r8, %ctaid.x;\n    mov.u32 %r9, %ctaid.z;\n    mad.lo.u32 %r8, %r8, %r0, %r9;\n    mov.u32 %r9, %r8;",
            "qsa_scores_l2 ctaid swizzle",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 8. ent_qsa_build_union_verify_bq4: sliced from q4_qsa_build_union_bq8 (Grid = (B, 1, 1), Block = 128).
    //    p_row_off packs (B | (width << 16)) where width = 1 + k <= 5; maps verify token s -> q_slot = (pos0 & 3) + s.
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_qsa_build_union_bq8");
        k = replace_once(
            k,
            ".visible .entry q4_qsa_build_union_bq8(",
            ".visible .entry ent_qsa_build_union_verify_bq4(",
            "qsa_union_v4 name",
        );
        k = replace_once(
            k,
            "    .reg .u32  %r<36>;",
            "    .reg .u32  %r<36>, %r_b, %r_w, %r_rem;",
            "qsa_union_v4 regs",
        );
        k = replace_once(
            k,
            "    ld.global.u32 %r7, [%rd1];\n\
             \x20   shl.b32 %r8, %r6, 3;\n\
             \x20   add.u32 %r9, %r7, %r0;\n\
             \x20   add.u32 %r9, %r9, %r8;\n\
             \n\
             \x20   mov.u64 %rd12, 0;\n\
             \x20   @!%p8 bra L_QU8_BT_OK;\n\
             \x20   ld.global.u32 %r33, [%rd11];\n\
             \x20   mul.lo.u32 %r33, %r33, %r32;\n\
             \x20   cvt.u64.u32 %rd12, %r33; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;\n\
             L_QU8_BT_OK:\n\
             \n\
             \x20   add.u32 %r10, %r9, 8;\n\
             \x20   shr.u32 %r10, %r10, 2;\n\
             \n\
             \x20   mul.wide.u32 %rd4, %r6, %r2;\n\
             \x20   shl.b64 %rd4, %rd4, 2;\n\
             \x20   add.u64 %rd4, %rd2, %rd4;\n\
             \n\
             \x20   mul.wide.u32 %rd5, %r8, %r1;\n\
             \x20   shl.b64 %rd5, %rd5, 2;\n\
             \x20   add.u64 %rd5, %rd0, %rd5;",
            "    and.b32 %r_b, %r0, 0xFFFF;\n\
             \x20   shr.u32 %r_w, %r0, 16;\n\
             \x20   cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;\n\
             \x20   ld.global.u32 %r7, [%rd9];\n\
             \x20   and.b32 %r_rem, %r7, 3;\n\
             \x20   and.b32 %r9, %r7, 0xFFFFFFFC;\n\
             \n\
             \x20   mov.u64 %rd12, 0;\n\
             \x20   @!%p8 bra L_QU8_BT_OK;\n\
             \x20   cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd11, %rd9;\n\
             \x20   ld.global.u32 %r33, [%rd9];\n\
             \x20   mul.lo.u32 %r33, %r33, %r32;\n\
             \x20   cvt.u64.u32 %rd12, %r33; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;\n\
             L_QU8_BT_OK:\n\
             \n\
             \x20   add.u32 %r10, %r7, %r_w;\n\
             \x20   shr.u32 %r10, %r10, 2;\n\
             \n\
             \x20   mul.wide.u32 %rd4, %r6, %r2;\n\
             \x20   shl.b64 %rd4, %rd4, 2;\n\
             \x20   add.u64 %rd4, %rd2, %rd4;\n\
             \n\
             \x20   mul.wide.u32 %rd5, %r6, %r1;\n\
             \x20   shl.b64 %rd5, %rd5, 2;\n\
             \x20   add.u64 %rd5, %rd0, %rd5;",
            "qsa_union_v4 prologue",
        );
        k = replace_once(
            k,
            "L_QU8_SCAT_Q:\n\
             \x20   add.u32 %r18, %r9, %r17;\n\
             \x20   add.u32 %r18, %r18, 1;\n\
             \x20   shr.u32 %r18, %r18, 2;\n\
             \x20   min.u32 %r19, %r18, %r1;\n\
             \x20   setp.gt.u32 %p1, %r18, %r1;\n\
             \x20   mov.u32 %r20, 1;\n\
             \x20   shl.b32 %r20, %r20, %r17;\n\
             \n\
             \x20   mul.wide.u32 %rd8, %r17, %r1;\n\
             \x20   shl.b64 %rd8, %rd8, 2;\n\
             \x20   add.u64 %rd8, %rd5, %rd8;",
            "L_QU8_SCAT_Q:\n\
             \x20   add.u32 %r18, %r7, %r17;\n\
             \x20   add.u32 %r18, %r18, 1;\n\
             \x20   shr.u32 %r18, %r18, 2;\n\
             \x20   min.u32 %r19, %r18, %r1;\n\
             \x20   setp.gt.u32 %p1, %r18, %r1;\n\
             \x20   add.u32 %r27, %r_rem, %r17;\n\
             \x20   mov.u32 %r20, 1;\n\
             \x20   shl.b32 %r20, %r20, %r27;\n\
             \n\
             \x20   mul.lo.u32 %r27, %r17, %r_b;\n\
             \x20   mul.wide.u32 %rd8, %r27, %r1;\n\
             \x20   shl.b64 %rd8, %rd8, 2;\n\
             \x20   add.u64 %rd8, %rd5, %rd8;",
            "qsa_union_v4 scat_q",
        );
        k = replace_once(
            k,
            "    add.u32 %r17, %r17, 1;\n    setp.lt.u32 %p0, %r17, 8;",
            "    add.u32 %r17, %r17, 1;\n    setp.lt.u32 %p0, %r17, %r_w;",
            "qsa_union_v4 scat_q bound",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 9. ent_wgmma_qsa_gqa_verify_bq4_3wg_fp8kv: sliced from q4_wgmma_qsa_gqa_prefill_bq8_3wg_fp8kv
    //    Grid = (B, 1, 1), Block = (384, 1, 1), Dynamic SMEM = 200,192 B.
    //    p_row_off packs (B | (width << 16)), width = 1 + k <= 5; maps verify token s -> q_slot = (pos0 & 3) + s.
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_qsa_gqa_prefill_bq8_3wg_fp8kv");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_qsa_gqa_prefill_bq8_3wg_fp8kv(",
            ".visible .entry ent_wgmma_qsa_gqa_verify_bq4_3wg_fp8kv(",
            "qsa_3wg_v4 name",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<16>, %pq<16>, %p_wg2;",
            "    .reg .pred %p<16>, %pq<16>, %p_wg2, %p_s0, %p_s1;",
            "qsa_3wg_v4 preds",
        );
        k = replace_once(
            k,
            "    .reg .u32  %r<50>, %r_tm0, %r_tm1;",
            "    .reg .u32  %r<50>, %r_tm0, %r_tm1, %r_b, %r_w, %r_rem;",
            "qsa_3wg_v4 regs",
        );
        k = replace_once(
            k,
            "    ld.global.u32 %r9, [%rd6];\n\
             \x20   add.u32 %r13, %r9, %r8;\n\
             \n\
             \x20   mov.u64 %rd_bt, 0;\n\
             \x20   @!%p10 bra L_Q3W_BT_OK;\n\
             \x20   ld.global.u32 %r16, [%rd5];\n\
             \x20   mul.lo.u32 %r16, %r16, %r11;\n\
             \x20   cvt.u64.u32 %rd_bt, %r16; shl.b64 %rd_bt, %rd_bt, 2; add.u64 %rd_bt, %rd4, %rd_bt;\n\
             L_Q3W_BT_OK:",
            "    and.b32 %r_b, %r10, 0xFFFF;\n\
             \x20   shr.u32 %r_w, %r10, 16;\n\
             \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd6, %rd9;\n\
             \x20   ld.global.u32 %r9, [%rd9];\n\
             \x20   and.b32 %r_rem, %r9, 3;\n\
             \x20   and.b32 %r13, %r9, 0xFFFFFFFC;\n\
             \n\
             \x20   mov.u64 %rd_bt, 0;\n\
             \x20   @!%p10 bra L_Q3W_BT_OK;\n\
             \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
             \x20   ld.global.u32 %r16, [%rd9];\n\
             \x20   mul.lo.u32 %r16, %r16, %r11;\n\
             \x20   cvt.u64.u32 %rd_bt, %r16; shl.b64 %rd_bt, %rd_bt, 2; add.u64 %rd_bt, %rd4, %rd_bt;\n\
             L_Q3W_BT_OK:",
            "qsa_3wg_v4 pos_and_bt",
        );
        k = replace_once(
            k,
            "    shr.u32 %r28, %r27, 3; add.u32 %r28, %r8, %r28;\n\
             \x20   and.b32 %r36, %r27, 7; add.u32 %r36, %r29, %r36;\n\
             \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38;\n\
             \x20   shl.b32 %r39, %r2, 3; add.u32 %r37, %r37, %r39;\n\
             \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];",
            "    shr.u32 %r28, %r27, 3;\n\
             \x20   sub.u32 %r39, %r28, %r_rem;\n\
             \x20   setp.ge.u32 %p0, %r28, %r_rem;\n\
             \x20   setp.lt.u32 %p1, %r39, %r_w;\n\
             \x20   and.pred %p0, %p0, %p1;\n\
             \x20   mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;\n\
             \x20   mov.f32 %fx4, 0.0; mov.f32 %fx5, 0.0; mov.f32 %fx6, 0.0; mov.f32 %fx7, 0.0;\n\
             \x20   @!%p0 bra L_Q3W_LDQ_SKIP;\n\
             \x20   mad.lo.u32 %r28, %r39, %r_b, %r7;\n\
             \x20   and.b32 %r36, %r27, 7; add.u32 %r36, %r29, %r36;\n\
             \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38;\n\
             \x20   shl.b32 %r39, %r2, 3; add.u32 %r37, %r37, %r39;\n\
             \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
             \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];\n\
             \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];\n\
             L_Q3W_LDQ_SKIP:",
            "qsa_3wg_v4 ldq",
        );
        k = replace_once(
            k,
            "    add.u32 %r28, %r8, %r26; add.u32 %r36, %r29, %r3;\n\
             \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
             \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2;\n\
             \x20   add.u64 %rd_o0, %rd23, %rd9; add.u64 %rd_g0, %rd1, %rd9;\n\
             \x20   add.u64 %rd_o1, %rd_o0, 16384; add.u64 %rd_g1, %rd_g0, 16384;",
            "    sub.u32 %r37, %r26, %r_rem;\n\
             \x20   setp.ge.u32 %p_s0, %r26, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s0, %p_s0, %p0;\n\
             \x20   selp.u32 %r37, %r37, 0, %p_s0;\n\
             \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
             \x20   add.u32 %r36, %r29, %r3;\n\
             \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
             \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2;\n\
             \x20   add.u64 %rd_o0, %rd23, %rd9; add.u64 %rd_g0, %rd1, %rd9;\n\
             \x20   add.u32 %r39, %r26, 1; sub.u32 %r37, %r39, %r_rem;\n\
             \x20   setp.ge.u32 %p_s1, %r39, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s1, %p_s1, %p0;\n\
             \x20   selp.u32 %r37, %r37, 0, %p_s1;\n\
             \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
             \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
             \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2;\n\
             \x20   add.u64 %rd_o1, %rd23, %rd9; add.u64 %rd_g1, %rd1, %rd9;",
            "qsa_3wg_v4 out_ptrs",
        );
        // Guard gated gate-loads and output stores on %p_s0 / %p_s1 so inactive q_slots never overwrite row 0!
        k = k
            .replace("ld.global.v2.f32 {%fx2, %fx3}, [%rd_g0", "@%p_s0 ld.global.v2.f32 {%fx2, %fx3}, [%rd_g0")
            .replace("ld.global.v2.f32 {%fx2, %fx3}, [%rd_g1", "@%p_s1 ld.global.v2.f32 {%fx2, %fx3}, [%rd_g1")
            .replace("st.global.v2.f32 [%rd_o0", "@%p_s0 st.global.v2.f32 [%rd_o0")
            .replace("st.global.v2.f32 [%rd_o1", "@%p_s1 st.global.v2.f32 [%rd_o1");
        // Clamp producer causal tail load to [tail_base .. pos0 + width - 1] so we never touch unallocated pages!
        k = replace_once(
            k,
            "    setp.lt.u32 %p0, %r20, 8; selp.u32 %r38, 16, 0, %p0; selp.u32 %r39, 4, 0, %p0;",
            "    add.u32 %r46, %r_rem, %r_w; setp.lt.u32 %p0, %r20, %r46; selp.u32 %r38, 16, 0, %p0; selp.u32 %r39, 4, 0, %p0;",
            "qsa_3wg_v4 tail_clamp",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 9b. ent_wgmma_qsa_gqa_verify_bq4_bkv64_f16_fp8kv:
    //     1-Warpgroup Hopper SM90a FP16-Q x FP16-K + FP16-P x FP16-V Sparse QSA GQA Verify
    //     Grid = (B, 2, 1), Block = (128, 1, 1), Dynamic SMEM = 99,584 B (2 CTAs/SM!).
    //     - FP16 Q (10-bit mantissa, zero FP8-Q drift vs MTP=0 splitk_fp8kv)
    //     - In-CTA warp-0 sorted merge overlapped with QK WGMMA (zero union kernel / zero d_qsa_union)
    //     - In-place 0-bank-conflict FP8->FP16 K & V dequant + 4x m64n256k16 PV WGMMA
    //     - Direct fused sigmoid(gate) -> BF16 store into d_bf16_x (zero F32 attn_out traffic)
    //     - Used for ALL B = 1..max_batch (100% 0-ULP batch-invariant Rashomon-256!)
    out.push_str(&build_ent_qsa_verify_bq4_bkv64_f16_fp8kv_ptx());
    out.push_str("\n\n");

    // 9c. ent_wgmma_qsa_gqa_verify_bq4_2wg_f16_fp8kv:
    //     2-Warpgroup Warp-Specialized Hopper SM90a FP16-Q x FP16-K + FP16-P x FP16-V Verify QSA GQA
    //     Grid = (B, 2, 1), Block = (256, 1, 1), Dynamic SMEM = 132,352 B.
    //     Consumer WG0 (224 regs, 0 spill): 16x m64n64k16 FP16 QK + Softmax + 4x m64n256k16 FP16 PV + direct BF16 store.
    //     Producer WG1 (40 regs, 0 spill): overlaps 100% of cp.async.cg + in-place FP8->FP16 K & V dequant for 1 KV head.
    //     Consumes ent_qsa_build_union_verify_bq4 (pre-translated phys_blk4 -> zero page-table loads in loop).
    //     Used for ALL B = 1..max_batch (0-ULP batch-invariant Rashomon-256 + FP16-Q parity with MTP=0!).
    out.push_str(&build_ent_qsa_verify_bq4_2wg_f16_fp8kv_ptx());
    out.push_str("\n\n");

    // 10. ent_wgmma_bf16_hc_down_silu_sk16exact_64x32:
    //     Grid = (ceil(M/64), N/32, 1), Block = 128, SMEM = 49,152B (4 CTAs/SM).
    //     Fuses exact left-to-right sk-split accumulation (0-ULP bit-identical to
    //     q4_wgmma_bf16_gemm_decode_n32_sk_4s + q4_hc_sk_reduce_silu_bf16) + inv_hc*SiLU + BF16 pack
    //     inside registers, deleting 81 launches and ~2.6 GB/cycle Split-K HBM traffic!
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_gemm_decode_n32_sk_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_gemm_decode_n32_sk_4s(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out,\n\
             \x20   .param .u64 p_acc_scale,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K,\n\
             \x20   .param .u32 p_sk\n\
             )",
            ".visible .entry ent_wgmma_bf16_hc_down_silu_sk16exact_64x32(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out_bf16,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K,\n\
             \x20   .param .u32 p_sk,\n\
             \x20   .param .f32 p_inv_hc\n\
             )",
            "hcd_ex sig",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<10>, %px<4>;\n    .reg .u32  %r<44>;",
            "    .reg .pred %p<10>, %px<4>, %p_sp, %p_sp0;\n    .reg .b32  %hb<2>;\n    .reg .u32  %r<44>, %r_kps, %r_cnt, %r_sidx;",
            "hcd_ex regs1",
        );
        k = replace_once(
            k,
            "    .reg .f32  %fa<16>, %fx<6>;",
            "    .reg .f32  %fa<16>, %fs<16>, %fx<6>, %finv;",
            "hcd_ex regs2",
        );
        k = replace_once(
            k,
            "    ld.param.u64 %rd4, [p_out];\n    ld.param.u64 %rd5, [p_acc_scale];",
            "    ld.param.u64 %rd4, [p_out_bf16];\n    ld.param.f32 %finv, [p_inv_hc];",
            "hcd_ex params",
        );
        k = replace_once(
            k,
            "    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 5;  // cta_n = ctaid.x * 32\n\
             \x20   mov.u32 %r34, %ctaid.z;                      // split_id\n\
             \x20   shr.u32 %r15, %r12, 6;                       // K / 64\n\
             \x20   div.u32 %r36, %r15, %r35;                    // k_iters\n\
             \x20   mul.lo.u32 %r37, %r34, %r36;                 // k_start_blk\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 5;  // cta_n = ctaid.y * 32\n\
             \x20   shr.u32 %r15, %r12, 6;                       // K / 64\n\
             \x20   div.u32 %r_kps, %r15, %r35;                  // k_blocks per logical split\n\
             \x20   mov.u32 %r36, %r15;                          // full K loop\n\
             \x20   mov.u32 %r37, 0;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   mov.u32 %r_sidx, 0;\n\
             \x20   mov.u32 %r31, %ctaid.x; shl.b32 %r31, %r31, 6;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r12; shl.b64 %rd8, %rd8, 1; add.u64 %rd0, %rd0, %rd8;\n\
             \x20   mul.wide.u32 %rd8, %r31, %r11; shl.b64 %rd8, %rd8, 1; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   sub.u32 %r10, %r10, %r31;\n\
             \x20   sub.u32 %r31, %r10, 1;",
            "hcd_ex prolog",
        );
        k = replace_once(
            k,
            "    mul.wide.u32 %rd8, %r10, %r11; mul.lo.u64 %rd8, %rd8, 1; cvt.u64.u32 %rd9, %r34; mul.lo.u64 %rd8, %rd8, %rd9; shl.b64 %rd8, %rd8, 2; add.u64 %rd4, %rd4, %rd8;\n\
             \x20   shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;\n\
             \x20   mul.wide.u32 %rd_o0, %r32, %r11; cvt.u64.u32 %rd9, %r26; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;\n\
             \x20   mul.wide.u32 %rd_o1, %r33, %r11; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;",
            "    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;\n\
             \x20   mul.wide.u32 %rd_o0, %r32, %r11; cvt.u64.u32 %rd9, %r26; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 1; add.u64 %rd_o0, %rd4, %rd_o0;\n\
             \x20   mul.wide.u32 %rd_o1, %r33, %r11; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 1; add.u64 %rd_o1, %rd4, %rd_o1;",
            "hcd_ex out_ptrs",
        );
        // Pipeline wgmma(r28) with cp.async(r28+3): wait_group 1 guarantees wgmma(r28-1) finished reading stage (r28+3)&3!
        k = replace_once(
            k,
            "    @!%p7 bra L_B16N32SK_WAIT;\n    and.b32 %r42, %r41, 3;",
            "    @!%p7 bra L_B16N32SK_WAIT;\n    wgmma.wait_group.sync.aligned 1;\n    and.b32 %r42, %r41, 3;",
            "hcd_ex wg_pipe1",
        );
        let mut split_acc = String::from(
            "L_B16N32SK_WAIT:\n\
             \x20   add.u32 %r_cnt, %r_cnt, 1;\n\
             \x20   setp.lt.u32 %p_sp, %r_cnt, %r_kps;\n\
             \x20   @%p_sp bra L_HCDEX_SP_CONT;\n\
             \x20   wgmma.wait_group.sync.aligned 0;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   setp.eq.u32 %p_sp0, %r_sidx, 0;\n\
             \x20   add.u32 %r_sidx, %r_sidx, 1;\n",
        );
        for i in 0..16usize {
            let _ = writeln!(
                split_acc,
                "    @%p_sp0 mov.f32 %fs{i}, %fa{i}; @!%p_sp0 add.f32 %fs{i}, %fs{i}, %fa{i}; mov.f32 %fa{i}, 0.0;"
            );
        }
        split_acc.push_str("L_HCDEX_SP_CONT:");
        k = replace_once(
            k,
            "L_B16N32SK_WAIT:\n    wgmma.wait_group.sync.aligned 0;",
            &split_acc,
            "hcd_ex split_acc",
        );
        let mut epi = String::from("L_B16N32SK_ST:\n");
        for i in 0..16usize {
            let _ = writeln!(
                epi,
                "    mul.f32 %fs{i}, %fs{i}, %finv; mul.f32 %fx0, %fs{i}, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.f32 %fx0, %fx0, 1.0; rcp.approx.f32 %fx0, %fx0; mul.f32 %fs{i}, %fs{i}, %fx0;"
            );
        }
        epi.push_str(
            "    griddepcontrol.launch_dependents;\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fs1,  %fs0;  @%p0 st.global.b32 [%rd_o0 +  0], %hb0;\n\
             \x20   cvt.rn.bf16x2.f32 %hb1, %fs3,  %fs2;  @%p1 st.global.b32 [%rd_o1 +  0], %hb1;\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fs5,  %fs4;  @%p0 st.global.b32 [%rd_o0 + 16], %hb0;\n\
             \x20   cvt.rn.bf16x2.f32 %hb1, %fs7,  %fs6;  @%p1 st.global.b32 [%rd_o1 + 16], %hb1;\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fs9,  %fs8;  @%p0 st.global.b32 [%rd_o0 + 32], %hb0;\n\
             \x20   cvt.rn.bf16x2.f32 %hb1, %fs11, %fs10; @%p1 st.global.b32 [%rd_o1 + 32], %hb1;\n\
             \x20   cvt.rn.bf16x2.f32 %hb0, %fs13, %fs12; @%p0 st.global.b32 [%rd_o0 + 48], %hb0;\n\
             \x20   cvt.rn.bf16x2.f32 %hb1, %fs15, %fs14; @%p1 st.global.b32 [%rd_o1 + 48], %hb1;\n\
             \x20   ret;\n}",
        );
        let st_idx = k.find("L_B16N32SK_ST:").expect("hcd_ex L_B16N32SK_ST");
        k.truncate(st_idx);
        k.push_str(&epi);
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 10b. ent_wgmma_bf16_hc_down_silu_sk16exact_64x64:
    //      Grid = (N/64, ceil(M/64), 1), Block = 128, SMEM = 65,536B (3 CTAs/SM).
    //      Half the X traffic + 2x WGMMA N-width (m64n64k16) vs 64x32 at M >= 768,
    //      with exact in-register sk16 accumulation (0-ULP bit-identical) + wait_group 1 pipelining!
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_hc_down_silu_prefill_64x64_xbf16");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_hc_down_silu_prefill_64x64_xbf16(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out_bf16,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K,\n\
             \x20   .param .f32 p_inv_hc\n\
             )",
            ".visible .entry ent_wgmma_bf16_hc_down_silu_sk16exact_64x64(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out_bf16,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K,\n\
             \x20   .param .u32 p_sk,\n\
             \x20   .param .f32 p_inv_hc\n\
             )",
            "hcd64_ex sig",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<10>, %px<4>;\n    .reg .b32  %hb<2>;\n    .reg .u32  %r<44>;",
            "    .reg .pred %p<10>, %px<4>, %p_sp, %p_sp0;\n    .reg .b32  %hb<2>;\n    .reg .u32  %r<44>, %r_sk, %r_kps, %r_cnt, %r_sidx;",
            "hcd64_ex regs1",
        );
        k = replace_once(
            k,
            "    .reg .f32  %fa<32>, %fq<4>, %fi;",
            "    .reg .f32  %fa<32>, %fs<32>, %fq<4>, %fi;",
            "hcd64_ex regs2",
        );
        k = replace_once(
            k,
            "    ld.param.u32 %r12, [p_K];\n    ld.param.f32 %fi,  [p_inv_hc];",
            "    ld.param.u32 %r12, [p_K];\n    ld.param.u32 %r_sk, [p_sk];\n    ld.param.f32 %fi,  [p_inv_hc];",
            "hcd64_ex params",
        );
        k = replace_once(
            k,
            "    shr.u32 %r36, %r12, 6;                             // bk = K / 64",
            "    shr.u32 %r36, %r12, 6;                             // bk = K / 64\n\
             \x20   div.u32 %r_kps, %r36, %r_sk;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   mov.u32 %r_sidx, 0;",
            "hcd64_ex prolog",
        );
        k = replace_once(
            k,
            "    @!%p7 bra L_HCD4_WAIT;\n    and.b32 %r42, %r41, 3;",
            "    @!%p7 bra L_HCD4_WAIT;\n    wgmma.wait_group.sync.aligned 1;\n    and.b32 %r42, %r41, 3;",
            "hcd64_ex wg_pipe1",
        );
        let mut split_acc = String::from(
            "L_HCD4_WAIT:\n\
             \x20   add.u32 %r_cnt, %r_cnt, 1;\n\
             \x20   setp.lt.u32 %p_sp, %r_cnt, %r_kps;\n\
             \x20   @%p_sp bra L_HCD64EX_SP_CONT;\n\
             \x20   wgmma.wait_group.sync.aligned 0;\n\
             \x20   mov.u32 %r_cnt, 0;\n\
             \x20   setp.eq.u32 %p_sp0, %r_sidx, 0;\n\
             \x20   add.u32 %r_sidx, %r_sidx, 1;\n",
        );
        for i in 0..32usize {
            let _ = writeln!(
                split_acc,
                "    @%p_sp0 mov.f32 %fs{i}, %fa{i}; @!%p_sp0 add.f32 %fs{i}, %fs{i}, %fa{i}; mov.f32 %fa{i}, 0.0;"
            );
        }
        split_acc.push_str("L_HCD64EX_SP_CONT:");
        k = replace_once(
            k,
            "L_HCD4_WAIT:\n    wgmma.wait_group.sync.aligned 0;",
            &split_acc,
            "hcd64_ex split_acc",
        );
        let st_idx = k.find("L_HCD4_ST:").expect("hcd64_ex L_HCD4_ST");
        let st_tail = k[st_idx..].replace("%fa", "%fs");
        k.truncate(st_idx);
        k.push_str(&st_tail);
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 11. ent_wgmma_bf16_out_proj_sk4exact_64x64:
    //     Grid = (ceil(M/64), N/64, 1), Block = 128, SMEM = 65,536B (3 CTAs/SM).
    //     Exact in-register left-to-right 0.0 + S_0 + ... + S_{sk-1} accumulation
    //     (0-ULP bit-identical to q4_wgmma_bf16_gemm_decode_sk_4s + q4_wgmma_sk_reduce_f32),
    //     deleting 40 reduce launches and ~2.56 GB/cycle Split-K HBM traffic!
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_gemm_decode_sk_4s");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_gemm_decode_sk_4s(",
            ".visible .entry ent_wgmma_bf16_out_proj_sk4exact_64x64(",
            "opex name",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<10>, %px<4>;\n    .reg .u32  %r<44>;",
            "    .reg .pred %p<10>, %px<4>, %p_sp;\n    .reg .u32  %r<44>, %r_kps, %r_cnt;",
            "opex regs1",
        );
        k = replace_once(
            k,
            "    .reg .f32  %fa<32>, %fx<6>;",
            "    .reg .f32  %fa<32>, %fs<32>, %fx<6>;",
            "opex regs2",
        );
        k = replace_once(
            k,
            "    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;\n\
             \x20   mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;\n\
             \x20   mov.u32 %r34, %ctaid.z;\n\
             \x20   shr.u32 %r15, %r12, 6;\n\
             \x20   div.u32 %r36, %r15, %r35;\n\
             \x20   mul.lo.u32 %r37, %r34, %r36;",
            "    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             \x20   mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 6;\n\
             \x20   mov.u32 %r34, 0;\n\
             \x20   shr.u32 %r15, %r12, 6;\n\
             \x20   div.u32 %r_kps, %r15, %r35;\n\
             \x20   mov.u32 %r36, %r15;\n\
             \x20   mov.u32 %r37, 0;\n\
             \x20   mov.u32 %r_cnt, 0;",
            "opex prolog",
        );
        let mut zero_fs = String::from("    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;\n");
        for i in (0..32usize).step_by(4) {
            let _ = writeln!(
                zero_fs,
                "    mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0;",
                i, i + 1, i + 2, i + 3
            );
        }
        k = replace_once(
            k,
            "    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;\n",
            &zero_fs,
            "opex zero_fs",
        );
        // Pipeline wgmma(r28) with cp.async(r28+3): wait_group 1 guarantees wgmma(r28-1) finished reading stage (r28+3)&3!
        k = replace_once(
            k,
            "    @!%p7 bra L_B16SK4_WAIT;\n    and.b32 %r42, %r41, 3;",
            "    @!%p7 bra L_B16SK4_WAIT;\n    wgmma.wait_group.sync.aligned 1;\n    and.b32 %r42, %r41, 3;",
            "opex wg_pipe1",
        );
        let mut split_acc = String::from(
            "L_B16SK4_WAIT:\n\
             \x20   add.u32 %r_cnt, %r_cnt, 1;\n\
             \x20   setp.lt.u32 %p_sp, %r_cnt, %r_kps;\n\
             \x20   @%p_sp bra L_OPEX_SP_CONT;\n\
             \x20   wgmma.wait_group.sync.aligned 0;\n\
             \x20   mov.u32 %r_cnt, 0;\n",
        );
        for i in 0..32usize {
            let _ = writeln!(
                split_acc,
                "    add.f32 %fs{i}, %fs{i}, %fa{i}; mov.f32 %fa{i}, 0.0;"
            );
        }
        split_acc.push_str("L_OPEX_SP_CONT:");
        k = replace_once(
            k,
            "L_B16SK4_WAIT:\n    wgmma.wait_group.sync.aligned 0;",
            &split_acc,
            "opex split_acc",
        );
        let st_idx = k.find("L_B16SK4_ST:").expect("opex L_B16SK4_ST");
        k.truncate(st_idx);
        k.push_str(
            "L_B16SK4_ST:\n\
             \x20   griddepcontrol.launch_dependents;\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fs0,  %fs1};  @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fs2,  %fs3};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fs4,  %fs5};  @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fs6,  %fs7};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fs8,  %fs9};  @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fs10, %fs11};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fs12, %fs13}; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fs14, %fs15};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fs16, %fs17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fs18, %fs19};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fs20, %fs21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fs22, %fs23};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fs24, %fs25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fs26, %fs27};\n\
             \x20   @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fs28, %fs29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fs30, %fs31};\n\
             \x20   ret;\n}",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 12-13. ent_moe_bucket_p1_hist_64 & ent_moe_bucket_p3_scatter_64:
    //        64-pair chunks (P = ceil(n_pairs / 64) <= 256, covering M <= 2048).
    //        8x more CTAs across 132 H200 SMs and 8x shorter scan vs 512-pair Wave 1 scatter;
    //        0-ULP bit-identical ascending pair order, works with unmodified q4_moe_bucket_p2_scan_tiles_f32!
    out.push_str(
r#"
.visible .entry ent_moe_bucket_p1_hist_64(
    .param .u64 p_eids,
    .param .u64 p_part,
    .param .u32 p_n_pairs
)
{
    .shared .align 16 .u32 s_cnt[256];
    .reg .pred %p<2>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<8>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_part];
    ld.param.u32 %r0,  [p_n_pairs];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mov.u64 %rd2, s_cnt; cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;
    mov.u32 %r3, 0;
    st.shared.u32 [%rd4], %r3;
    griddepcontrol.wait;
    bar.sync 0;

    setp.ge.u32 %p0, %r2, 64;
    @%p0 bra L_MB64P1_SYNC;
    shl.b32 %r4, %r1, 6;
    add.u32 %r5, %r4, %r2;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_MB64P1_SYNC;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.u32 %r6, [%rd5];
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    atom.shared.add.u32 %r7, [%rd6], 1;

L_MB64P1_SYNC:
    bar.sync 0;
    ld.shared.u32 %r3, [%rd4];
    shl.b32 %r4, %r1, 8; add.u32 %r4, %r4, %r2;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    griddepcontrol.launch_dependents;
    st.global.u32 [%rd5], %r3;
    ret;
}

.visible .entry ent_moe_bucket_p3_scatter_64(
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_part,
    .param .u64 p_bucket_cnt,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u32 p_n_pairs,
    .param .u32 p_max_m,
    .param .u32 p_P
)
{
    .shared .align 16 .b8  s_eid[64];
    .shared .align 16 .f32 s_wt[64];
    .reg .pred %p<8>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<2>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_weights];
    ld.param.u64 %rd2, [p_part];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_bucket_pairs];
    ld.param.u64 %rd5, [p_bucket_wts];
    ld.param.u32 %r0,  [p_n_pairs];
    ld.param.u32 %r1,  [p_max_m];
    ld.param.u32 %r2,  [p_P];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shl.b32 %r5, %r3, 6;
    sub.u32 %r6, %r0, %r5; min.u32 %r6, %r6, 64;

    mov.u64 %rd6, s_eid;
    mov.u64 %rd7, s_wt;
    griddepcontrol.wait;

    setp.ge.u32 %p0, %r4, %r6;
    @%p0 bra L_MB64P3_OFF;
    add.u32 %r7, %r5, %r4;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8; ld.global.u32 %r8, [%rd9];
    add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];
    cvt.u64.u32 %rd10, %r4; add.u64 %rd11, %rd6, %rd10; st.shared.u8 [%rd11], %r8;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;

L_MB64P3_OFF:
    shl.b32 %r10, %r3, 8; add.u32 %r10, %r10, %r4;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.u32 %r11, [%rd8];
    add.u32 %r12, %r3, 1;
    setp.lt.u32 %p2, %r12, %r2;
    @%p2 bra L_MB64P3_NXT_P;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;
    ld.global.u32 %r13, [%rd9];
    bra L_MB64P3_SYNC;
L_MB64P3_NXT_P:
    ld.global.u32 %r13, [%rd8 + 1024];

L_MB64P3_SYNC:
    bar.sync 0;
    sub.u32 %r14, %r13, %r11;
    setp.eq.u32 %p3, %r14, 0;
    @%p3 bra L_MB64P3_EXIT;

    mul.wide.u32 %rd12, %r4, %r1; cvt.u64.u32 %rd8, %r11; add.u64 %rd12, %rd12, %rd8; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd4, %rd12;
    add.u64 %rd14, %rd5, %rd12;

    mov.u32 %r15, 0;
L_MB64P3_LOOP:
    setp.ge.u32 %p4, %r15, %r6;
    @%p4 bra L_MB64P3_EXIT;
    cvt.u64.u32 %rd8, %r15; add.u64 %rd9, %rd6, %rd8;
    ld.shared.u32 %r16, [%rd9];
    and.b32 %r17, %r16, 255;
    shr.u32 %r18, %r16, 8;  and.b32 %r18, %r18, 255;
    shr.u32 %r19, %r16, 16; and.b32 %r19, %r19, 255;
    shr.u32 %r20, %r16, 24;
    setp.eq.u32 %p0, %r17, %r4;
    setp.eq.u32 %p1, %r18, %r4;
    setp.eq.u32 %p2, %r19, %r4;
    setp.eq.u32 %p3, %r20, %r4;
    or.pred %p5, %p0, %p1; or.pred %p6, %p2, %p3; or.pred %p5, %p5, %p6;
    @!%p5 bra L_MB64P3_NEXT;

    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd7, %rd10;
    @!%p0 bra L_MB64P3_H1;
    add.u32 %r21, %r5, %r15;
    ld.shared.f32 %f0, [%rd10 + 0];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MB64P3_H1:
    @!%p1 bra L_MB64P3_H2;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 1;
    ld.shared.f32 %f0, [%rd10 + 4];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MB64P3_H2:
    @!%p2 bra L_MB64P3_H3;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 2;
    ld.shared.f32 %f0, [%rd10 + 8];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MB64P3_H3:
    @!%p3 bra L_MB64P3_CHKREM;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 3;
    ld.shared.f32 %f0, [%rd10 + 12];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MB64P3_CHKREM:
    setp.eq.u32 %p7, %r14, 0;
    @%p7 bra L_MB64P3_EXIT;
L_MB64P3_NEXT:
    add.u32 %r15, %r15, 4;
    bra L_MB64P3_LOOP;

L_MB64P3_EXIT:
    griddepcontrol.launch_dependents;
    ret;
}
"#
    );

    // 14. ent_wgmma_bf16_out_proj_sk4exact_2wg_128x128:
    //     2-WG (256 thr, BM=128, BN=128, shared W in 98,304 B SMEM), exact left-to-right
    //     sk-slice FP32 accumulation (0-ULP bit-identical to out_proj_sk4exact_64x64).
    //     Halves weight AND activation HBM reads at M >= 512 (B >= 176).
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_gemm_prefill_2wg_128x128_xbf16");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_gemm_prefill_2wg_128x128_xbf16(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out,\n\
             \x20   .param .u64 p_accum_scale,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K\n)",
            ".visible .entry ent_wgmma_bf16_out_proj_sk4exact_2wg_128x128(\n\
             \x20   .param .u64 p_x_bf16,\n\
             \x20   .param .u64 p_w_bf16,\n\
             \x20   .param .u64 p_out,\n\
             \x20   .param .u64 p_accum_scale,\n\
             \x20   .param .u32 p_M,\n\
             \x20   .param .u32 p_N,\n\
             \x20   .param .u32 p_K,\n\
             \x20   .param .u32 p_sk\n)",
            "op2wg sig",
        );
        k = replace_once(
            k,
            "    .reg .pred %p<12>;\n    .reg .u32  %r<44>;",
            "    .reg .pred %p<12>, %p_sp;\n    .reg .u32  %r<44>, %r_sk, %r_kps, %r_cnt;",
            "op2wg regs1",
        );
        k = replace_once(
            k,
            "    .reg .f32  %fa<64>, %fx<10>;",
            "    .reg .f32  %fa<64>, %fs<64>, %fx<10>;",
            "op2wg regs2",
        );
        k = replace_once(
            k,
            "    shr.u32 %r15, %r12, 6;                             // bk = K / 64",
            "    shr.u32 %r15, %r12, 6;                             // bk = K / 64\n\
             \x20   ld.param.u32 %r_sk, [p_sk];\n\
             \x20   div.u32 %r_kps, %r15, %r_sk;\n\
             \x20   mov.u32 %r_cnt, 0;",
            "op2wg kps",
        );
        let mut zero_fs = String::from("    mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;\n");
        for i in (0..64usize).step_by(4) {
            let _ = writeln!(
                zero_fs,
                "    mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0; mov.f32 %fs{}, 0.0;",
                i, i + 1, i + 2, i + 3
            );
        }
        k = replace_once(
            k,
            "    mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;\n",
            &zero_fs,
            "op2wg zero_fs",
        );
        let mut split_acc = String::from(
            "L_B162WG_WAIT:\n\
             \x20   wgmma.wait_group.sync.aligned 0;\n\
             \x20   add.u32 %r_cnt, %r_cnt, 1;\n\
             \x20   setp.lt.u32 %p_sp, %r_cnt, %r_kps;\n\
             \x20   @%p_sp bra L_OP2WG_SP_CONT;\n\
             \x20   mov.u32 %r_cnt, 0;\n",
        );
        for i in 0..64usize {
            let _ = writeln!(
                split_acc,
                "    add.f32 %fs{i}, %fs{i}, %fa{i}; mov.f32 %fa{i}, 0.0;"
            );
        }
        split_acc.push_str("L_OP2WG_SP_CONT:");
        k = replace_once(
            k,
            "L_B162WG_WAIT:\n    wgmma.wait_group.sync.aligned 0;",
            &split_acc,
            "op2wg split_acc",
        );
        let st_idx = k.find("L_B162WG_ST:").expect("op2wg L_B162WG_ST");
        k.truncate(st_idx);
        k.push_str("L_B162WG_ST:\n    griddepcontrol.launch_dependents;\n");
        for g in 0..16usize {
            let b = g * 4;
            let off = g * 32;
            let _ = writeln!(
                k,
                "    @%p0 st.global.v2.f32 [%rd_o0 + {off:3}], {{%fs{}, %fs{}}}; @%p1 st.global.v2.f32 [%rd_o1 + {off:3}], {{%fs{}, %fs{}}};",
                b, b + 1, b + 2, b + 3
            );
        }
        k.push_str("    ret;\n}");
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 15. ent_wgmma_bf16_hc_down_silu_prefill_2wg_64x256_xbf16:
    //     2-WG (256 thr, BM=64, BN=256 = WG0 cols 0..127 + WG1 cols 128..255).
    //     Both WGs share s_x[0..2] (24,576 B) -> HALVES X_bf16 HBM traffic (536 -> 268 MB)!
    //     Grid: (N/256, ceil(M/64), 1), Block: 256, DynSMEM: 122,880 B. 0-ULP vs 64x128!
    {
        let mut k = extract_ptx_kernel(wgmma_src, "q4_wgmma_bf16_hc_down_silu_prefill_64x128_xbf16");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_bf16_hc_down_silu_prefill_64x128_xbf16(",
            ".visible .entry ent_wgmma_bf16_hc_down_silu_prefill_2wg_64x256_xbf16(",
            "hcd256 name",
        );
        k = replace_once(
            k,
            "    .reg .u32  %r<44>;",
            "    .reg .u32  %r<44>, %r_wg, %r_lt, %r_xoff;",
            "hcd256 regs",
        );
        k = replace_once(
            k,
            "    mov.u32 %r0, %tid.x;\n\
             \x20   shr.u32 %r2, %r0, 5;\n\
             \x20   and.b32 %r3, %r0, 31;\n\
             \x20   shr.u32 %r4, %r3, 2;\n\
             \x20   and.b32 %r5, %r3, 3;\n\
             \n\
             \x20   mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;        // cta_n = bn * 128\n\
             \x20   mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;        // cta_m = bm * 64\n\
             \x20   shr.u32 %r36, %r12, 6;                             // bk = K / 64\n\
             \x20   sub.u32 %r31, %r10, 1;\n\
             \x20   sub.u32 %r43, %r10, %r7; min.u32 %r43, %r43, 64;\n\
             \n\
             \x20   and.b32 %r16, %r0, 7;\n\
             \x20   shr.u32 %r17, %r0, 3;\n\
             \x20   and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;\n\
             \x20   shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;\n\
             \x20   shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;\n\
             \n\
             \x20   setp.lt.u32 %px0, %r17, %r43;\n\
             \x20   add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r43;\n\
             \x20   add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r43;\n\
             \x20   add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r43;\n\
             \n\
             \x20   add.u32 %r21, %r7, %r17;     min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             \x20   add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 1; add.u64 %rd_x1, %rd_x1, %rd6; add.u64 %rd_x1, %rd0, %rd_x1;\n\
             \x20   add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 32; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 1; add.u64 %rd_x2, %rd_x2, %rd6; add.u64 %rd_x2, %rd0, %rd_x2;\n\
             \x20   add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 48; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 1; add.u64 %rd_x3, %rd_x3, %rd6; add.u64 %rd_x3, %rd0, %rd_x3;",
            "    mov.u32 %r0, %tid.x;\n\
             \x20   shr.u32 %r_wg, %r0, 7; and.b32 %r_lt, %r0, 127;\n\
             \x20   shr.u32 %r2, %r_lt, 5;\n\
             \x20   and.b32 %r3, %r_lt, 31;\n\
             \x20   shr.u32 %r4, %r3, 2;\n\
             \x20   and.b32 %r5, %r3, 3;\n\
             \n\
             \x20   mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 8;\n\
             \x20   shl.b32 %r21, %r_wg, 7; add.u32 %r6, %r6, %r21;    // wg_n = bn*256 + wg*128\n\
             \x20   mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;        // cta_m = bm * 64\n\
             \x20   shr.u32 %r36, %r12, 6;                             // bk = K / 64\n\
             \x20   sub.u32 %r31, %r10, 1;\n\
             \x20   sub.u32 %r43, %r10, %r7; min.u32 %r43, %r43, 64;\n\
             \n\
             \x20   and.b32 %r16, %r_lt, 7;\n\
             \x20   shr.u32 %r17, %r_lt, 3;\n\
             \x20   and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;\n\
             \x20   shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;\n\
             \x20   shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;\n\
             \n\
             \x20   shl.b32 %r_xoff, %r_wg, 5;                         // wg0: rows 0..31, wg1: rows 32..63\n\
             \x20   add.u32 %r21, %r_xoff, %r17; setp.lt.u32 %px0, %r21, %r43;\n\
             \x20   add.u32 %r21, %r21, 16; setp.lt.u32 %px1, %r21, %r43;\n\
             \x20   setp.ne.u32 %px2, %r0, %r0; setp.ne.u32 %px3, %r0, %r0;\n\
             \n\
             \x20   add.u32 %r21, %r7, %r_xoff; add.u32 %r21, %r21, %r17; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             \x20   add.u32 %r21, %r7, %r_xoff; add.u32 %r21, %r21, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 1; add.u64 %rd_x1, %rd_x1, %rd6; add.u64 %rd_x1, %rd0, %rd_x1;\n\
             \x20   mov.u64 %rd_x2, %rd_x0; mov.u64 %rd_x3, %rd_x1;",
            "hcd256 prolog",
        );
        k = replace_once(
            k,
            "    // Dynamic SMEM (73,728 B): s_x[0..2]=24,576 B (+0), s_w[0..2]=49,152 B (+24,576)\n\
             \x20   mov.u64 %rd9, s_dyn; cvt.u64.u32 %rd10, %r19;\n\
             \x20   add.u64 %rd_sx0, %rd9, %rd10; add.u64 %rd_sx1, %rd_sx0, 8192; add.u64 %rd_sx2, %rd_sx1, 8192;\n\
             \x20   and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024;\n\
             \x20   add.u64 %rd11, %rd9, 24576;\n\
             \x20   add.u64 %rd_sw0, %rd11, %rd10; add.u64 %rd_sw1, %rd_sw0, 16384; add.u64 %rd_sw2, %rd_sw1, 16384;\n\
             \x20   and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_db1, %rd_db0, 1024; add.u64 %rd_db2, %rd_db0, 2048;",
            "    // Dynamic SMEM (122,880 B): shared s_x[0..2]=24,576 B (+0), wg0 s_w[0..2]=49,152 B (+24,576), wg1 s_w[0..2]=49,152 B (+73,728)\n\
             \x20   mov.u64 %rd9, s_dyn; cvt.u64.u32 %rd10, %r19;\n\
             \x20   shl.b32 %r21, %r_wg, 12; cvt.u64.u32 %rd12, %r21; add.u64 %rd12, %rd9, %rd12;\n\
             \x20   add.u64 %rd_sx0, %rd12, %rd10; add.u64 %rd_sx1, %rd_sx0, 8192; add.u64 %rd_sx2, %rd_sx1, 8192;\n\
             \x20   and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_da1, %rd_da0, 512; add.u64 %rd_da2, %rd_da0, 1024;\n\
             \x20   mul.lo.u32 %r21, %r_wg, 49152; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, 24576; add.u64 %rd11, %rd9, %rd11;\n\
             \x20   add.u64 %rd_sw0, %rd11, %rd10; add.u64 %rd_sw1, %rd_sw0, 16384; add.u64 %rd_sw2, %rd_sw1, 16384;\n\
             \x20   and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_db1, %rd_db0, 1024; add.u64 %rd_db2, %rd_db0, 2048;",
            "hcd256 smem",
        );
        k = replace_once(
            k,
            "    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd18], 16;\n\
             \x20   @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd18], 16;",
            "",
            "hcd256 drop x23 p0",
        );
        k = replace_once(
            k,
            "    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd_sx1 + 4096], [%rd18], 16;\n\
             \x20   @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd_sx1 + 6144], [%rd18], 16;",
            "",
            "hcd256 drop x23 p1",
        );
        k = replace_once(
            k,
            "    wgmma.wait_group.sync.aligned 1;",
            "    wgmma.wait_group.sync.aligned 1;\n    bar.sync 0;",
            "hcd256 x_bar",
        );
        k = replace_once(
            k,
            "    @%px2 add.u64 %rd18, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;\n\
             \x20   @%px3 add.u64 %rd18, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;",
            "",
            "hcd256 drop x23 loop",
        );
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 16. ent_moe_bucket_p2_scan_tiles_m128:
    //     128-token tile emitter for 2-WG BM=128 Hopper FP8 MoE prefill (halves weight reads!).
    out.push_str(
r#"
.visible .entry ent_moe_bucket_p2_scan_tiles_m128(
    .param .u64 p_part,
    .param .u64 p_bucket_cnt,
    .param .u32 p_P
)
{
    .shared .align 16 .u32 s_act[264];
    .shared .align 16 .u32 s_ws[16];
    .reg .pred %p<6>; .reg .u32 %r<26>; .reg .u64 %rd<12>;
    ld.param.u64 %rd10, [p_part]; ld.param.u64 %rd0, [p_bucket_cnt]; ld.param.u32 %r23, [p_P];
    mov.u32 %r0, %tid.x; shr.u32 %r4, %r0, 5; and.b32 %r5, %r0, 31;
    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2; add.u64 %rd2, %rd0, %rd1; add.u64 %rd11, %rd10, %rd1;
    mov.u32 %r1, 0; mov.u32 %r24, 0;
L_EM128_SCAN:
    setp.ge.u32 %p0, %r24, %r23; @%p0 bra L_EM128_SCAN_DN;
    ld.global.u32 %r25, [%rd11]; st.global.u32 [%rd11], %r1; add.u32 %r1, %r1, %r25;
    add.u64 %rd11, %rd11, 1024; add.u32 %r24, %r24, 1; bra L_EM128_SCAN;
L_EM128_SCAN_DN:
    st.global.u32 [%rd2], %r1;
    mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1; mov.u32 %r2, 0xffffffff; st.shared.u32 [%rd4], %r2;
    setp.gt.u32 %p0, %r1, 0; vote.sync.ballot.b32 %r2, %p0, 0xffffffff; popc.b32 %r3, %r2;
    mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1; and.b32 %r6, %r2, %r6; popc.b32 %r6, %r6;
    setp.eq.u32 %p1, %r5, 0;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    @%p1 st.shared.u32 [%rd5], %r3; bar.sync 0;
    mov.u32 %r7, 0; mov.u32 %r8, 0;
L_EM128_WSUM:
    setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_EM128_SCAT;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r9, [%rd5]; add.u32 %r7, %r7, %r9; add.u32 %r8, %r8, 1; bra L_EM128_WSUM;
L_EM128_SCAT:
    add.u32 %r7, %r7, %r6; @!%p0 bra L_EM128_WR1;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6; st.shared.u32 [%rd6], %r0;
L_EM128_WR1:
    bar.sync 0; ld.shared.u32 %r9, [%rd4]; st.global.u32 [%rd2 + 1024], %r9;
    mov.u32 %r10, %r1;
    shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    setp.eq.u32 %p4, %r5, 31;
    mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r10; bar.sync 0;
    mov.u32 %r12, 0; mov.u32 %r8, 0;
L_EM128_CWS:
    setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_EM128_CWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8]; add.u32 %r12, %r12, %r9; add.u32 %r8, %r8, 1; bra L_EM128_CWS;
L_EM128_CWD:
    sub.u32 %r13, %r10, %r1; add.u32 %r13, %r13, %r12; st.global.u32 [%rd2 + 2048], %r13;
    add.u32 %r14, %r1, 127; shr.u32 %r14, %r14, 7;
    mov.u32 %r15, %r14;
    shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    bar.sync 0; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r15; bar.sync 0;
    mov.u32 %r16, 0; mov.u32 %r8, 0;
L_EM128_TWS:
    setp.ge.u32 %p2, %r8, %r4; @%p2 bra L_EM128_TWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8]; add.u32 %r16, %r16, %r9; add.u32 %r8, %r8, 1; bra L_EM128_TWS;
L_EM128_TWD:
    sub.u32 %r17, %r15, %r14; add.u32 %r17, %r17, %r16;
    setp.eq.u32 %p5, %r0, 255; add.u32 %r18, %r17, %r14;
    @%p5 st.global.u32 [%rd0 + 3072], %r18;
    shl.b32 %r19, %r0, 16; add.u64 %rd9, %rd0, 4096; mov.u32 %r20, 0;
L_EM128_EMIT:
    setp.ge.u32 %p2, %r20, %r14; @%p2 bra L_EM128_EXIT;
    add.u32 %r21, %r17, %r20; or.b32 %r22, %r19, %r20;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;
    st.global.u32 [%rd8], %r22; add.u32 %r20, %r20, 1; bra L_EM128_EMIT;
L_EM128_EXIT:
    ret;
}

"#
    );

    // 17. ent_wgmma_fp8_moe_gu_swiglu_quant_b32_m128_64_pp:
    //     2-WG (256 thr, BM=128, BN=64) sharing s_w[0..2] (24 KiB) across both WGs ->
    //     HALVES FP8 MoE Gate+Up weight HBM reads at M >= 2048!
    //     SMEM = 57,344 B: [WG0 s_x 16K][WG1 s_x 16K][shared s_w 24K] (+1K pad).
    //     Grid: (I/64, max_tiles_m128, 1), Block: 256. 0-ULP vs b32_64_3s_tiled_pp!
    {
        let mut k = extract_ptx_kernel(b32_opt_src, "q4_wgmma_fp8_moe_gu_swiglu_quant_b32_64_3s_tiled_pp");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_fp8_moe_gu_swiglu_quant_b32_64_3s_tiled_pp(",
            ".visible .entry ent_wgmma_fp8_moe_gu_swiglu_quant_b32_m128_64_pp(",
            "mg128 name",
        );
        k = replace_once(
            k,
            "    .reg .u32  %r<38>, %r_xc, %r_wg, %r_wu, %r_wf, %r_tmp;",
            "    .reg .u32  %r<38>, %r_xc, %r_wg, %r_wu, %r_wf, %r_tmp, %r_wgi, %r_tid, %r_tot, %r_mwo;",
            "mg128 regs1",
        );
        k = replace_once(
            k,
            "    .reg .u64  %rd_dsg, %rd_dsu, %rd_xs0, %rd_xs1, %rd_da0, %rd_db0, %rd_sx0, %rd_kbb;",
            "    .reg .u64  %rd_dsg, %rd_dsu, %rd_xs0, %rd_xs1, %rd_da0, %rd_db0, %rd_sx0, %rd_swb, %rd_kbb;",
            "mg128 regs2",
        );
        k = replace_once(
            k,
            "    and.b32 %r33, %r31, 0xFFFF; shl.b32 %r33, %r33, 6;\n\
             \x20   cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             \x20   ld.global.u32 %r34, [%rd7];\n\
             \x20   ld.global.u32 %r35, [%rd7 + 2048];\n\
             \x20   add.u32 %r35, %r35, %r33;\n\
             \x20   sub.u32 %r14, %r34, %r33; min.u32 %r14, %r14, 64;\n\
             \x20   sub.u32 %r13, %r14, 1;",
            "    and.b32 %r33, %r31, 0xFFFF; shl.b32 %r33, %r33, 7;\n\
             \x20   cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             \x20   ld.global.u32 %r34, [%rd7];\n\
             \x20   ld.global.u32 %r35, [%rd7 + 2048];\n\
             \x20   add.u32 %r35, %r35, %r33;\n\
             \x20   sub.u32 %r_tot, %r34, %r33; min.u32 %r_tot, %r_tot, 128;\n\
             \x20   sub.u32 %r13, %r_tot, 1;",
            "mg128 tile128",
        );
        k = replace_once(
            k,
            "    mov.u32 %r0, %tid.x;",
            "    mov.u32 %r_tid, %tid.x;\n\
             \x20   shr.u32 %r_wgi, %r_tid, 7;\n\
             \x20   and.b32 %r0, %r_tid, 127;\n\
             \x20   shl.b32 %r_mwo, %r_wgi, 6;\n\
             \x20   add.u32 %r35, %r35, %r_mwo;\n\
             \x20   setp.gt.u32 %p0, %r_tot, %r_mwo; sub.u32 %r14, %r_tot, %r_mwo; selp.u32 %r14, %r14, 0, %p0; min.u32 %r14, %r14, 64;",
            "mg128 wgi",
        );
        // Each WG loads half of the 64-row W tile (wg0: rows 0..31, wg1: rows 32..63 -> 2 cp.async/thr!)
        k = replace_once(
            k,
            "    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9;",
            "    shl.b32 %r21, %r_wgi, 5; add.u32 %r22, %r6, %r21; add.u32 %r22, %r22, %r17; mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9;",
            "mg128 w_split",
        );
        // Pair table load: tid 0..127 load all up to 128 clamped pair indices into s_dyn[0..512]
        k = replace_once(
            k,
            "    setp.lt.u32 %p1, %r0, 64;\n\
             \x20   @!%p1 bra L_MG64_PT_OK;\n\
             \x20   min.u32 %r27, %r0, %r13; add.u32 %r27, %r33, %r27;\n\
             \x20   cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd8, %rd12; ld.global.u32 %r27, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; st.shared.u32 [%rd12], %r27;",
            "    setp.lt.u32 %p1, %r_tid, 128;\n\
             \x20   @!%p1 bra L_MG64_PT_OK;\n\
             \x20   min.u32 %r27, %r_tid, %r13; add.u32 %r27, %r33, %r27;\n\
             \x20   cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd8, %rd12; ld.global.u32 %r27, [%rd12];\n\
             \x20   cvt.u64.u32 %rd12, %r_tid; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; st.shared.u32 [%rd12], %r27;",
            "mg128 pt_load",
        );
        // WG-local pair reads from s_dyn + wg * 256
        k = replace_once(
            k,
            "    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;",
            "    add.u32 %r21, %r_mwo, %r17; cvt.u64.u32 %rd12, %r21; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;",
            "mg128 pt_x",
        );
        k = replace_once(
            k,
            "    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];\n\
             \x20   shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs0, %r21, %r36; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;\n\
             \x20   cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];",
            "    add.u32 %r21, %r_mwo, %r23; cvt.u64.u32 %rd12, %r21; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];\n\
             \x20   shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs0, %r21, %r36; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;\n\
             \x20   add.u32 %r21, %r_mwo, %r24; cvt.u64.u32 %rd12, %r21; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];",
            "mg128 pt_xs",
        );
        // SMEM layout: WG0 s_x at +0 (16K), WG1 s_x at +16384 (16K), shared s_w[0..2] at +32768 (24K)
        k = replace_once(
            k,
            "    cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11;\n\
             \x20   and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_db0, %rd_da0, 1024;",
            "    cvt.u64.u32 %rd11, %r19;\n\
             \x20   shl.b32 %r21, %r_wgi, 14; cvt.u64.u32 %rd12, %r21; add.u64 %rd12, %rd10, %rd12;\n\
             \x20   add.u64 %rd_sx0, %rd12, %rd11;\n\
             \x20   and.b64 %rd_da0, %rd12, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd13, %rd10, 32768;\n\
             \x20   and.b64 %rd_db0, %rd13, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             \x20   shl.b32 %r21, %r_wgi, 12; cvt.u64.u32 %rd14, %r21; add.u64 %rd_swb, %rd13, %rd14; add.u64 %rd_swb, %rd_swb, %rd11;",
            "mg128 smem",
        );
        // Prologue W loads: 2 cp.async per thread into shared s_w[0] and s_w[1]
        k = replace_once(
            k,
            "L_MG64_P_W:\n\
             \x20   add.u64 %rd12, %rd_sx0, 16384;\n\
             \x20   mov.u64 %rd13, %rd_wg;\n\
             \x20   cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u64 %rd12, %rd_sx0, 24576;\n\
             \x20   mov.u64 %rd13, %rd_wu;\n\
             \x20   cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;\n\
             \x20   cp.async.commit_group;",
            "L_MG64_P_W:\n\
             \x20   mov.u64 %rd12, %rd_swb;\n\
             \x20   mov.u64 %rd13, %rd_wg;\n\
             \x20   cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;\n\
             \x20   cp.async.commit_group;\n\
             \x20   add.u64 %rd12, %rd_swb, 8192;\n\
             \x20   mov.u64 %rd13, %rd_wu;\n\
             \x20   cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;\n\
             \x20   add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;\n\
             \x20   cp.async.commit_group;",
            "mg128 pw",
        );
        // Loop W prefetches: 2 cp.async per thread into shared rd_swb + (stage << 13)
        k = replace_once(
            k,
            "L_MG64_NW:\n\
             \x20   add.u32 %r_tmp, %r_wf, 2; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;\n\
             \x20   add.u64 %rd15, %rd_wg, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;\n\
             \x20   cp.async.commit_group;",
            "L_MG64_NW:\n\
             \x20   shl.b32 %r_tmp, %r_wf, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_swb, %rd14;\n\
             \x20   add.u64 %rd15, %rd_wg, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;\n\
             \x20   cp.async.commit_group;",
            "mg128 nw",
        );
        k = replace_once(
            k,
            "    add.u32 %r_tmp, %r_wg, 2; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;\n\
             \x20   add.u64 %rd15, %rd_wu, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;\n\
             \x20   cp.async.commit_group;",
            "    shl.b32 %r_tmp, %r_wg, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_swb, %rd14;\n\
             \x20   add.u64 %rd15, %rd_wu, %rd_kbb;\n\
             \x20   cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;\n\
             \x20   add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;\n\
             \x20   cp.async.commit_group;",
            "mg128 nu",
        );
        // Epilogue: each WG uses its own 4,096 B staging slab (s_dyn + wg * 4096)
        k = replace_once(
            k,
            "L_MG64_EPI:\n    bar.sync 0;\n    mov.u64 %rd10, s_dyn;",
            "L_MG64_EPI:\n    bar.sync 0;\n    mov.u64 %rd10, s_dyn; shl.b32 %r_tmp, %r_wgi, 12; cvt.u64.u32 %rd12, %r_tmp; add.u64 %rd10, %rd10, %rd12;",
            "mg128 epi_base",
        );
        k = k.replace("L_MG64_", "L_MG128_");
        out.push_str(&k);
        out.push_str("\n\n");
    }

    // 18. ent_wgmma_fp8_moe_down_b32_m128_128_fp16_pp:
    //     2-WG (256 thr, BM=128, BN=128, FP16 tmp_out) sharing s_w[0..2] (48 KiB) across both WGs ->
    //     HALVES FP8 MoE Down weight HBM reads at M >= 2048!
    //     SMEM = 99,328 B: [WG0 s_x 24K][WG1 s_x 24K][shared s_w 48K][s_tok 512B][s_wt 512B].
    //     Grid: (H/128, max_tiles_m128, 1), Block: 256. 0-ULP vs b32_128_fp16_3s_tiled_pp!
    {
        let mut k = extract_ptx_kernel(b32_opt_src, "q4_wgmma_fp8_moe_down_b32_128_fp16_3s_tiled_pp");
        k = replace_once(
            k,
            ".visible .entry q4_wgmma_fp8_moe_down_b32_128_fp16_3s_tiled_pp(",
            ".visible .entry ent_wgmma_fp8_moe_down_b32_m128_128_fp16_pp(",
            "md128 name",
        );
        k = replace_once(
            k,
            "    .reg .u32  %r<50>;",
            "    .reg .u32  %r<50>, %r_wgi, %r_tid, %r_tot, %r_mwo;",
            "md128 regs",
        );
        k = replace_once(
            k,
            "    and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;\n\
             \x20   cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             \x20   ld.global.u32 %r33, [%rd7];\n\
             \x20   ld.global.u32 %r42, [%rd7 + 2048];\n\
             \x20   add.u32 %r43, %r42, %r36;\n\
             \x20   sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;\n\
             \x20   sub.u32 %r38, %r37, 1;",
            "    and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 7;\n\
             \x20   cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;\n\
             \x20   ld.global.u32 %r33, [%rd7];\n\
             \x20   ld.global.u32 %r42, [%rd7 + 2048];\n\
             \x20   add.u32 %r43, %r42, %r36;\n\
             \x20   sub.u32 %r_tot, %r33, %r36; min.u32 %r_tot, %r_tot, 128;\n\
             \x20   sub.u32 %r38, %r_tot, 1;",
            "md128 tile128",
        );
        k = replace_once(
            k,
            "    mov.u32 %r0, %tid.x;",
            "    mov.u32 %r_tid, %tid.x;\n\
             \x20   shr.u32 %r_wgi, %r_tid, 7;\n\
             \x20   and.b32 %r0, %r_tid, 127;\n\
             \x20   shl.b32 %r_mwo, %r_wgi, 6;\n\
             \x20   setp.gt.u32 %p0, %r_tot, %r_mwo; sub.u32 %r37, %r_tot, %r_mwo; selp.u32 %r37, %r37, 0, %p0; min.u32 %r37, %r37, 64;",
            "md128 wgi",
        );
        // Shared W load split across 2 WGs: wg0 loads rows 0..63 (4 cp.async), wg1 loads rows 64..127 (4 cp.async)!
        k = replace_once(
            k,
            "    add.u32 %r22, %r6, %r17;",
            "    add.u32 %r22, %r6, %r_mwo; add.u32 %r22, %r22, %r17;",
            "md128 w_split",
        );
        // SMEM layout (99,328 B): WG0 s_x [0..24K), WG1 s_x [24K..48K), shared s_w [48K..96K), s_tok [98304..98816), s_wt [98816..99328)
        k = replace_once(
            k,
            "    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;\n\
             \x20   add.u64 %rd_sx0, %rd10, %rd11;\n\
             \x20   and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd12, %rd10, 24576;\n\
             \x20   add.u64 %rd_sw0, %rd12, %rd11;\n\
             \x20   and.b64 %rd_db0, %rd12, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             \x20   add.u64 %rd_stok, %rd10, 73728;\n\
             \x20   add.u64 %rd_swt, %rd_stok, 256;",
            "    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;\n\
             \x20   mul.lo.u32 %r21, %r_wgi, 24576; cvt.u64.u32 %rd12, %r21; add.u64 %rd12, %rd10, %rd12;\n\
             \x20   add.u64 %rd_sx0, %rd12, %rd11;\n\
             \x20   and.b64 %rd_da0, %rd12, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;\n\
             \x20   add.u64 %rd12, %rd10, 49152;\n\
             \x20   and.b64 %rd_db0, %rd12, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;\n\
             \x20   shl.b32 %r21, %r_wgi, 13; cvt.u64.u32 %rd13, %r21; add.u64 %rd_sw0, %rd12, %rd13; add.u64 %rd_sw0, %rd_sw0, %rd11;\n\
             \x20   add.u64 %rd_stok, %rd10, 98304;\n\
             \x20   add.u64 %rd_swt, %rd_stok, 512;",
            "md128 smem",
        );
        // X row offsets: add r_mwo and clamp against r38 (= r_tot - 1) so always valid readable address
        k = replace_once(
            k,
            "    min.u32 %r21, %r17, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             \x20   add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;\n\
             \x20   add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;\n\
             \x20   add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;",
            "    add.u32 %r21, %r_mwo, %r17; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;\n\
             \x20   add.u32 %r21, %r_mwo, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;\n\
             \x20   add.u32 %r21, %r_mwo, %r17; add.u32 %r21, %r21, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;\n\
             \x20   add.u32 %r21, %r_mwo, %r17; add.u32 %r21, %r21, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;",
            "md128 x_ptrs",
        );
        // Drop rows 64..127 of W load per WG (each WG loads its own 64 rows = 4 cp.async!)
        k = replace_once(
            k,
            "    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;\n\
             \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;\n\
             \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;\n\
             \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;",
            "",
            "md128 drop w hi s0",
        );
        {
            let pat = "    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;\n\
                       \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;\n\
                       \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;\n\
                       \x20   add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;";
            assert_eq!(k.matches(pat).count(), 2, "md128 drop w hi s1+loop");
            k = k.replace(pat, "");
        }
        // Meta load: tid 0..127 load all up to 128 tokens/weights into s_tok[0..127] and s_wt[0..127]
        k = replace_once(
            k,
            "    setp.lt.u32 %p1, %r0, 64;\n\
             \x20   @!%p1 bra L_MDF3PP_PT_DONE;\n\
             \x20   min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;\n\
             \x20   cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;\n\
             \x20   add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];\n\
             \x20   cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;\n\
             \x20   add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;\n\
             \x20   add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];\n\
             \x20   add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;\n\
             L_MDF3PP_PT_DONE:\n\
             \x20   bar.sync 0;\n\
             \x20   setp.lt.u32 %p0, %r23, %r37;\n\
             \x20   setp.lt.u32 %p1, %r24, %r37;\n\
             \x20   min.u32 %r21, %r23, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs0, %r21, %r45; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;\n\
             \x20   min.u32 %r21, %r24, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs1, %r21, %r45; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;\n\
             \x20   cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];\n\
             \x20   cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];",
            "    setp.lt.u32 %p1, %r_tid, 128;\n\
             \x20   @!%p1 bra L_MDF3PP_PT_DONE;\n\
             \x20   min.u32 %r25, %r_tid, %r38; add.u32 %r25, %r36, %r25;\n\
             \x20   cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;\n\
             \x20   add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];\n\
             \x20   cvt.u64.u32 %rd14, %r_tid; shl.b64 %rd14, %rd14, 2;\n\
             \x20   add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;\n\
             \x20   add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];\n\
             \x20   add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;\n\
             L_MDF3PP_PT_DONE:\n\
             \x20   bar.sync 0;\n\
             \x20   setp.lt.u32 %p0, %r23, %r37;\n\
             \x20   setp.lt.u32 %p1, %r24, %r37;\n\
             \x20   add.u32 %r21, %r_mwo, %r23; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs0, %r21, %r45; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;\n\
             \x20   add.u32 %r21, %r_mwo, %r24; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs1, %r21, %r45; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;\n\
             \x20   add.u32 %r21, %r_mwo, %r23; cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];\n\
             \x20   add.u32 %r21, %r_mwo, %r24; cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];",
            "md128 meta",
        );
        // Epilogue: each WG stages 64x272B = 17,408 B at s_dyn + wg * 17408 and flushes from s_tok + wg * 256
        k = replace_once(
            k,
            "    bar.sync 0;\n    mov.u64 %rd10, s_dyn;",
            "    bar.sync 0;\n    mov.u64 %rd10, s_dyn; mul.lo.u32 %r28, %r_wgi, 17408; cvt.u64.u32 %rd14, %r28; add.u64 %rd10, %rd10, %rd14;",
            "md128 epi_base",
        );
        k = replace_once(
            k,
            "    cvt.u64.u32 %rd18, %r33; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd_stok, %rd18; ld.shared.u32 %r34, [%rd18];",
            "    add.u32 %r34, %r_mwo, %r33; cvt.u64.u32 %rd18, %r34; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd_stok, %rd18; ld.shared.u32 %r34, [%rd18];",
            "md128 flush_tok",
        );
        k = k.replace("L_MDF3PP_", "L_MD128PP_");
        out.push_str(&k);
        out.push_str("\n\n");
    }

    out
}

fn build_ent_qsa_splitk_q4_fp8kv_ptx() -> String {
    let mut s = String::with_capacity(64 * 1024);
    s.push_str(
        ".visible .entry ent_tc_qsa_gqa_paged_splitk_q4_fp8kv(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_k_cache,\n\
         \x20   .param .u64 p_v_cache,\n\
         \x20   .param .u64 p_k_scale,\n\
         \x20   .param .u64 p_v_scale,\n\
         \x20   .param .u64 p_block_tables,\n\
         \x20   .param .u64 p_slot_ids,\n\
         \x20   .param .u64 p_pos_arr,\n\
         \x20   .param .u64 p_topk_idx,\n\
         \x20   .param .u64 p_part_o,\n\
         \x20   .param .u64 p_part_ml,\n\
         \x20   .param .u32 p_b,\n\
         \x20   .param .u32 p_width,\n\
         \x20   .param .u32 p_max_blocks,\n\
         \x20   .param .u32 p_num_splits,\n\
         \x20   .param .u32 p_topk\n\
         )\n\
         {\n\
         \x20   .shared .align 16 .b8  s_k[8448];\n\
         \x20   .shared .align 16 .b8  s_v[8448];\n\
         \x20   .shared .align 16 .b8  s_k_raw[8704];\n\
         \x20   .shared .align 16 .b8  s_v_raw[8704];\n\
         \x20   .shared .align 16 .f32 s_s[2048];\n\
         \x20   .shared .align 16 .f32 s_ks[32];\n\
         \x20   .shared .align 16 .f32 s_vs[32];\n\
         \n\
         \x20   .reg .pred %p<10>, %p_fast, %p_act<4>;\n\
         \x20   .reg .b16  %h<8>;\n\
         \x20   .reg .b32  %qq0_<8>, %qq1_<8>, %qq2_<8>, %qq3_<8>;\n\
         \x20   .reg .b32  %ra<4>, %pb0_<2>, %pb1_<2>, %pb2_<2>, %pb3_<2>, %e4a, %e4b, %hb<4>;\n\
         \x20   .reg .u32  %r<56>, %r_bi, %r_w, %r_wm1, %r_fs, %r_end<4>, %r_srow, %r_sc;\n\
         \x20   .reg .u64  %rd<36>, %rd_ks, %rd_vs, %rd_kr, %rd_vr, %rd_sc, %rd_ksc, %rd_vsc;\n\
         \x20   .reg .f32  %fo0_<16>, %fo1_<16>, %fo2_<16>, %fo3_<16>;\n\
         \x20   .reg .f32  %fs0_<4>, %fs1_<4>, %fs2_<4>, %fs3_<4>;\n\
         \x20   .reg .f32  %fm<4>, %fl<4>, %fp<4>, %fa, %ft<8>, %fks<4>, %fvs<4>;\n\
         \n\
         \x20   ld.param.u64 %rd0,   [p_q];\n\
         \x20   ld.param.u64 %rd2,   [p_k_cache];\n\
         \x20   ld.param.u64 %rd3,   [p_v_cache];\n\
         \x20   ld.param.u64 %rd_ks, [p_k_scale];\n\
         \x20   ld.param.u64 %rd_vs, [p_v_scale];\n\
         \x20   ld.param.u64 %rd4,   [p_block_tables];\n\
         \x20   ld.param.u64 %rd5,   [p_slot_ids];\n\
         \x20   ld.param.u64 %rd6,   [p_pos_arr];\n\
         \x20   ld.param.u64 %rd7,   [p_topk_idx];\n\
         \x20   ld.param.u64 %rd8,   [p_part_o];\n\
         \x20   ld.param.u64 %rd1,   [p_part_ml];\n\
         \x20   ld.param.u32 %r10,   [p_b];\n\
         \x20   ld.param.u32 %r_w,   [p_width];\n\
         \x20   ld.param.u32 %r11,   [p_max_blocks];\n\
         \x20   ld.param.u32 %r51,   [p_num_splits];\n\
         \x20   ld.param.u32 %r13,   [p_topk];\n\
         \n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5;\n\
         \x20   and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2;\n\
         \x20   and.b32 %r4, %r2, 3;\n\
         \x20   mov.u32 %r48, %ctaid.x;\n\
         \x20   mov.u32 %r5,  %ctaid.y;\n\
         \x20   mov.u32 %r_bi, %ctaid.z;\n\
         \n\
         \x20   // Shared SMEM / global base setup (independent of s)\n\
         \x20   shr.u32 %r27, %r0, 3;\n\
         \x20   and.b32 %r28, %r0, 7;\n\
         \x20   shl.b32 %r29, %r28, 5;\n\
         \x20   shl.b32 %r30, %r5, 8; add.u32 %r30, %r30, %r29;\n\
         \x20   cvt.u64.u32 %rd14, %r30;\n\
         \x20   add.u64 %rd15, %rd2, %rd14;\n\
         \x20   add.u64 %rd16, %rd3, %rd14;\n\
         \n\
         \x20   mul.lo.u32 %r31, %r27, 272; add.u32 %r31, %r31, %r29;\n\
         \x20   cvt.u64.u32 %rd17, %r31;\n\
         \x20   mov.u64 %rd_kr, s_k_raw; add.u64 %rd_kr, %rd_kr, %rd17;\n\
         \x20   mov.u64 %rd_vr, s_v_raw; add.u64 %rd_vr, %rd_vr, %rd17;\n\
         \n\
         \x20   mul.lo.u32 %r31, %r27, 528; shl.b32 %r32, %r28, 6; add.u32 %r31, %r31, %r32;\n\
         \x20   cvt.u64.u32 %rd17, %r31;\n\
         \x20   mov.u64 %rd18, s_k; add.u64 %rd18, %rd18, %rd17;\n\
         \x20   mov.u64 %rd19, s_v; add.u64 %rd19, %rd19, %rd17;\n\
         \n\
         \x20   mul.lo.u32 %r32, %r3, 528; shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;\n\
         \x20   shl.b32 %r33, %r4, 2; add.u32 %r32, %r32, %r33;\n\
         \x20   cvt.u64.u32 %rd20, %r32; mov.u64 %rd21, s_k; add.u64 %rd20, %rd21, %rd20;\n\
         \n\
         \x20   shl.b32 %r32, %r4, 1; mul.lo.u32 %r32, %r32, 528;\n\
         \x20   shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;\n\
         \x20   shl.b32 %r33, %r3, 1; add.u32 %r32, %r32, %r33;\n\
         \x20   cvt.u64.u32 %rd21, %r32; mov.u64 %rd22, s_v; add.u64 %rd21, %rd22, %rd21;\n\
         \n\
         \x20   shl.b32 %r32, %r1, 7; shl.b32 %r33, %r3, 3; add.u32 %r32, %r32, %r33;\n\
         \x20   shl.b32 %r33, %r4, 1; add.u32 %r32, %r32, %r33;\n\
         \x20   cvt.u64.u32 %rd22, %r32; shl.b64 %rd22, %rd22, 2; mov.u64 %rd23, s_s; add.u64 %rd22, %rd23, %rd22;\n\
         \n\
         \x20   shl.b32 %r32, %r4, 4; add.u32 %r32, %r32, %r3;\n\
         \x20   cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2; mov.u64 %rd24, s_s; add.u64 %rd23, %rd24, %rd23;\n\
         \n\
         \x20   shl.b32 %r34, %r4, 3;\n\
         \x20   add.u32 %r35, %r34, 4;\n\
         \n\
         \x20   griddepcontrol.wait;\n\
         \x20   setp.ne.u64 %p2, %rd4, 0;\n\
         \x20   setp.ge.u32 %p0, %r_w, 2;\n\
         \x20   setp.le.u32 %p1, %r_w, 4;\n\
         \x20   and.pred %p_fast, %p0, %p1;\n\
         \x20   @!%p_fast bra L_Q4_FALLBACK;\n\
         \x20   sub.u32 %r_wm1, %r_w, 1;\n\
         \x20   mov.u32 %r21, 0;\n",
    );

    // Check dense + matching cps + matching slot_id across s = 0..3
    for q in 0..4usize {
        let _ = writeln!(
            s,
            "    min.u32 %r_sc, {q}, %r_wm1;\n\
             \x20   mad.lo.u32 %r_srow, %r_sc, %r10, %r_bi;\n\
             \x20   cvt.u64.u32 %rd9, %r_srow; shl.b64 %rd9, %rd9, 2;\n\
             \x20   add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];\n\
             \x20   add.u32 %r14, %r9, 1;\n\
             \x20   shr.u32 %r15, %r14, 2;\n\
             \x20   setp.le.u32 %p0, %r15, %r13;\n\
             \x20   and.pred %p_fast, %p_fast, %p0;\n\
             \x20   add.u32 %r52, %r14, 15; shr.u32 %r52, %r52, 4;\n\
             \x20   add.u32 %r54, %r52, %r51; sub.u32 %r54, %r54, 1;\n\
             \x20   div.u32 %r54, %r54, %r51;"
        );
        if q == 0 {
            s.push_str(
                "    mov.u32 %r53, %r54;\n\
                 \x20   mul.lo.u32 %r49, %r48, %r53;\n\
                 \x20   @%p2 add.u64 %rd10, %rd5, %rd9;\n\
                 \x20   @%p2 ld.global.u32 %r21, [%rd10];\n",
            );
        } else {
            s.push_str(
                "    setp.eq.u32 %p0, %r54, %r53;\n\
                 \x20   and.pred %p_fast, %p_fast, %p0;\n\
                 \x20   mov.u32 %r22, %r21;\n\
                 \x20   @%p2 add.u64 %rd10, %rd5, %rd9;\n\
                 \x20   @%p2 ld.global.u32 %r22, [%rd10];\n\
                 \x20   setp.eq.u32 %p0, %r22, %r21;\n\
                 \x20   and.pred %p_fast, %p_fast, %p0;\n",
            );
        }
        let _ = writeln!(
            s,
            "    add.u32 %r55, %r49, %r54; min.u32 %r55, %r55, %r52;\n\
             \x20   shl.b32 %r_end{q}, %r55, 4; min.u32 %r_end{q}, %r_end{q}, %r14;"
        );
    }

    s.push_str(
        "    @!%p_fast bra L_Q4_FALLBACK;\n\
         \x20   shl.b32 %r49, %r49, 4;\n\
         \x20   max.u32 %r50, %r_end0, %r_end1;\n\
         \x20   max.u32 %r54, %r_end2, %r_end3;\n\
         \x20   max.u32 %r50, %r50, %r54;\n\
         \x20   mov.f32 %fm0, 0fF149F2CA; mov.f32 %fl0, 0.0;\n\
         \x20   mov.f32 %fm1, 0fF149F2CA; mov.f32 %fl1, 0.0;\n\
         \x20   mov.f32 %fm2, 0fF149F2CA; mov.f32 %fl2, 0.0;\n\
         \x20   mov.f32 %fm3, 0fF149F2CA; mov.f32 %fl3, 0.0;\n\
         \x20   setp.ge.u32 %p3, %r49, %r50;\n\
         \x20   @%p3 bra L_Q4_FAST_EMPTY;\n\
         \n\
         \x20   mul.lo.u32 %r22, %r21, %r11;\n\
         \x20   cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;\n\
         \n\
         \x20   // Preload Q[4, 8, 64] scaled by 0.0625 into FP16x2 %qq0..3\n\
         \x20   shl.b32 %r23, %r5, 3; add.u32 %r23, %r23, %r3;\n\
         \x20   shl.b32 %r25, %r1, 6; shl.b32 %r26, %r4, 1; add.u32 %r25, %r25, %r26;\n\
         \x20   shl.b32 %r26, %r23, 8; add.u32 %r25, %r25, %r26;\n",
    );
    for q in 0..4usize {
        let _ = writeln!(
            s,
            "    min.u32 %r_sc, {q}, %r_wm1; mad.lo.u32 %r_srow, %r_sc, %r10, %r_bi;\n\
             \x20   shl.b32 %r24, %r_srow, 12; add.u32 %r24, %r24, %r25;\n\
             \x20   cvt.u64.u32 %rd13, %r24; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;"
        );
        for j in 0..8usize {
            let off = j * 32;
            let _ = writeln!(
                s,
                "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd13 + {off:3}]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qq{q}_{j}, %ft1, %ft0;"
            );
        }
    }
    for q in 0..4usize {
        for j in 0..16usize {
            let _ = write!(s, "    mov.f32 %fo{q}_{j}, 0.0;");
            if j % 4 == 3 {
                s.push('\n');
            }
        }
    }

    // Fast path prologue cp.async (dense: tok_id = %r37 directly!)
    s.push_str(
        "    add.u32 %r37, %r49, %r27;\n\
         \x20   setp.lt.u32 %p4, %r37, %r50;\n\
         \x20   selp.u32 %r44, 16, 0, %p4;\n\
         \x20   selp.u32 %r54,  4, 0, %p4;\n\
         \x20   mov.u64 %rd26, %rd15; mov.u64 %rd27, %rd16;\n\
         \x20   mov.u64 %rd_ksc, %rd_ks; mov.u64 %rd_vsc, %rd_vs;\n\
         \x20   @!%p4 bra L_Q4_P0_CP;\n\
         \x20   @%p2 bra L_Q4_P0_PAGED;\n\
         \x20   cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 9;\n\
         \x20   shl.b32 %r41, %r37, 1; add.u32 %r41, %r41, %r5;\n\
         \x20   bra L_Q4_P0_PTR;\n\
         L_Q4_P0_PAGED:\n\
         \x20   shr.u32 %r39, %r37, 6; and.b32 %r40, %r37, 63;\n\
         \x20   cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;\n\
         \x20   ld.global.u32 %r39, [%rd26];\n\
         \x20   shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;\n\
         \x20   cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9;\n\
         \x20   shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;\n\
         L_Q4_P0_PTR:\n\
         \x20   add.u64 %rd26, %rd15, %rd25; add.u64 %rd27, %rd16, %rd25;\n\
         \x20   cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2;\n\
         \x20   add.u64 %rd_ksc, %rd_ks, %rd_sc; add.u64 %rd_vsc, %rd_vs, %rd_sc;\n\
         L_Q4_P0_CP:\n\
         \x20   cp.async.cg.shared.global [%rd_kr +  0], [%rd26 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_kr + 16], [%rd26 + 16], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_vr +  0], [%rd27 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_vr + 16], [%rd27 + 16], 16, %r44;\n\
         \x20   setp.eq.u32 %p6, %r28, 0;\n\
         \x20   @%p6 cvt.u64.u32 %rd25, %r27; @%p6 shl.b64 %rd25, %rd25, 2;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;\n\
         \x20   cp.async.commit_group;\n\
         \n\
         \x20   mov.u32 %r36, %r49;\n\
         \x20   mov.u32 %r45, 0;\n\
         L_Q4_LOOP:\n\
         \x20   add.u32 %r46, %r36, 16;\n\
         \x20   setp.lt.u32 %p3, %r46, %r50;\n\
         \x20   @!%p3 bra L_Q4_WAIT_LAST;\n\
         \x20   xor.b32 %r47, %r45, 1;\n\
         \x20   mul.lo.u32 %r43, %r47, 4352; cvt.u64.u32 %rd28, %r43;\n\
         \x20   add.u64 %rd29, %rd_kr, %rd28; add.u64 %rd30, %rd_vr, %rd28;\n\
         \x20   add.u32 %r37, %r46, %r27;\n\
         \x20   setp.lt.u32 %p4, %r37, %r50;\n\
         \x20   selp.u32 %r44, 16, 0, %p4;\n\
         \x20   selp.u32 %r54,  4, 0, %p4;\n\
         \x20   mov.u64 %rd26, %rd15; mov.u64 %rd27, %rd16;\n\
         \x20   mov.u64 %rd_ksc, %rd_ks; mov.u64 %rd_vsc, %rd_vs;\n\
         \x20   @!%p4 bra L_Q4_NX_CP;\n\
         \x20   @%p2 bra L_Q4_NX_PAGED;\n\
         \x20   cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 9;\n\
         \x20   shl.b32 %r41, %r37, 1; add.u32 %r41, %r41, %r5;\n\
         \x20   bra L_Q4_NX_PTR;\n\
         L_Q4_NX_PAGED:\n\
         \x20   shr.u32 %r39, %r37, 6; and.b32 %r40, %r37, 63;\n\
         \x20   cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;\n\
         \x20   ld.global.u32 %r39, [%rd26];\n\
         \x20   shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;\n\
         \x20   cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9;\n\
         \x20   shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;\n\
         L_Q4_NX_PTR:\n\
         \x20   add.u64 %rd26, %rd15, %rd25; add.u64 %rd27, %rd16, %rd25;\n\
         \x20   cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2;\n\
         \x20   add.u64 %rd_ksc, %rd_ks, %rd_sc; add.u64 %rd_vsc, %rd_vs, %rd_sc;\n\
         L_Q4_NX_CP:\n\
         \x20   cp.async.cg.shared.global [%rd29 +  0], [%rd26 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 16], [%rd26 + 16], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd30 +  0], [%rd27 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd30 + 16], [%rd27 + 16], 16, %r44;\n\
         \x20   setp.eq.u32 %p6, %r28, 0;\n\
         \x20   @%p6 shl.b32 %r43, %r47, 4; @%p6 add.u32 %r43, %r43, %r27; @%p6 cvt.u64.u32 %rd25, %r43; @%p6 shl.b64 %rd25, %rd25, 2;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bra L_Q4_KV_READY;\n\
         L_Q4_WAIT_LAST:\n\
         \x20   cp.async.wait_group 0;\n\
         L_Q4_KV_READY:\n\
         \x20   bar.sync 0;\n\
         \x20   mul.lo.u32 %r43, %r45, 4352; cvt.u64.u32 %rd31, %r43;\n\
         \x20   add.u64 %rd32, %rd_kr, %rd31; add.u64 %rd33, %rd_vr, %rd31;\n",
    );

    // Single FP8 -> FP16 dequant for K and V shared by all 4 queries!
    for (src_r, dst_r) in [("%rd32", "%rd18"), ("%rd33", "%rd19")] {
        for j in 0..4usize {
            let so = j * 8;
            let doff = j * 16;
            let _ = writeln!(
                s,
                "    ld.shared.v2.b32 {{%e4a, %e4b}}, [{src_r} + {so:2}];\n\
                 \x20   mov.b32 {{%h0, %h1}}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;\n\
                 \x20   mov.b32 {{%h0, %h1}}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;\n\
                 \x20   st.shared.v4.b32 [{dst_r} + {doff:2}], {{%hb0, %hb1, %hb2, %hb3}};"
            );
        }
    }
    s.push_str(
        "    bar.sync 0;\n\
         \x20   mov.u64 %rd31, %rd20;\n\
         \x20   mov.u64 %rd32, %rd21;\n",
    );

    // Shared-K QK HMMA for all 4 queries!
    for q in 0..4usize {
        let _ = writeln!(s, "    mov.f32 %fs{q}_0, 0.0; mov.f32 %fs{q}_1, 0.0; mov.f32 %fs{q}_2, 0.0; mov.f32 %fs{q}_3, 0.0;");
    }
    for ks in 0..4usize {
        let o0 = ks * 32;
        let o1 = o0 + 4224;
        let o2 = o0 + 16;
        let o3 = o0 + 4240;
        let _ = writeln!(
            s,
            "    ld.shared.b32 %ra0, [%rd31 + {o0:4}]; ld.shared.b32 %ra1, [%rd31 + {o1:4}];\n\
             \x20   ld.shared.b32 %ra2, [%rd31 + {o2:4}]; ld.shared.b32 %ra3, [%rd31 + {o3:4}];"
        );
        let q0 = ks * 2;
        let q1 = q0 + 1;
        for q in 0..4usize {
            let _ = writeln!(
                s,
                "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fs{q}_0,%fs{q}_1,%fs{q}_2,%fs{q}_3}}, {{%ra0,%ra1,%ra2,%ra3}}, {{%qq{q}_{q0},%qq{q}_{q1}}}, {{%fs{q}_0,%fs{q}_1,%fs{q}_2,%fs{q}_3}};"
            );
        }
    }
    for q in 0..4usize {
        let bo = q * 2048;
        let _ = writeln!(
            s,
            "    st.shared.f32 [%rd22 + {}], %fs{q}_0; st.shared.f32 [%rd22 + {}], %fs{q}_1;\n\
             \x20   st.shared.f32 [%rd22 + {}], %fs{q}_2; st.shared.f32 [%rd22 + {}], %fs{q}_3;",
            bo, bo + 4, bo + 256, bo + 260
        );
    }

    // Single bar.sync + shared K/V scale loads!
    s.push_str(
        "    bar.sync 0;\n\
         \x20   shl.b32 %r43, %r45, 4; shl.b32 %r37, %r4, 1; add.u32 %r43, %r43, %r37;\n\
         \x20   cvt.u64.u32 %rd34, %r43; shl.b64 %rd34, %rd34, 2;\n\
         \x20   mov.u64 %rd33, s_ks; add.u64 %rd33, %rd33, %rd34;\n\
         \x20   ld.shared.v2.f32 {%fks0, %fks1}, [%rd33 +  0];\n\
         \x20   ld.shared.v2.f32 {%fks2, %fks3}, [%rd33 + 32];\n\
         \x20   mov.u64 %rd33, s_vs; add.u64 %rd33, %rd33, %rd34;\n\
         \x20   ld.shared.v2.f32 {%fvs0, %fvs1}, [%rd33 +  0];\n\
         \x20   ld.shared.v2.f32 {%fvs2, %fvs3}, [%rd33 + 32];\n\
         \x20   mul.rn.f32 %fvs0, %fvs0, 0f42800000; mul.rn.f32 %fvs1, %fvs1, 0f42800000;\n\
         \x20   mul.rn.f32 %fvs2, %fvs2, 0f42800000; mul.rn.f32 %fvs3, %fvs3, 0f42800000;\n\
         \x20   shl.b32 %r37, %r4, 1; add.u32 %r37, %r36, %r37;\n\
         \x20   add.u32 %r38, %r37, 1; add.u32 %r39, %r37, 8; add.u32 %r40, %r37, 9;\n\
         \x20   mov.f32 %ft7, 0fF149F2CA;\n",
    );

    // Per-query online softmax (exact bit-for-bit match to q4_tc_qsa_gqa_paged_splitk_fp8kv!)
    for q in 0..4usize {
        let bo = q * 2048;
        let _ = writeln!(s, "    setp.lt.u32 %p_act{q}, %r36, %r_end{q};");
        if q >= 2 {
            let _ = writeln!(s, "    setp.gt.u32 %p0, %r_w, {q}; and.pred %p_act{q}, %p_act{q}, %p0;");
        }
        let _ = writeln!(
            s,
            "    @!%p_act{q} bra L_Q4_SM_SKIP_{q};\n\
             \x20   ld.shared.f32 %ft0, [%rd23 + {}]; ld.shared.f32 %ft1, [%rd23 + {}]; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   ld.shared.f32 %ft2, [%rd23 + {}]; ld.shared.f32 %ft3, [%rd23 + {}]; add.rn.f32 %ft2, %ft2, %ft3;\n\
             \x20   add.rn.f32 %fp0, %ft0, %ft2;\n\
             \x20   ld.shared.f32 %ft0, [%rd23 + {}]; ld.shared.f32 %ft1, [%rd23 + {}]; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   ld.shared.f32 %ft2, [%rd23 + {}]; ld.shared.f32 %ft3, [%rd23 + {}]; add.rn.f32 %ft2, %ft2, %ft3;\n\
             \x20   add.rn.f32 %fp1, %ft0, %ft2;\n\
             \x20   ld.shared.f32 %ft0, [%rd23 + {}]; ld.shared.f32 %ft1, [%rd23 + {}]; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   ld.shared.f32 %ft2, [%rd23 + {}]; ld.shared.f32 %ft3, [%rd23 + {}]; add.rn.f32 %ft2, %ft2, %ft3;\n\
             \x20   add.rn.f32 %fp2, %ft0, %ft2;\n\
             \x20   ld.shared.f32 %ft0, [%rd23 + {}]; ld.shared.f32 %ft1, [%rd23 + {}]; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   ld.shared.f32 %ft2, [%rd23 + {}]; ld.shared.f32 %ft3, [%rd23 + {}]; add.rn.f32 %ft2, %ft2, %ft3;\n\
             \x20   add.rn.f32 %fp3, %ft0, %ft2;\n\
             \x20   mul.rn.f32 %fp0, %fp0, %fks0; mul.rn.f32 %fp1, %fp1, %fks1;\n\
             \x20   mul.rn.f32 %fp2, %fp2, %fks2; mul.rn.f32 %fp3, %fp3, %fks3;\n\
             \x20   setp.lt.u32 %p5, %r37, %r_end{q}; selp.f32 %fp0, %fp0, %ft7, %p5;\n\
             \x20   setp.lt.u32 %p6, %r38, %r_end{q}; selp.f32 %fp1, %fp1, %ft7, %p6;\n\
             \x20   setp.lt.u32 %p7, %r39, %r_end{q}; selp.f32 %fp2, %fp2, %ft7, %p7;\n\
             \x20   setp.lt.u32 %p8, %r40, %r_end{q}; selp.f32 %fp3, %fp3, %ft7, %p8;\n\
             \x20   max.f32 %ft0, %fp0, %fp1; max.f32 %ft1, %fp2, %fp3; max.f32 %ft0, %ft0, %ft1;\n\
             \x20   shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;\n\
             \x20   shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;\n\
             \x20   max.f32 %ft2, %fm{q}, %ft0;\n\
             \x20   sub.rn.f32 %fa, %fm{q}, %ft2; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;\n\
             \x20   setp.le.f32 %p9, %ft2, 0fEF9A209B; selp.f32 %fa, 1.0, %fa, %p9;\n\
             \x20   mov.f32 %fm{q}, %ft2;\n\
             \x20   sub.rn.f32 %fp0, %fp0, %fm{q}; mul.rn.f32 %fp0, %fp0, 0f3FB8AA3B; ex2.approx.f32 %fp0, %fp0; selp.f32 %fp0, %fp0, 0.0, %p5;\n\
             \x20   sub.rn.f32 %fp1, %fp1, %fm{q}; mul.rn.f32 %fp1, %fp1, 0f3FB8AA3B; ex2.approx.f32 %fp1, %fp1; selp.f32 %fp1, %fp1, 0.0, %p6;\n\
             \x20   sub.rn.f32 %fp2, %fp2, %fm{q}; mul.rn.f32 %fp2, %fp2, 0f3FB8AA3B; ex2.approx.f32 %fp2, %fp2; selp.f32 %fp2, %fp2, 0.0, %p7;\n\
             \x20   sub.rn.f32 %fp3, %fp3, %fm{q}; mul.rn.f32 %fp3, %fp3, 0f3FB8AA3B; ex2.approx.f32 %fp3, %fp3; selp.f32 %fp3, %fp3, 0.0, %p8;\n\
             \x20   add.rn.f32 %ft0, %fp0, %fp1; add.rn.f32 %ft1, %fp2, %fp3; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;\n\
             \x20   fma.rn.f32 %fl{q}, %fl{q}, %fa, %ft0;\n\
             \x20   mul.rn.f32 %fp0, %fp0, %fvs0; mul.rn.f32 %fp1, %fp1, %fvs1;\n\
             \x20   mul.rn.f32 %fp2, %fp2, %fvs2; mul.rn.f32 %fp3, %fp3, %fvs3;\n\
             \x20   cvt.rn.f16x2.f32 %pb{q}_0, %fp1, %fp0; cvt.rn.f16x2.f32 %pb{q}_1, %fp3, %fp2;\n\
             \x20   shfl.sync.idx.b32 %ft4, %fa, %r34, 0x1f, 0xffffffff;\n\
             \x20   shfl.sync.idx.b32 %ft5, %fa, %r35, 0x1f, 0xffffffff;",
            bo, bo + 512, bo + 1024, bo + 1536,
            bo + 32, bo + 544, bo + 1056, bo + 1568,
            bo + 256, bo + 768, bo + 1280, bo + 1792,
            bo + 288, bo + 800, bo + 1312, bo + 1824,
        );
        for t in 0..4usize {
            let i0 = t * 4;
            let _ = writeln!(
                s,
                "    mul.rn.f32 %fo{q}_{i0}, %fo{q}_{i0}, %ft4; mul.rn.f32 %fo{q}_{}, %fo{q}_{}, %ft5; mul.rn.f32 %fo{q}_{}, %fo{q}_{}, %ft4; mul.rn.f32 %fo{q}_{}, %fo{q}_{}, %ft5;",
                i0 + 1, i0 + 1, i0 + 2, i0 + 2, i0 + 3, i0 + 3
            );
        }
        let _ = writeln!(s, "L_Q4_SM_SKIP_{q}:");
    }

    // Shared-V PV HMMA for all 4 queries!
    for t in 0..4usize {
        let base = t * 32;
        let _ = writeln!(
            s,
            "    ld.shared.b16 %h0, [%rd32 + {}]; ld.shared.b16 %h1, [%rd32 + {}]; mov.b32 %ra0, {{%h0, %h1}};\n\
             \x20   ld.shared.b16 %h2, [%rd32 + {}]; ld.shared.b16 %h3, [%rd32 + {}]; mov.b32 %ra1, {{%h2, %h3}};\n\
             \x20   ld.shared.b16 %h4, [%rd32 + {}]; ld.shared.b16 %h5, [%rd32 + {}]; mov.b32 %ra2, {{%h4, %h5}};\n\
             \x20   ld.shared.b16 %h6, [%rd32 + {}]; ld.shared.b16 %h7, [%rd32 + {}]; mov.b32 %ra3, {{%h6, %h7}};",
            base, base + 528, base + 16, base + 544,
            base + 4224, base + 4752, base + 4240, base + 4768
        );
        let i0 = t * 4;
        for q in 0..4usize {
            let _ = writeln!(
                s,
                "    @%p_act{q} mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fo{q}_{i0},%fo{q}_{},%fo{q}_{},%fo{q}_{}}}, {{%ra0,%ra1,%ra2,%ra3}}, {{%pb{q}_0,%pb{q}_1}}, {{%fo{q}_{i0},%fo{q}_{},%fo{q}_{},%fo{q}_{}}};",
                i0 + 1, i0 + 2, i0 + 3, i0 + 1, i0 + 2, i0 + 3
            );
        }
    }

    s.push_str(
        "    @!%p3 bra L_Q4_FAST_STORE;\n\
         \x20   bar.sync 0;\n\
         \x20   mov.u32 %r36, %r46;\n\
         \x20   xor.b32 %r45, %r45, 1;\n\
         \x20   bra L_Q4_LOOP;\n\
         \n\
         L_Q4_FAST_STORE:\n\
         \x20   shl.b32 %r37, %r5, 3; shl.b32 %r38, %r4, 1; add.u32 %r37, %r37, %r38;\n\
         \x20   shl.b32 %r40, %r1, 6; add.u32 %r40, %r40, %r3;\n\
         \x20   cvt.u64.u32 %rd34, %r40; shl.b64 %rd34, %rd34, 2;\n\
         \x20   cvt.u64.u32 %rd35, %r51; shl.b64 %rd35, %rd35, 10;\n",
    );
    for q in 0..4usize {
        if q >= 2 {
            let _ = writeln!(s, "    setp.le.u32 %p0, %r_w, {q}; @%p0 bra L_Q4_FAST_EMPTY;");
        }
        let _ = writeln!(s, "    setp.ge.u32 %p0, %r49, %r_end{q}; @%p0 bra L_Q4_ST_SKIP_{q};");
        for j in 0..16usize {
            let _ = write!(s, "    mul.rn.f32 %fo{q}_{j}, %fo{q}_{j}, 0f3C800000;");
            if j % 4 == 3 {
                s.push('\n');
            }
        }
        let _ = writeln!(
            s,
            "    mad.lo.u32 %r_srow, {q}, %r10, %r_bi;\n\
             \x20   shl.b32 %r38, %r_srow, 4; add.u32 %r38, %r38, %r37;\n\
             \x20   mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;\n\
             \x20   cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 10;\n\
             \x20   add.u64 %rd33, %rd33, %rd34; add.u64 %rd33, %rd8, %rd33;\n\
             \x20   add.u64 %rd32, %rd33, %rd35;"
        );
        for j in 0..8usize {
            let off = j * 32;
            let _ = writeln!(
                s,
                "    st.global.f32 [%rd33 + {off:3}], %fo{q}_{}; st.global.f32 [%rd32 + {off:3}], %fo{q}_{};",
                j * 2, j * 2 + 1
            );
        }
        let _ = writeln!(s, "L_Q4_ST_SKIP_{q}:");
    }

    s.push_str(
        "L_Q4_FAST_EMPTY:\n\
         \x20   setp.eq.u32 %p4, %r1, 0; setp.eq.u32 %p5, %r4, 0; and.pred %p4, %p4, %p5;\n\
         \x20   @!%p4 bra L_Q4_DONE;\n\
         \x20   shl.b32 %r37, %r5, 3; add.u32 %r37, %r37, %r3;\n",
    );
    for q in 0..4usize {
        if q >= 2 {
            let _ = writeln!(s, "    setp.le.u32 %p0, %r_w, {q}; @%p0 bra L_Q4_DONE;");
        }
        let _ = writeln!(
            s,
            "    mad.lo.u32 %r_srow, {q}, %r10, %r_bi;\n\
             \x20   shl.b32 %r38, %r_srow, 4; add.u32 %r38, %r38, %r37;\n\
             \x20   mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;\n\
             \x20   cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 3; add.u64 %rd33, %rd1, %rd33;\n\
             \x20   st.global.f32 [%rd33 + 0], %fm{q}; st.global.f32 [%rd33 + 4], %fl{q};"
        );
    }
    s.push_str(
        "L_Q4_DONE:\n\
         \x20   griddepcontrol.launch_dependents;\n\
         \x20   ret;\n\
         \n\
         // Exact single-query fallback loop for sparse ctx > 2048 or cps boundary (0-ULP!)\n\
         L_Q4_FALLBACK:\n\
         \x20   mov.u32 %r_fs, 0;\n\
         L_Q4_FB_S:\n\
         \x20   setp.ge.u32 %p0, %r_fs, %r_w;\n\
         \x20   @%p0 bra L_Q4_DONE;\n\
         \x20   mad.lo.u32 %r6, %r_fs, %r10, %r_bi;\n\
         \x20   cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];\n\
         \x20   add.u32 %r14, %r9, 1;\n\
         \x20   shr.u32 %r15, %r14, 2;\n\
         \x20   min.u32 %r16, %r15, %r13;\n\
         \x20   setp.gt.u32 %p1, %r15, %r13;\n\
         \x20   shl.b32 %r17, %r16, 2;\n\
         \x20   and.b32 %r18, %r14, 3;\n\
         \x20   add.u32 %r19, %r17, %r18;\n\
         \x20   shl.b32 %r20, %r15, 2;\n\
         \x20   add.u32 %r52, %r19, 15; shr.u32 %r52, %r52, 4;\n\
         \x20   add.u32 %r53, %r52, %r51; sub.u32 %r53, %r53, 1;\n\
         \x20   div.u32 %r53, %r53, %r51;\n\
         \x20   mul.lo.u32 %r49, %r48, %r53;\n\
         \x20   add.u32 %r50, %r49, %r53; min.u32 %r50, %r50, %r52;\n\
         \x20   shl.b32 %r49, %r49, 4;\n\
         \x20   shl.b32 %r50, %r50, 4; min.u32 %r50, %r50, %r19;\n\
         \x20   mov.f32 %fm0, 0fF149F2CA; mov.f32 %fl0, 0.0;\n\
         \x20   setp.ge.u32 %p3, %r49, %r50;\n\
         \x20   @%p3 bra L_Q4_FB_EMPTY;\n\
         \x20   mov.u32 %r21, 0;\n\
         \x20   @%p2 add.u64 %rd10, %rd5, %rd9;\n\
         \x20   @%p2 ld.global.u32 %r21, [%rd10];\n\
         \x20   mul.lo.u32 %r22, %r21, %r11;\n\
         \x20   cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;\n\
         \x20   mul.lo.u32 %r22, %r6, %r13;\n\
         \x20   cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;\n\
         \x20   shl.b32 %r23, %r5, 3; add.u32 %r23, %r23, %r3;\n\
         \x20   shl.b32 %r24, %r6, 12; shl.b32 %r25, %r23, 8; add.u32 %r24, %r24, %r25;\n\
         \x20   shl.b32 %r25, %r1, 6; shl.b32 %r26, %r4, 1; add.u32 %r25, %r25, %r26;\n\
         \x20   add.u32 %r24, %r24, %r25;\n\
         \x20   cvt.u64.u32 %rd13, %r24; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;\n",
    );
    for j in 0..8usize {
        let off = j * 32;
        let _ = writeln!(
            s,
            "    ld.global.v2.f32 {{%ft0, %ft1}}, [%rd13 + {off:3}]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qq0_{j}, %ft1, %ft0;"
        );
    }
    for j in 0..16usize {
        let _ = write!(s, "    mov.f32 %fo0_{j}, 0.0;");
        if j % 4 == 3 {
            s.push('\n');
        }
    }
    s.push_str(
        "    add.u32 %r37, %r49, %r27;\n\
         \x20   setp.lt.u32 %p4, %r37, %r50;\n\
         \x20   selp.u32 %r44, 16, 0, %p4; selp.u32 %r54, 4, 0, %p4;\n\
         \x20   mov.u64 %rd26, %rd15; mov.u64 %rd27, %rd16;\n\
         \x20   mov.u64 %rd_ksc, %rd_ks; mov.u64 %rd_vsc, %rd_vs;\n\
         \x20   @!%p4 bra L_Q4_FBP0_CP;\n\
         \x20   setp.lt.u32 %p5, %r37, %r17;\n\
         \x20   @!%p5 bra L_Q4_FBP0_TAIL;\n\
         \x20   shr.u32 %r39, %r37, 2; and.b32 %r40, %r37, 3; mov.u32 %r41, %r39;\n\
         \x20   @%p1 cvt.u64.u32 %rd25, %r39; @%p1 shl.b64 %rd25, %rd25, 2; @%p1 add.u64 %rd25, %rd12, %rd25; @%p1 ld.global.u32 %r41, [%rd25];\n\
         \x20   shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40; bra L_Q4_FBP0_ADDR;\n\
         L_Q4_FBP0_TAIL:\n\
         \x20   sub.u32 %r39, %r37, %r17; add.u32 %r38, %r20, %r39;\n\
         L_Q4_FBP0_ADDR:\n\
         \x20   @%p2 bra L_Q4_FBP0_PAGED;\n\
         \x20   cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 9; shl.b32 %r41, %r38, 1; add.u32 %r41, %r41, %r5; bra L_Q4_FBP0_PTR;\n\
         L_Q4_FBP0_PAGED:\n\
         \x20   shr.u32 %r39, %r38, 6; and.b32 %r40, %r38, 63;\n\
         \x20   cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26; ld.global.u32 %r39, [%rd26];\n\
         \x20   shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;\n\
         \x20   cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9; shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;\n\
         L_Q4_FBP0_PTR:\n\
         \x20   add.u64 %rd26, %rd15, %rd25; add.u64 %rd27, %rd16, %rd25;\n\
         \x20   cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2; add.u64 %rd_ksc, %rd_ks, %rd_sc; add.u64 %rd_vsc, %rd_vs, %rd_sc;\n\
         L_Q4_FBP0_CP:\n\
         \x20   cp.async.cg.shared.global [%rd_kr +  0], [%rd26 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_kr + 16], [%rd26 + 16], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_vr +  0], [%rd27 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd_vr + 16], [%rd27 + 16], 16, %r44;\n\
         \x20   setp.eq.u32 %p6, %r28, 0;\n\
         \x20   @%p6 cvt.u64.u32 %rd25, %r27; @%p6 shl.b64 %rd25, %rd25, 2;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;\n\
         \x20   cp.async.commit_group;\n\
         \x20   mov.u32 %r36, %r49; mov.u32 %r45, 0;\n\
         L_Q4_FB_LOOP:\n\
         \x20   add.u32 %r46, %r36, 16; setp.lt.u32 %p3, %r46, %r50; @!%p3 bra L_Q4_FB_WL;\n\
         \x20   xor.b32 %r47, %r45, 1; mul.lo.u32 %r43, %r47, 4352; cvt.u64.u32 %rd28, %r43;\n\
         \x20   add.u64 %rd29, %rd_kr, %rd28; add.u64 %rd30, %rd_vr, %rd28;\n\
         \x20   add.u32 %r37, %r46, %r27; setp.lt.u32 %p4, %r37, %r50;\n\
         \x20   selp.u32 %r44, 16, 0, %p4; selp.u32 %r54, 4, 0, %p4;\n\
         \x20   mov.u64 %rd26, %rd15; mov.u64 %rd27, %rd16; mov.u64 %rd_ksc, %rd_ks; mov.u64 %rd_vsc, %rd_vs;\n\
         \x20   @!%p4 bra L_Q4_FBNX_CP;\n\
         \x20   setp.lt.u32 %p5, %r37, %r17; @!%p5 bra L_Q4_FBNX_TAIL;\n\
         \x20   shr.u32 %r39, %r37, 2; and.b32 %r40, %r37, 3; mov.u32 %r41, %r39;\n\
         \x20   @%p1 cvt.u64.u32 %rd25, %r39; @%p1 shl.b64 %rd25, %rd25, 2; @%p1 add.u64 %rd25, %rd12, %rd25; @%p1 ld.global.u32 %r41, [%rd25];\n\
         \x20   shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40; bra L_Q4_FBNX_ADDR;\n\
         L_Q4_FBNX_TAIL:\n\
         \x20   sub.u32 %r39, %r37, %r17; add.u32 %r38, %r20, %r39;\n\
         L_Q4_FBNX_ADDR:\n\
         \x20   @%p2 bra L_Q4_FBNX_PAGED;\n\
         \x20   cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 9; shl.b32 %r41, %r38, 1; add.u32 %r41, %r41, %r5; bra L_Q4_FBNX_PTR;\n\
         L_Q4_FBNX_PAGED:\n\
         \x20   shr.u32 %r39, %r38, 6; and.b32 %r40, %r38, 63;\n\
         \x20   cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26; ld.global.u32 %r39, [%rd26];\n\
         \x20   shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;\n\
         \x20   cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9; shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;\n\
         L_Q4_FBNX_PTR:\n\
         \x20   add.u64 %rd26, %rd15, %rd25; add.u64 %rd27, %rd16, %rd25;\n\
         \x20   cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2; add.u64 %rd_ksc, %rd_ks, %rd_sc; add.u64 %rd_vsc, %rd_vs, %rd_sc;\n\
         L_Q4_FBNX_CP:\n\
         \x20   cp.async.cg.shared.global [%rd29 +  0], [%rd26 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd29 + 16], [%rd26 + 16], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd30 +  0], [%rd27 +  0], 16, %r44;\n\
         \x20   cp.async.cg.shared.global [%rd30 + 16], [%rd27 + 16], 16, %r44;\n\
         \x20   setp.eq.u32 %p6, %r28, 0;\n\
         \x20   @%p6 shl.b32 %r43, %r47, 4; @%p6 add.u32 %r43, %r43, %r27; @%p6 cvt.u64.u32 %rd25, %r43; @%p6 shl.b64 %rd25, %rd25, 2;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;\n\
         \x20   @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;\n\
         \x20   cp.async.commit_group; cp.async.wait_group 1; bra L_Q4_FB_READY;\n\
         L_Q4_FB_WL:\n\
         \x20   cp.async.wait_group 0;\n\
         L_Q4_FB_READY:\n\
         \x20   bar.sync 0;\n\
         \x20   mul.lo.u32 %r43, %r45, 4352; cvt.u64.u32 %rd31, %r43;\n\
         \x20   add.u64 %rd32, %rd_kr, %rd31; add.u64 %rd33, %rd_vr, %rd31;\n",
    );
    for (src_r, dst_r) in [("%rd32", "%rd18"), ("%rd33", "%rd19")] {
        for j in 0..4usize {
            let so = j * 8;
            let doff = j * 16;
            let _ = writeln!(
                s,
                "    ld.shared.v2.b32 {{%e4a, %e4b}}, [{src_r} + {so:2}];\n\
                 \x20   mov.b32 {{%h0, %h1}}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;\n\
                 \x20   mov.b32 {{%h0, %h1}}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;\n\
                 \x20   st.shared.v4.b32 [{dst_r} + {doff:2}], {{%hb0, %hb1, %hb2, %hb3}};"
            );
        }
    }
    s.push_str(
        "    bar.sync 0;\n\
         \x20   mov.u64 %rd31, %rd20; mov.u64 %rd32, %rd21;\n\
         \x20   mov.f32 %fs0_0, 0.0; mov.f32 %fs0_1, 0.0; mov.f32 %fs0_2, 0.0; mov.f32 %fs0_3, 0.0;\n",
    );
    for ks in 0..4usize {
        let o0 = ks * 32;
        let _ = writeln!(
            s,
            "    ld.shared.b32 %ra0, [%rd31 + {}]; ld.shared.b32 %ra1, [%rd31 + {}];\n\
             \x20   ld.shared.b32 %ra2, [%rd31 + {}]; ld.shared.b32 %ra3, [%rd31 + {}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fs0_0,%fs0_1,%fs0_2,%fs0_3}}, {{%ra0,%ra1,%ra2,%ra3}}, {{%qq0_{},%qq0_{}}}, {{%fs0_0,%fs0_1,%fs0_2,%fs0_3}};",
            o0, o0 + 4224, o0 + 16, o0 + 4240, ks * 2, ks * 2 + 1
        );
    }
    s.push_str(
        "    st.shared.f32 [%rd22 + 0], %fs0_0; st.shared.f32 [%rd22 + 4], %fs0_1;\n\
         \x20   st.shared.f32 [%rd22 + 256], %fs0_2; st.shared.f32 [%rd22 + 260], %fs0_3;\n\
         \x20   bar.sync 0;\n\
         \x20   ld.shared.f32 %ft0, [%rd23 +    0]; ld.shared.f32 %ft1, [%rd23 +  512]; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   ld.shared.f32 %ft2, [%rd23 + 1024]; ld.shared.f32 %ft3, [%rd23 + 1536]; add.rn.f32 %ft2, %ft2, %ft3;\n\
         \x20   add.rn.f32 %fp0, %ft0, %ft2;\n\
         \x20   ld.shared.f32 %ft0, [%rd23 +   32]; ld.shared.f32 %ft1, [%rd23 +  544]; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   ld.shared.f32 %ft2, [%rd23 + 1056]; ld.shared.f32 %ft3, [%rd23 + 1568]; add.rn.f32 %ft2, %ft2, %ft3;\n\
         \x20   add.rn.f32 %fp1, %ft0, %ft2;\n\
         \x20   ld.shared.f32 %ft0, [%rd23 +  256]; ld.shared.f32 %ft1, [%rd23 +  768]; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   ld.shared.f32 %ft2, [%rd23 + 1280]; ld.shared.f32 %ft3, [%rd23 + 1792]; add.rn.f32 %ft2, %ft2, %ft3;\n\
         \x20   add.rn.f32 %fp2, %ft0, %ft2;\n\
         \x20   ld.shared.f32 %ft0, [%rd23 +  288]; ld.shared.f32 %ft1, [%rd23 +  800]; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   ld.shared.f32 %ft2, [%rd23 + 1312]; ld.shared.f32 %ft3, [%rd23 + 1824]; add.rn.f32 %ft2, %ft2, %ft3;\n\
         \x20   add.rn.f32 %fp3, %ft0, %ft2;\n\
         \x20   shl.b32 %r43, %r45, 4; shl.b32 %r37, %r4, 1; add.u32 %r43, %r43, %r37;\n\
         \x20   cvt.u64.u32 %rd34, %r43; shl.b64 %rd34, %rd34, 2;\n\
         \x20   mov.u64 %rd33, s_ks; add.u64 %rd33, %rd33, %rd34;\n\
         \x20   ld.shared.v2.f32 {%ft0, %ft1}, [%rd33 +  0]; ld.shared.v2.f32 {%ft2, %ft3}, [%rd33 + 32];\n\
         \x20   mul.rn.f32 %fp0, %fp0, %ft0; mul.rn.f32 %fp1, %fp1, %ft1;\n\
         \x20   mul.rn.f32 %fp2, %fp2, %ft2; mul.rn.f32 %fp3, %fp3, %ft3;\n\
         \x20   shl.b32 %r37, %r4, 1; add.u32 %r37, %r36, %r37;\n\
         \x20   mov.f32 %ft7, 0fF149F2CA;\n\
         \x20   setp.lt.u32 %p5, %r37, %r50; selp.f32 %fp0, %fp0, %ft7, %p5;\n\
         \x20   add.u32 %r38, %r37, 1; setp.lt.u32 %p6, %r38, %r50; selp.f32 %fp1, %fp1, %ft7, %p6;\n\
         \x20   add.u32 %r39, %r37, 8; setp.lt.u32 %p7, %r39, %r50; selp.f32 %fp2, %fp2, %ft7, %p7;\n\
         \x20   add.u32 %r40, %r37, 9; setp.lt.u32 %p8, %r40, %r50; selp.f32 %fp3, %fp3, %ft7, %p8;\n\
         \x20   max.f32 %ft0, %fp0, %fp1; max.f32 %ft1, %fp2, %fp3; max.f32 %ft0, %ft0, %ft1;\n\
         \x20   shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;\n\
         \x20   shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;\n\
         \x20   max.f32 %ft2, %fm0, %ft0;\n\
         \x20   sub.rn.f32 %fa, %fm0, %ft2; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;\n\
         \x20   setp.le.f32 %p9, %ft2, 0fEF9A209B; selp.f32 %fa, 1.0, %fa, %p9;\n\
         \x20   mov.f32 %fm0, %ft2;\n\
         \x20   sub.rn.f32 %fp0, %fp0, %fm0; mul.rn.f32 %fp0, %fp0, 0f3FB8AA3B; ex2.approx.f32 %fp0, %fp0; selp.f32 %fp0, %fp0, 0.0, %p5;\n\
         \x20   sub.rn.f32 %fp1, %fp1, %fm0; mul.rn.f32 %fp1, %fp1, 0f3FB8AA3B; ex2.approx.f32 %fp1, %fp1; selp.f32 %fp1, %fp1, 0.0, %p6;\n\
         \x20   sub.rn.f32 %fp2, %fp2, %fm0; mul.rn.f32 %fp2, %fp2, 0f3FB8AA3B; ex2.approx.f32 %fp2, %fp2; selp.f32 %fp2, %fp2, 0.0, %p7;\n\
         \x20   sub.rn.f32 %fp3, %fp3, %fm0; mul.rn.f32 %fp3, %fp3, 0f3FB8AA3B; ex2.approx.f32 %fp3, %fp3; selp.f32 %fp3, %fp3, 0.0, %p8;\n\
         \x20   add.rn.f32 %ft0, %fp0, %fp1; add.rn.f32 %ft1, %fp2, %fp3; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;\n\
         \x20   fma.rn.f32 %fl0, %fl0, %fa, %ft0;\n\
         \x20   mov.u64 %rd33, s_vs; add.u64 %rd33, %rd33, %rd34;\n\
         \x20   ld.shared.v2.f32 {%ft0, %ft1}, [%rd33 +  0]; ld.shared.v2.f32 {%ft2, %ft3}, [%rd33 + 32];\n\
         \x20   mul.rn.f32 %ft0, %ft0, 0f42800000; mul.rn.f32 %ft1, %ft1, 0f42800000;\n\
         \x20   mul.rn.f32 %ft2, %ft2, 0f42800000; mul.rn.f32 %ft3, %ft3, 0f42800000;\n\
         \x20   mul.rn.f32 %fp0, %fp0, %ft0; mul.rn.f32 %fp1, %fp1, %ft1;\n\
         \x20   mul.rn.f32 %fp2, %fp2, %ft2; mul.rn.f32 %fp3, %fp3, %ft3;\n\
         \x20   cvt.rn.f16x2.f32 %pb0_0, %fp1, %fp0; cvt.rn.f16x2.f32 %pb0_1, %fp3, %fp2;\n\
         \x20   shfl.sync.idx.b32 %ft4, %fa, %r34, 0x1f, 0xffffffff;\n\
         \x20   shfl.sync.idx.b32 %ft5, %fa, %r35, 0x1f, 0xffffffff;\n",
    );
    for t in 0..4usize {
        let i0 = t * 4;
        let _ = writeln!(
            s,
            "    mul.rn.f32 %fo0_{i0}, %fo0_{i0}, %ft4; mul.rn.f32 %fo0_{}, %fo0_{}, %ft5; mul.rn.f32 %fo0_{}, %fo0_{}, %ft4; mul.rn.f32 %fo0_{}, %fo0_{}, %ft5;",
            i0 + 1, i0 + 1, i0 + 2, i0 + 2, i0 + 3, i0 + 3
        );
    }
    for t in 0..4usize {
        let base = t * 32;
        let i0 = t * 4;
        let _ = writeln!(
            s,
            "    ld.shared.b16 %h0, [%rd32 + {}]; ld.shared.b16 %h1, [%rd32 + {}]; mov.b32 %ra0, {{%h0, %h1}};\n\
             \x20   ld.shared.b16 %h2, [%rd32 + {}]; ld.shared.b16 %h3, [%rd32 + {}]; mov.b32 %ra1, {{%h2, %h3}};\n\
             \x20   ld.shared.b16 %h4, [%rd32 + {}]; ld.shared.b16 %h5, [%rd32 + {}]; mov.b32 %ra2, {{%h4, %h5}};\n\
             \x20   ld.shared.b16 %h6, [%rd32 + {}]; ld.shared.b16 %h7, [%rd32 + {}]; mov.b32 %ra3, {{%h6, %h7}};\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fo0_{i0},%fo0_{},%fo0_{},%fo0_{}}}, {{%ra0,%ra1,%ra2,%ra3}}, {{%pb0_0,%pb0_1}}, {{%fo0_{i0},%fo0_{},%fo0_{},%fo0_{}}};",
            base, base + 528, base + 16, base + 544,
            base + 4224, base + 4752, base + 4240, base + 4768,
            i0 + 1, i0 + 2, i0 + 3, i0 + 1, i0 + 2, i0 + 3
        );
    }
    s.push_str(
        "    @!%p3 bra L_Q4_FB_STORE;\n\
         \x20   bar.sync 0; mov.u32 %r36, %r46; xor.b32 %r45, %r45, 1; bra L_Q4_FB_LOOP;\n\
         L_Q4_FB_STORE:\n",
    );
    for j in 0..16usize {
        let _ = write!(s, "    mul.rn.f32 %fo0_{j}, %fo0_{j}, 0f3C800000;");
        if j % 4 == 3 {
            s.push('\n');
        }
    }
    s.push_str(
        "    shl.b32 %r37, %r5, 3; shl.b32 %r38, %r4, 1; add.u32 %r37, %r37, %r38;\n\
         \x20   shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;\n\
         \x20   mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;\n\
         \x20   cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 10;\n\
         \x20   shl.b32 %r40, %r1, 6; add.u32 %r40, %r40, %r3;\n\
         \x20   cvt.u64.u32 %rd34, %r40; shl.b64 %rd34, %rd34, 2;\n\
         \x20   add.u64 %rd33, %rd33, %rd34; add.u64 %rd33, %rd8, %rd33;\n\
         \x20   cvt.u64.u32 %rd35, %r51; shl.b64 %rd35, %rd35, 10; add.u64 %rd34, %rd33, %rd35;\n",
    );
    for j in 0..8usize {
        let off = j * 32;
        let _ = writeln!(
            s,
            "    st.global.f32 [%rd33 + {off:3}], %fo0_{}; st.global.f32 [%rd34 + {off:3}], %fo0_{};",
            j * 2, j * 2 + 1
        );
    }
    s.push_str(
        "L_Q4_FB_EMPTY:\n\
         \x20   setp.eq.u32 %p4, %r1, 0; setp.eq.u32 %p5, %r4, 0; and.pred %p4, %p4, %p5;\n\
         \x20   @!%p4 bra L_Q4_FB_NEXT;\n\
         \x20   shl.b32 %r37, %r5, 3; add.u32 %r37, %r37, %r3;\n\
         \x20   shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;\n\
         \x20   mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;\n\
         \x20   cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 3; add.u64 %rd33, %rd1, %rd33;\n\
         \x20   st.global.f32 [%rd33 + 0], %fm0; st.global.f32 [%rd33 + 4], %fl0;\n\
         L_Q4_FB_NEXT:\n\
         \x20   bar.sync 0;\n\
         \x20   add.u32 %r_fs, %r_fs, 1;\n\
         \x20   bra L_Q4_FB_S;\n\
         }\n",
    );
    s
}

fn build_ent_qsa_verify_bq4_bkv64_f16_fp8kv_ptx() -> String {
    let mut s = String::with_capacity(64 * 1024);

    let emit_dequant_fp8_to_f16 = |dst: &mut String, s_base_off: u32, full_64: bool| {
        let _ = writeln!(
            dst,
            "    add.u64 %rd26, %rd7, {s_base_off}; add.u64 %rd27, %rd26, %rd18; add.u64 %rd13, %rd26, %rd12; add.u64 %rd26, %rd26, %rd17;"
        );
        let slices: &[u32] = if full_64 { &[0, 2048, 4096, 6144] } else { &[0] };
        // Half 1 (D=128..255) at +8192..+14336 -> FP16 tiles 2 & 3 at +16384..+30720 (disjoint, no barrier!)
        for &sl in slices {
            let src_h1 = 8192 + sl;
            let dst_t2 = 16384 + sl;
            let dst_t3 = 24576 + sl;
            let _ = writeln!(
                dst,
                "    ld.shared.v2.b32 {{%hb0, %hb1}}, [%rd26 + {src_h1}];\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb0; cvt.rn.f16x2.e4m3x2 %tb0, %he0; cvt.rn.f16x2.e4m3x2 %tb1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb1; cvt.rn.f16x2.e4m3x2 %tb2, %he0; cvt.rn.f16x2.e4m3x2 %tb3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t2}], {{%tb0, %tb1, %tb2, %tb3}};\n\
                 \x20   ld.shared.v2.b32 {{%hb0, %hb1}}, [%rd27 + {src_h1}];\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb0; cvt.rn.f16x2.e4m3x2 %tb0, %he0; cvt.rn.f16x2.e4m3x2 %tb1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb1; cvt.rn.f16x2.e4m3x2 %tb2, %he0; cvt.rn.f16x2.e4m3x2 %tb3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t3}], {{%tb0, %tb1, %tb2, %tb3}};"
            );
        }
        // Load all of Half 0 (D=0..127) into %hb0..%hb15, bar.sync 0, then write FP16 tiles 0 & 1!
        for (idx, &sl) in slices.iter().enumerate() {
            let r0 = idx * 4;
            let r1 = r0 + 1;
            let r2 = r0 + 2;
            let r3 = r0 + 3;
            let _ = writeln!(
                dst,
                "    ld.shared.v2.b32 {{%hb{r0}, %hb{r1}}}, [%rd26 + {sl}];\n\
                 \x20   ld.shared.v2.b32 {{%hb{r2}, %hb{r3}}}, [%rd27 + {sl}];"
            );
        }
        dst.push_str("    bar.sync 0;\n");
        for (idx, &sl) in slices.iter().enumerate() {
            let r0 = idx * 4;
            let r1 = r0 + 1;
            let r2 = r0 + 2;
            let r3 = r0 + 3;
            let dst_t1 = 8192 + sl;
            let _ = writeln!(
                dst,
                "    mov.b32 {{%he0, %he1}}, %hb{r0}; cvt.rn.f16x2.e4m3x2 %tb0, %he0; cvt.rn.f16x2.e4m3x2 %tb1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r1}; cvt.rn.f16x2.e4m3x2 %tb2, %he0; cvt.rn.f16x2.e4m3x2 %tb3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {sl}], {{%tb0, %tb1, %tb2, %tb3}};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r2}; cvt.rn.f16x2.e4m3x2 %tb0, %he0; cvt.rn.f16x2.e4m3x2 %tb1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r3}; cvt.rn.f16x2.e4m3x2 %tb2, %he0; cvt.rn.f16x2.e4m3x2 %tb3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t1}], {{%tb0, %tb1, %tb2, %tb3}};"
            );
        }
    };

    let emit_load_k_fp8 = |dst: &mut String, tag: &str, meta_reg: &str, cnt_reg: &str, ks_dst: &str| {
        for sl in 0..4usize {
            let slot_add = sl * 4;
            let sk_h0 = sl * 2048;
            let sk_h1 = 8192 + sk_h0;
            let ks_off = sl * 64;
            let _ = writeln!(
                dst,
                "    add.u32 %r45, %r40, {slot_add}; setp.lt.u32 %p0, %r45, {cnt_reg}; selp.u32 %r_sz, 16, 0, %p0; selp.u32 %r_szs, 4, 0, %p0;\n\
                 \x20   mov.u64 %rd10, %rd14; mov.u64 %rd11, %rd_gks; mov.u32 %r_pt{sl}, 0;\n\
                 \x20   @!%p0 bra L_QV64_{tag}_CP{sl};\n\
                 \x20   cvt.u64.u32 %rd9, %r45; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, {meta_reg}, %rd9; ld.shared.u32 %r42, [%rd9];\n\
                 \x20   shl.b32 %r42, %r42, 2; add.u32 %r42, %r42, %r41;\n\
                 \x20   @!%p10 bra L_QV64_{tag}_CT{sl};\n\
                 \x20   shr.u32 %r43, %r42, 6; and.b32 %r44, %r42, 63;\n\
                 \x20   cvt.u64.u32 %rd9, %r43; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_bt, %rd9; ld.global.u32 %r43, [%rd9];\n\
                 \x20   shl.b32 %r43, %r43, 6; add.u32 %r42, %r43, %r44;\n\
                 L_QV64_{tag}_CT{sl}:\n\
                 \x20   mov.u32 %r_pt{sl}, %r42;\n\
                 \x20   cvt.u64.u32 %rd9, %r42; shl.b64 %rd9, %rd9, 9; add.u64 %rd10, %rd14, %rd9;\n\
                 \x20   @%p13 cvt.u64.u32 %rd9, %r42; @%p13 shl.b64 %rd9, %rd9, 3; @%p13 add.u64 %rd11, %rd_gks, %rd9;\n\
                 L_QV64_{tag}_CP{sl}:\n\
                 \x20   cp.async.cg.shared.global [%rd_sk + {sk_h0}], [%rd10 +   0], 16, %r_sz;\n\
                 \x20   cp.async.cg.shared.global [%rd_sk + {sk_h1}], [%rd10 + 128], 16, %r_sz;\n\
                 \x20   @%p13 add.u64 %rd9, {ks_dst}, %rd20; @%p13 cp.async.ca.shared.global [%rd9 + {ks_off}], [%rd11], 4, %r_szs;"
            );
        }
        dst.push_str("    cp.async.commit_group;\n");
    };

    let emit_load_v_fp8 = |dst: &mut String, cnt_reg: &str| {
        for sl in 0..4usize {
            let slot_add = sl * 4;
            let sv_h0 = sl * 2048;
            let sv_h1 = 8192 + sv_h0;
            let vs_off = sl * 64;
            let _ = writeln!(
                dst,
                "    add.u32 %r45, %r40, {slot_add}; setp.lt.u32 %p0, %r45, {cnt_reg}; selp.u32 %r_sz, 16, 0, %p0; selp.u32 %r_szs, 4, 0, %p0;\n\
                 \x20   cvt.u64.u32 %rd9, %r_pt{sl}; shl.b64 %rd10, %rd9, 9; add.u64 %rd10, %rd15, %rd10; selp.u64 %rd10, %rd10, %rd15, %p0;\n\
                 \x20   cp.async.cg.shared.global [%rd_sv + {sv_h0}], [%rd10 +   0], 16, %r_sz;\n\
                 \x20   cp.async.cg.shared.global [%rd_sv + {sv_h1}], [%rd10 + 128], 16, %r_sz;\n\
                 \x20   @%p13 shl.b64 %rd11, %rd9, 3; @%p13 add.u64 %rd11, %rd_gvs, %rd11; @%p13 selp.u64 %rd11, %rd11, %rd_gvs, %p0;\n\
                 \x20   @%p13 add.u64 %rd9, %rd_vs, %rd20; @%p13 cp.async.ca.shared.global [%rd9 + {vs_off}], [%rd11], 4, %r_szs;"
            );
        }
        dst.push_str("    cp.async.commit_group;\n");
    };

    let emit_merge16 = |dst: &mut String, tag: &str, meta_dst: &str| {
        let _ = writeln!(
            dst,
            "    mov.u32 %r_ke, 0; mov.u32 %r_k, 0;\n\
             L_QV64_{tag}_LOOP:\n\
             \x20   mov.u32 %r_min, %r_val;\n\
             \x20   shfl.sync.bfly.b32 %r30, %r_min, 4, 0x1f, 0xffffffff; min.u32 %r_min, %r_min, %r30;\n\
             \x20   shfl.sync.bfly.b32 %r30, %r_min, 2, 0x1f, 0xffffffff; min.u32 %r_min, %r_min, %r30;\n\
             \x20   shfl.sync.bfly.b32 %r30, %r_min, 1, 0x1f, 0xffffffff; min.u32 %r_min, %r_min, %r30;\n\
             \x20   setp.ne.u32 %p2, %r_min, 0xFFFFFFFF; setp.eq.u32 %p3, %r_val, %r_min; and.pred %p3, %p3, %p2; and.pred %p3, %p3, %p_act;\n\
             \x20   vote.sync.ballot.b32 %r_bm, %p3, 0xffffffff; and.b32 %r_bm, %r_bm, 255;\n\
             \x20   setp.eq.u32 %p4, %r2, 0;\n\
             \x20   @!%p4 bra L_QV64_{tag}_ADV;\n\
             \x20   cvt.u64.u32 %rd9, %r_k; shl.b64 %rd9, %rd9, 2; add.u64 %rd10, {meta_dst}, %rd9;\n\
             \x20   selp.u32 %r30, %r_min, 0, %p2; st.shared.u32 [%rd10 +  0], %r30;\n\
             \x20   selp.u32 %r30, %r_bm,  0, %p2; st.shared.u32 [%rd10 + 64], %r30;\n\
             \x20   @%p2 add.u32 %r_ke, %r_ke, 1;\n\
             L_QV64_{tag}_ADV:\n\
             \x20   @!%p3 bra L_QV64_{tag}_NEXT;\n\
             \x20   add.u32 %r_ptr, %r_ptr, 1; setp.lt.u32 %p5, %r_ptr, %r_nsel; mov.u32 %r_val, 0xFFFFFFFF;\n\
             \x20   @!%p5 bra L_QV64_{tag}_NEXT;\n\
             \x20   mov.u32 %r_val, %r_ptr;\n\
             \x20   @%p_sp cvt.u64.u32 %rd9, %r_ptr; @%p_sp shl.b64 %rd9, %rd9, 2; @%p_sp add.u64 %rd9, %rd_tk, %rd9; @%p_sp ld.global.u32 %r_val, [%rd9];\n\
             L_QV64_{tag}_NEXT:\n\
             \x20   add.u32 %r_k, %r_k, 1; setp.lt.u32 %p6, %r_k, 16; @%p6 bra L_QV64_{tag}_LOOP;\n\
             \x20   setp.eq.u32 %p4, %r2, 0; @%p4 st.shared.u32 [{meta_dst} + 128], %r_ke;"
        );
    };

    let emit_o_rescale = |dst: &mut String, tag: &str| {
        let _ = writeln!(dst, "    setp.eq.f32 %p0, %fx4, 1.0; vote.sync.all.pred %p0, %p0, 0xffffffff; @%p0 bra L_QV64_{tag}_SK0;");
        for g in 0..16usize {
            let a = g * 8;
            let b = a + 1;
            let c = a + 4;
            let d = a + 5;
            let _ = writeln!(
                dst,
                "    mul.rn.f32 %fo{a}, %fo{a}, %fx4; mul.rn.f32 %fo{b}, %fo{b}, %fx4; mul.rn.f32 %fo{c}, %fo{c}, %fx4; mul.rn.f32 %fo{d}, %fo{d}, %fx4;"
            );
        }
        let _ = writeln!(dst, "L_QV64_{tag}_SK0:\n    setp.eq.f32 %p1, %fx5, 1.0; vote.sync.all.pred %p1, %p1, 0xffffffff; @%p1 bra L_QV64_{tag}_SK1;");
        for g in 0..16usize {
            let a = g * 8 + 2;
            let b = a + 1;
            let c = a + 4;
            let d = a + 5;
            let _ = writeln!(
                dst,
                "    mul.rn.f32 %fo{a}, %fo{a}, %fx5; mul.rn.f32 %fo{b}, %fo{b}, %fx5; mul.rn.f32 %fo{c}, %fo{c}, %fx5; mul.rn.f32 %fo{d}, %fo{d}, %fx5;"
            );
        }
        let _ = writeln!(dst, "L_QV64_{tag}_SK1:");
    };

    let fo_all: String = (0..128usize).map(|i| format!("%fo{i}")).collect::<Vec<_>>().join(",");
    let fs_32: String = (0..32usize).map(|i| format!("%fs{i}")).collect::<Vec<_>>().join(",");
    let fs_16: String = (0..16usize).map(|i| format!("%fs{i}")).collect::<Vec<_>>().join(",");

    s.push_str(
        ".visible .entry ent_wgmma_qsa_gqa_verify_bq4_bkv64_f16_fp8kv(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_gate,\n\
         \x20   .param .u64 p_k_cache_fp8,\n\
         \x20   .param .u64 p_v_cache_fp8,\n\
         \x20   .param .u64 p_k_scale,\n\
         \x20   .param .u64 p_v_scale,\n\
         \x20   .param .u64 p_block_tables,\n\
         \x20   .param .u64 p_slot_ids,\n\
         \x20   .param .u64 p_pos_arr,\n\
         \x20   .param .u64 p_topk_idx,\n\
         \x20   .param .u64 p_out_bf16,\n\
         \x20   .param .u32 p_row_off,\n\
         \x20   .param .u32 p_max_blocks,\n\
         \x20   .param .u32 p_topk\n\
         )\n\
         .maxntid 128, 1, 1\n\
         {\n\
         \x20   .reg .pred %p<16>, %pq<16>, %p_sp, %p_hasn, %p_act, %p_s0, %p_s1;\n\
         \x20   .reg .b16  %he<2>;\n\
         \x20   .reg .u32  %r<50>, %r_b, %r_w, %r_rem, %r_tw, %r_ptr, %r_nsel, %r_val, %r_min, %r_bm, %r_ke, %r_k;\n\
         \x20   .reg .u32  %r_bit0, %r_bit1, %r_tm0, %r_tm1, %r_sz, %r_szs, %r_cnt, %r_ncnt, %r_pt<4>;\n\
         \x20   .reg .u64  %rd<28>, %rd_qa0, %rd_ka0, %rd_va0, %rd_sk, %rd_sv, %rd_ta2, %rd_tb2;\n\
         \x20   .reg .u64  %rd_o0, %rd_o1, %rd_g0, %rd_g1, %rd_tk, %rd_bt, %rd_cur, %rd_nxt;\n\
         \x20   .reg .u64  %rd_gks, %rd_gvs, %rd_ksc, %rd_ksn, %rd_vs;\n\
         \x20   .reg .f32  %fo<128>, %fs<32>, %fx<8>, %fm0, %fm1, %fl0, %fl1;\n\
         \x20   .reg .b32  %pa<16>, %hb<16>, %tb<4>;\n\
         \n\
         \x20   ld.param.u64 %rd0,    [p_q];\n\
         \x20   ld.param.u64 %rd1,    [p_gate];\n\
         \x20   ld.param.u64 %rd2,    [p_k_cache_fp8];\n\
         \x20   ld.param.u64 %rd3,    [p_v_cache_fp8];\n\
         \x20   ld.param.u64 %rd_gks, [p_k_scale];\n\
         \x20   ld.param.u64 %rd_gvs, [p_v_scale];\n\
         \x20   ld.param.u64 %rd4,    [p_block_tables];\n\
         \x20   ld.param.u64 %rd5,    [p_slot_ids];\n\
         \x20   ld.param.u64 %rd6,    [p_pos_arr];\n\
         \x20   ld.param.u64 %rd22,   [p_topk_idx];\n\
         \x20   ld.param.u64 %rd23,   [p_out_bf16];\n\
         \x20   ld.param.u32 %r10,    [p_row_off];\n\
         \x20   ld.param.u32 %r11,    [p_max_blocks];\n\
         \x20   ld.param.u32 %r12,    [p_topk];\n\
         \n\
         \x20   setp.ne.u64 %p10, %rd4, 0;\n\
         \x20   setp.ne.u64 %p11, %rd1, 0;\n\
         \x20   and.b32 %r_b, %r10, 0xFFFF;\n\
         \x20   shr.u32 %r_w, %r10, 16;\n\
         \n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   shr.u32 %r1, %r0, 5;\n\
         \x20   and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2;\n\
         \x20   and.b32 %r4, %r2, 3;\n\
         \x20   shl.b32 %r14, %r4, 1;\n\
         \x20   shr.u32 %r15, %r14, 2;\n\
         \x20   setp.eq.u32 %p12, %r1, 0;\n\
         \x20   mov.u32 %r7, %ctaid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y;\n\
         \n\
         \x20   griddepcontrol.wait;\n\
         \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd6, %rd9;\n\
         \x20   ld.global.u32 %r9, [%rd9];\n\
         \x20   and.b32 %r_rem, %r9, 3;\n\
         \x20   and.b32 %r13, %r9, 0xFFFFFFFC;\n\
         \x20   add.u32 %r_tw, %r_rem, %r_w;\n\
         \n\
         \x20   mov.u64 %rd_bt, 0;\n\
         \x20   @!%p10 bra L_QV64_BT_OK;\n\
         \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
         \x20   ld.global.u32 %r16, [%rd9];\n\
         \x20   mul.lo.u32 %r16, %r16, %r11;\n\
         \x20   cvt.u64.u32 %rd_bt, %r16; shl.b64 %rd_bt, %rd_bt, 2; add.u64 %rd_bt, %rd4, %rd_bt;\n\
         L_QV64_BT_OK:\n\
         \x20   and.b32 %r19, %r0, 7;\n\
         \x20   shr.u32 %r20, %r0, 3;\n\
         \x20   setp.eq.u32 %p13, %r19, 0;\n\
         \x20   and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;\n\
         \x20   shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd12, %r22;\n\
         \x20   // 0-bank-conflict 8B read offsets into 128B-swizzled FP8\n\
         \x20   shr.u32 %r26, %r19, 1; and.b32 %r27, %r20, 7;\n\
         \x20   xor.b32 %r28, %r26, %r27; add.u32 %r29, %r26, 4; xor.b32 %r29, %r29, %r27;\n\
         \x20   and.b32 %r43, %r19, 1; shl.b32 %r43, %r43, 3;\n\
         \x20   shl.b32 %r47, %r20, 7; add.u32 %r47, %r47, %r43;\n\
         \x20   shl.b32 %r28, %r28, 4; add.u32 %r28, %r47, %r28; cvt.u64.u32 %rd17, %r28;\n\
         \x20   shl.b32 %r29, %r29, 4; add.u32 %r29, %r47, %r29; cvt.u64.u32 %rd18, %r29;\n\
         \x20   cvt.u64.u32 %rd20, %r20; shl.b64 %rd20, %rd20, 2;\n\
         \x20   shl.b32 %r23, %r19, 3;\n\
         \x20   shl.b32 %r24, %r19, 4;\n\
         \x20   shl.b32 %r29, %r6, 3;\n\
         \n\
         \x20   mov.u64 %rd7, s_dyn;\n\
         \x20   // 1. Load Q[64, 256] UNSCALED -> FP16 into s_q (+0..32768)\n\
         \x20   add.u64 %rd8, %rd7, %rd12;\n\
         \x20   mov.u32 %r26, 0;\n\
         L_QV64_LDQ:\n\
         \x20   shl.b32 %r27, %r26, 4; add.u32 %r27, %r27, %r20;\n\
         \x20   shr.u32 %r28, %r27, 3;\n\
         \x20   sub.u32 %r39, %r28, %r_rem;\n\
         \x20   setp.ge.u32 %p0, %r28, %r_rem; setp.lt.u32 %p1, %r39, %r_w; and.pred %p0, %p0, %p1;\n\
         \x20   @!%p0 bra L_QV64_LDQ_Z;\n\
         \x20   mad.lo.u32 %r28, %r39, %r_b, %r7;\n\
         \x20   and.b32 %r36, %r27, 7; add.u32 %r36, %r29, %r36;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r23;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +   0];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 +  16];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 +     0], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 256];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 272];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 +  8192], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 512];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 528];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 + 16384], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 768];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 784];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 + 24576], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   bra L_QV64_LDQ_NX;\n\
         L_QV64_LDQ_Z:\n\
         \x20   mov.b32 %hb0, 0;\n\
         \x20   st.shared.v4.b32 [%rd8 +     0], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 +  8192], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 + 16384], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 + 24576], {%hb0, %hb0, %hb0, %hb0};\n\
         L_QV64_LDQ_NX:\n\
         \x20   add.u64 %rd8, %rd8, 2048;\n\
         \x20   add.u32 %r26, %r26, 1; setp.lt.u32 %p3, %r26, 4; @%p3 bra L_QV64_LDQ;\n\
         \n\
         \x20   and.b64 %rd_qa0, %rd7, 0x3FFFF; shr.b64 %rd_qa0, %rd_qa0, 4; or.b64 %rd_qa0, %rd_qa0, 0x4000004000010000;\n\
         \x20   add.u64 %rd11, %rd7, 32768; add.u64 %rd_sk, %rd11, %rd12;\n\
         \x20   and.b64 %rd_ka0, %rd11, 0x3FFFF; shr.b64 %rd_ka0, %rd_ka0, 4; or.b64 %rd_ka0, %rd_ka0, 0x4000004000010000;\n\
         \x20   add.u64 %rd11, %rd7, 65536; add.u64 %rd_sv, %rd11, %rd12;\n\
         \x20   and.b64 %rd_va0, %rd11, 0x3FFFF; shr.b64 %rd_va0, %rd_va0, 4; or.b64 %rd_va0, %rd_va0, 0x4000004002000000;\n\
         \x20   add.u64 %rd_cur, %rd7, 98304;\n\
         \x20   add.u64 %rd_nxt, %rd7, 98560;\n\
         \x20   add.u64 %rd_ksc, %rd7, 98816;\n\
         \x20   add.u64 %rd_ksn, %rd7, 99072;\n\
         \x20   add.u64 %rd_vs,  %rd7, 99328;\n\
         \n\
         \x20   shl.b32 %r26, %r6, 8; add.u32 %r26, %r26, %r24; cvt.u64.u32 %rd13, %r26;\n\
         \x20   add.u64 %rd14, %rd2, %rd13;\n\
         \x20   add.u64 %rd15, %rd3, %rd13;\n\
         \x20   shl.b32 %r26, %r6, 2; cvt.u64.u32 %rd13, %r26;\n\
         \x20   add.u64 %rd_gks, %rd_gks, %rd13;\n\
         \x20   add.u64 %rd_gvs, %rd_gvs, %rd13;\n\
         \n\
         \x20   shl.b32 %r26, %r1, 1;\n\
         \x20   mov.u32 %r27, 1; shl.b32 %r_bit0, %r27, %r26; shl.b32 %r_bit1, %r_bit0, 1;\n\
         \x20   setp.eq.u32 %p0, %r1, 0; setp.eq.u32 %p1, %r1, 1; setp.eq.u32 %p2, %r1, 2;\n\
         \x20   selp.u32 %r_tm0, 0x10, 0x70, %p2; selp.u32 %r_tm0, 0x07, %r_tm0, %p1; selp.u32 %r_tm0, 0x01, %r_tm0, %p0;\n\
         \x20   selp.u32 %r_tm1, 0x30, 0x00, %p2; selp.u32 %r_tm1, 0x00, %r_tm1, %p1; selp.u32 %r_tm1, 0x03, %r_tm1, %p0;\n\
         \x20   sub.u32 %r37, %r26, %r_rem;\n\
         \x20   setp.ge.u32 %p_s0, %r26, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s0, %p_s0, %p0;\n\
         \x20   selp.u32 %r37, %r37, 0, %p_s0;\n\
         \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
         \x20   add.u32 %r36, %r29, %r3;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd_o0, %rd23, %rd10; add.u64 %rd_g0, %rd1, %rd9;\n\
         \x20   add.u32 %r39, %r26, 1; sub.u32 %r37, %r39, %r_rem;\n\
         \x20   setp.ge.u32 %p_s1, %r39, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s1, %p_s1, %p0;\n\
         \x20   selp.u32 %r37, %r37, 0, %p_s1;\n\
         \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd_o1, %rd23, %rd10; add.u64 %rd_g1, %rd1, %rd9;\n\
         \n\
         \x20   mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA;\n\
         \x20   mov.f32 %fl0, 0.0;        mov.f32 %fl1, 0.0;\n",
    );
    for g in 0..32usize {
        let a = g * 4;
        let _ = writeln!(
            s,
            "    mov.f32 %fo{a}, 0.0; mov.f32 %fo{}, 0.0; mov.f32 %fo{}, 0.0; mov.f32 %fo{}, 0.0;",
            a + 1,
            a + 2,
            a + 3
        );
    }

    // 2. Warp-0 sorted merge init + Step 0
    s.push_str(
        "    // 2. Warp-0 sorted merge over active verify q_slots [rem .. rem + width - 1]\n\
         \x20   @!%p12 bra L_QV64_M0_DONE;\n\
         \x20   mov.u32 %r_ptr, 0; mov.u32 %r_nsel, 0; mov.u32 %r_val, 0xFFFFFFFF;\n\
         \x20   setp.ge.u32 %p0, %r2, %r_rem; setp.lt.u32 %p1, %r2, %r_tw; and.pred %p_act, %p0, %p1;\n\
         \x20   @!%p_act bra L_QV64_M0_INIT_OK;\n\
         \x20   add.u32 %r30, %r13, %r2; add.u32 %r30, %r30, 1; shr.u32 %r30, %r30, 2;\n\
         \x20   min.u32 %r_nsel, %r30, %r12; setp.gt.u32 %p_sp, %r30, %r12;\n\
         \x20   sub.u32 %r31, %r2, %r_rem; mad.lo.u32 %r31, %r31, %r_b, %r7;\n\
         \x20   mul.wide.u32 %rd_tk, %r31, %r12; shl.b64 %rd_tk, %rd_tk, 2; add.u64 %rd_tk, %rd22, %rd_tk;\n\
         \x20   setp.gt.u32 %p1, %r_nsel, 0;\n\
         \x20   @!%p1 bra L_QV64_M0_INIT_OK;\n\
         \x20   mov.u32 %r_val, 0;\n\
         \x20   @%p_sp ld.global.u32 %r_val, [%rd_tk];\n\
         L_QV64_M0_INIT_OK:\n",
    );
    emit_merge16(&mut s, "M0", "%rd_cur");
    s.push_str(
        "L_QV64_M0_DONE:\n\
         \x20   bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   shr.u32 %r40, %r20, 2;\n\
         \x20   and.b32 %r41, %r20, 3;\n\
         \x20   ld.shared.u32 %r_cnt, [%rd_cur + 128];\n\
         \x20   setp.eq.u32 %p0, %r_cnt, 0;\n\
         \x20   @%p0 bra L_QV64_TAIL;\n",
    );

    // Issue Step 0 K[0]+ks[0] (Group 0) and V[0]+vs[0] (Group 1)
    emit_load_k_fp8(&mut s, "P0", "%rd_cur", "%r_cnt", "%rd_ksc");
    emit_load_v_fp8(&mut s, "%r_cnt");

    // 3. Main loop: queue on entry is [K[t], V[t]]
    s.push_str(
        "L_QV64_LOOP:\n\
         \x20   cp.async.wait_group 1;\n\
         \x20   bar.sync 0;\n",
    );
    emit_dequant_fp8_to_f16(&mut s, 32768, true);
    s.push_str(
        "    bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   // 3a. 16x m64n64k16.f32.f16.f16 QK WGMMA (S = Q_f16 @ K_f16^T)\n\
         \x20   wgmma.fence.sync.aligned;\n",
    );
    for kt in 0..4u32 {
        for kk in 0..4u32 {
            let off = kt * 512 + kk * 2;
            let acc = if off == 0 { 0 } else { 1 };
            if off == 0 {
                let _ = writeln!(
                    s,
                    "    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{fs_32}}}, %rd_qa0, %rd_ka0, {acc}, 1, 1, 0, 0;"
                );
            } else {
                let _ = writeln!(
                    s,
                    "    add.u64 %rd_ta2, %rd_qa0, {off}; add.u64 %rd_tb2, %rd_ka0, {off};\n\
                     \x20   wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{fs_32}}}, %rd_ta2, %rd_tb2, {acc}, 1, 1, 0, 0;"
                );
            }
        }
    }
    s.push_str(
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   // 3b. Overlapped with QK WGMMA: Warp 0 merges next 16 blocks into meta_nxt\n\
         \x20   @!%p12 bra L_QV64_MN_DONE;\n",
    );
    emit_merge16(&mut s, "MN", "%rd_nxt");
    s.push_str(
        "L_QV64_MN_DONE:\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   bar.sync 0;\n\
         \x20   // 3c. s_k is FREE: issue K[t+1]+ks[t+1] -> (s_k, rd_ksn)\n\
         \x20   ld.shared.u32 %r_ncnt, [%rd_nxt + 128];\n\
         \x20   setp.gt.u32 %p_hasn, %r_ncnt, 0;\n\
         \x20   @!%p_hasn bra L_QV64_SOFTMAX;\n",
    );
    emit_load_k_fp8(&mut s, "NX", "%rd_nxt", "%r_ncnt", "%rd_ksn");

    // 3d. Scale S by ks[t] * (0.0625 * log2(e)), mask by meta_cur, 64-key online softmax + O rescale
    s.push_str(
        "L_QV64_SOFTMAX:\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_ksc, %rd9;\n",
    );
    for g in 0..8usize {
        let off = g * 32;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd9 + {off}]; mul.rn.f32 %fx0, %fx0, 0f3DB8AA3B; mul.rn.f32 %fx1, %fx1, 0f3DB8AA3B;\n\
             \x20   mul.rn.f32 %fs{a}, %fs{a}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1; mul.rn.f32 %fs{}, %fs{}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1;",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        "    mov.f32 %fx7, 0fF149F2CA;\n\
         \x20   cvt.u64.u32 %rd9, %r15; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_cur, %rd9; add.u64 %rd9, %rd9, 64;\n",
    );
    for g in 0..8usize {
        let off = g * 8;
        let q0 = g * 2;
        let q1 = q0 + 1;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    ld.shared.u32 %r47, [%rd9 + {off}];\n\
             \x20   and.b32 %r46, %r47, %r_bit0; setp.ne.u32 %pq{q0}, %r46, 0; selp.f32 %fs{a}, %fs{a}, %fx7, %pq{q0}; selp.f32 %fs{}, %fs{}, %fx7, %pq{q0};\n\
             \x20   and.b32 %r46, %r47, %r_bit1; setp.ne.u32 %pq{q1}, %r46, 0; selp.f32 %fs{}, %fs{}, %fx7, %pq{q1}; selp.f32 %fs{}, %fs{}, %fx7, %pq{q1};",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        "    max.f32 %fx0, %fs0, %fs1;   max.f32 %fx1, %fs4, %fs5;   max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs8, %fs9;   max.f32 %fx2, %fs12, %fs13; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs16, %fs17; max.f32 %fx2, %fs20, %fs21; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs24, %fs25; max.f32 %fx2, %fs28, %fs29; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx4, %fm0, %fx2; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
         \x20   max.f32 %fx0, %fs2, %fs3;   max.f32 %fx1, %fs6, %fs7;   max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs10, %fs11; max.f32 %fx2, %fs14, %fs15; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs18, %fs19; max.f32 %fx2, %fs22, %fs23; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs26, %fs27; max.f32 %fx2, %fs30, %fs31; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx5, %fm1, %fx3; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n",
    );
    for g in 0..8usize {
        let q0 = g * 2;
        let q1 = q0 + 1;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    sub.rn.f32 %fs{a}, %fs{a}, %fm0; ex2.approx.f32 %fs{a}, %fs{a}; selp.f32 %fs{a}, %fs{a}, 0.0, %pq{q0}; selp.f32 %fs{a}, 0.0, %fs{a}, %p4;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm0; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q0}; selp.f32 %fs{}, 0.0, %fs{}, %p4;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm1; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q1}; selp.f32 %fs{}, 0.0, %fs{}, %p5;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm1; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q1}; selp.f32 %fs{}, 0.0, %fs{}, %p5;",
            a+1, a+1, a+1, a+1, a+1, a+1, a+1, a+1,
            a+2, a+2, a+2, a+2, a+2, a+2, a+2, a+2,
            a+3, a+3, a+3, a+3, a+3, a+3, a+3, a+3
        );
    }
    s.push_str(
        "    add.rn.f32 %fx0, %fs0, %fs1;   add.rn.f32 %fx1, %fs4, %fs5;   add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs8, %fs9;   add.rn.f32 %fx2, %fs12, %fs13; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs16, %fs17; add.rn.f32 %fx2, %fs20, %fs21; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs24, %fs25; add.rn.f32 %fx2, %fs28, %fs29; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
         \x20   add.rn.f32 %fx0, %fs2, %fs3;   add.rn.f32 %fx1, %fs6, %fs7;   add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs10, %fs11; add.rn.f32 %fx2, %fs14, %fs15; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs18, %fs19; add.rn.f32 %fx2, %fs22, %fs23; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs26, %fs27; add.rn.f32 %fx2, %fs30, %fs31; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n",
    );
    emit_o_rescale(&mut s, "M");

    // 3e. Wait V[t] + vs[t] -> scale P by vs[t] * 64.0 into %pa0..%pa15 -> dequant V[t] -> 4x m64n256k16 PV WGMMA
    s.push_str(
        "    @%p_hasn cp.async.wait_group 1;\n\
         \x20   @!%p_hasn cp.async.wait_group 0;\n\
         \x20   bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_vs, %rd9;\n",
    );
    for g in 0..8usize {
        let off = g * 32;
        let a = g * 4;
        let p0 = g * 2;
        let p1 = p0 + 1;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd9 + {off}]; mul.rn.f32 %fx0, %fx0, 0f42800000; mul.rn.f32 %fx1, %fx1, 0f42800000;\n\
             \x20   mul.rn.f32 %fs{a}, %fs{a}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1; mul.rn.f32 %fs{}, %fs{}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1;\n\
             \x20   cvt.rn.f16x2.f32 %pa{p0}, %fs{}, %fs{a}; cvt.rn.f16x2.f32 %pa{p1}, %fs{}, %fs{};",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3,
            a + 1, a + 3, a + 2
        );
    }
    emit_dequant_fp8_to_f16(&mut s, 65536, true);
    s.push_str(
        "    bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   wgmma.fence.sync.aligned;\n",
    );
    let _ = writeln!(
        s,
        "    wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_va0, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_va0, 128;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa4,%pa5,%pa6,%pa7}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_va0, 256;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa8,%pa9,%pa10,%pa11}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_va0, 384;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa12,%pa13,%pa14,%pa15}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   bar.sync 0;\n\
         \x20   @!%p_hasn bra L_QV64_TAIL;"
    );

    // 3f. s_v is FREE: issue V[t+1]+vs[t+1] -> (s_v, rd_vs) and swap meta + ksc buffers
    emit_load_v_fp8(&mut s, "%r_ncnt");
    s.push_str(
        "    mov.u64 %rd9, %rd_cur; mov.u64 %rd_cur, %rd_nxt; mov.u64 %rd_nxt, %rd9;\n\
         \x20   mov.u64 %rd9, %rd_ksc; mov.u64 %rd_ksc, %rd_ksn; mov.u64 %rd_ksn, %rd9;\n\
         \x20   mov.u32 %r_cnt, %r_ncnt;\n\
         \x20   bra L_QV64_LOOP;\n\
         \n\
         \x20   // 4. Final causal tail [tail_base .. tail_base + rem + width - 1]\n\
         L_QV64_TAIL:\n\
         \x20   setp.lt.u32 %p0, %r20, %r_tw; selp.u32 %r_sz, 16, 0, %p0; selp.u32 %r_szs, 4, 0, %p0;\n\
         \x20   mov.u64 %rd10, %rd14; mov.u64 %rd11, %rd15; mov.u64 %rd24, %rd_gks; mov.u64 %rd25, %rd_gvs;\n\
         \x20   @!%p0 bra L_QV64_T_CP;\n\
         \x20   add.u32 %r42, %r13, %r20;\n\
         \x20   @!%p10 bra L_QV64_T_CT;\n\
         \x20   shr.u32 %r43, %r42, 6; and.b32 %r44, %r42, 63;\n\
         \x20   cvt.u64.u32 %rd9, %r43; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_bt, %rd9; ld.global.u32 %r43, [%rd9];\n\
         \x20   shl.b32 %r43, %r43, 6; add.u32 %r42, %r43, %r44;\n\
         L_QV64_T_CT:\n\
         \x20   cvt.u64.u32 %rd9, %r42; shl.b64 %rd9, %rd9, 9; add.u64 %rd10, %rd14, %rd9; add.u64 %rd11, %rd15, %rd9;\n\
         \x20   @%p13 cvt.u64.u32 %rd9, %r42; @%p13 shl.b64 %rd9, %rd9, 3; @%p13 add.u64 %rd24, %rd_gks, %rd9; @%p13 add.u64 %rd25, %rd_gvs, %rd9;\n\
         L_QV64_T_CP:\n\
         \x20   cp.async.cg.shared.global [%rd_sk +    0], [%rd10 +   0], 16, %r_sz;\n\
         \x20   cp.async.cg.shared.global [%rd_sk + 8192], [%rd10 + 128], 16, %r_sz;\n\
         \x20   @%p13 add.u64 %rd9, %rd_ksc, %rd20; @%p13 cp.async.ca.shared.global [%rd9], [%rd24], 4, %r_szs;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.cg.shared.global [%rd_sv +    0], [%rd11 +   0], 16, %r_sz;\n\
         \x20   cp.async.cg.shared.global [%rd_sv + 8192], [%rd11 + 128], 16, %r_sz;\n\
         \x20   @%p13 add.u64 %rd9, %rd_vs, %rd20; @%p13 cp.async.ca.shared.global [%rd9], [%rd25], 4, %r_szs;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 1; bar.sync 0;\n",
    );
    emit_dequant_fp8_to_f16(&mut s, 32768, false);
    // Zero rows 16..31 of s_k (4 tiles) so m64n32k16 never touches uninitialized SMEM on pos0 < 4!
    s.push_str(
        "    mov.b32 %tb0, 0;\n\
         \x20   st.shared.v4.b32 [%rd13 +  2048], {%tb0, %tb0, %tb0, %tb0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 10240], {%tb0, %tb0, %tb0, %tb0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 18432], {%tb0, %tb0, %tb0, %tb0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 26624], {%tb0, %tb0, %tb0, %tb0};\n\
         \x20   bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   wgmma.fence.sync.aligned;\n",
    );
    for kt in 0..4u32 {
        for kk in 0..4u32 {
            let off = kt * 512 + kk * 2;
            let acc = if off == 0 { 0 } else { 1 };
            if off == 0 {
                let _ = writeln!(
                    s,
                    "    wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{fs_16}}}, %rd_qa0, %rd_ka0, {acc}, 1, 1, 0, 0;"
                );
            } else {
                let _ = writeln!(
                    s,
                    "    add.u64 %rd_ta2, %rd_qa0, {off}; add.u64 %rd_tb2, %rd_ka0, {off};\n\
                     \x20   wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{fs_16}}}, %rd_ta2, %rd_tb2, {acc}, 1, 1, 0, 0;"
                );
            }
        }
    }
    s.push_str(
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_ksc, %rd9;\n\
         \x20   ld.shared.v2.f32 {%fx0, %fx1}, [%rd9 + 0]; mul.rn.f32 %fx0, %fx0, 0f3DB8AA3B; mul.rn.f32 %fx1, %fx1, 0f3DB8AA3B;\n\
         \x20   mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx1; mul.rn.f32 %fs2, %fs2, %fx0; mul.rn.f32 %fs3, %fs3, %fx1;\n\
         \x20   mov.f32 %fx7, 0fF149F2CA;\n\
         \x20   shr.u32 %r46, %r_tm0, %r14;\n\
         \x20   and.b32 %r47, %r46, 1; setp.ne.u32 %pq0, %r47, 0; selp.f32 %fs0, %fs0, %fx7, %pq0;\n\
         \x20   and.b32 %r47, %r46, 2; setp.ne.u32 %pq1, %r47, 0; selp.f32 %fs1, %fs1, %fx7, %pq1;\n\
         \x20   shr.u32 %r46, %r_tm1, %r14;\n\
         \x20   and.b32 %r47, %r46, 1; setp.ne.u32 %pq2, %r47, 0; selp.f32 %fs2, %fs2, %fx7, %pq2;\n\
         \x20   and.b32 %r47, %r46, 2; setp.ne.u32 %pq3, %r47, 0; selp.f32 %fs3, %fs3, %fx7, %pq3;\n\
         \x20   max.f32 %fx0, %fs0, %fs1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx4, %fm0, %fx2; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
         \x20   max.f32 %fx0, %fs2, %fs3;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx5, %fm1, %fx3; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n\
         \x20   sub.rn.f32 %fs0, %fs0, %fm0; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0.0, %pq0; selp.f32 %fs0, 0.0, %fs0, %p4;\n\
         \x20   sub.rn.f32 %fs1, %fs1, %fm0; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0.0, %pq1; selp.f32 %fs1, 0.0, %fs1, %p4;\n\
         \x20   sub.rn.f32 %fs2, %fs2, %fm1; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0.0, %pq2; selp.f32 %fs2, 0.0, %fs2, %p5;\n\
         \x20   sub.rn.f32 %fs3, %fs3, %fm1; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0.0, %pq3; selp.f32 %fs3, 0.0, %fs3, %p5;\n\
         \x20   add.rn.f32 %fx0, %fs0, %fs1; shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
         \x20   add.rn.f32 %fx0, %fs2, %fs3; shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n",
    );
    emit_o_rescale(&mut s, "T");
    s.push_str(
        "    cp.async.wait_group 0; bar.sync 0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_vs, %rd9;\n\
         \x20   ld.shared.v2.f32 {%fx0, %fx1}, [%rd9 + 0]; mul.rn.f32 %fx0, %fx0, 0f42800000; mul.rn.f32 %fx1, %fx1, 0f42800000;\n\
         \x20   mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx1; mul.rn.f32 %fs2, %fs2, %fx0; mul.rn.f32 %fs3, %fs3, %fx1;\n\
         \x20   cvt.rn.f16x2.f32 %pa0, %fs1, %fs0; cvt.rn.f16x2.f32 %pa1, %fs3, %fs2; mov.b32 %pa2, 0; mov.b32 %pa3, 0;\n",
    );
    emit_dequant_fp8_to_f16(&mut s, 65536, false);
    let _ = writeln!(
        s,
        "    bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   wgmma.fence.sync.aligned;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_va0, 1, 1, 1, 1;\n\
         \x20   wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   griddepcontrol.launch_dependents;\n\
         \x20   rcp.approx.f32 %fx0, %fl0; rcp.approx.f32 %fx1, %fl1; mul.rn.f32 %fx0, %fx0, 0f3C800000; mul.rn.f32 %fx1, %fx1, 0f3C800000;\n\
         \x20   @!%p11 bra L_QV64_PLAIN;"
    );
    for i in 0..32usize {
        let g_off = i * 32;
        let o_off = i * 16;
        let a = i * 4;
        let _ = writeln!(
            s,
            "    @%p_s0 ld.global.v2.f32 {{%fx2, %fx3}}, [%rd_g0 + {g_off}]; mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fo{a}, %fo{a}, %fx0; mul.rn.f32 %fo{a}, %fo{a}, %fx2; mul.rn.f32 %fo{}, %fo{}, %fx0; mul.rn.f32 %fo{}, %fo{}, %fx3; cvt.rn.bf16x2.f32 %tb0, %fo{}, %fo{a}; @%p_s0 st.global.b32 [%rd_o0 + {o_off}], %tb0;\n\
             \x20   @%p_s1 ld.global.v2.f32 {{%fx2, %fx3}}, [%rd_g1 + {g_off}]; mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx2; mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx3; cvt.rn.bf16x2.f32 %tb1, %fo{}, %fo{}; @%p_s1 st.global.b32 [%rd_o1 + {o_off}], %tb1;",
            a+1, a+1, a+1, a+1, a+1,
            a+2, a+2, a+2, a+2, a+3, a+3, a+3, a+3, a+3, a+2
        );
    }
    s.push_str("    ret;\nL_QV64_PLAIN:\n");
    for i in 0..32usize {
        let o_off = i * 16;
        let a = i * 4;
        let _ = writeln!(
            s,
            "    mul.rn.f32 %fo{a}, %fo{a}, %fx0; mul.rn.f32 %fo{}, %fo{}, %fx0; cvt.rn.bf16x2.f32 %tb0, %fo{}, %fo{a}; @%p_s0 st.global.b32 [%rd_o0 + {o_off}], %tb0;\n\
             \x20   mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx1; cvt.rn.bf16x2.f32 %tb1, %fo{}, %fo{}; @%p_s1 st.global.b32 [%rd_o1 + {o_off}], %tb1;",
            a+1, a+1, a+1,
            a+2, a+2, a+3, a+3, a+3, a+2
        );
    }
    s.push_str("    ret;\n}\n");
    s
}

fn build_ent_qsa_verify_bq4_2wg_f16_fp8kv_ptx() -> String {
    let mut s = String::with_capacity(64 * 1024);

    // In-place 0-bank-conflict FP8->FP16 dequant in Producer WG1 (uses bar.sync 1, 128; %hb<16>, %pa<4>).
    let emit_prod_dequant = |dst: &mut String, base_reg: &str, full_64: bool| {
        let _ = writeln!(
            dst,
            "    add.u64 %rd26, {base_reg}, %rd17; add.u64 %rd27, {base_reg}, %rd18; add.u64 %rd13, {base_reg}, %rd12;"
        );
        let slices: &[u32] = if full_64 { &[0, 2048, 4096, 6144] } else { &[0] };
        for &sl in slices {
            let src_h1 = 8192 + sl;
            let dst_t2 = 16384 + sl;
            let dst_t3 = 24576 + sl;
            let _ = writeln!(
                dst,
                "    ld.shared.v2.b32 {{%hb0, %hb1}}, [%rd26 + {src_h1}];\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb0; cvt.rn.f16x2.e4m3x2 %pa0, %he0; cvt.rn.f16x2.e4m3x2 %pa1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb1; cvt.rn.f16x2.e4m3x2 %pa2, %he0; cvt.rn.f16x2.e4m3x2 %pa3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t2}], {{%pa0, %pa1, %pa2, %pa3}};\n\
                 \x20   ld.shared.v2.b32 {{%hb0, %hb1}}, [%rd27 + {src_h1}];\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb0; cvt.rn.f16x2.e4m3x2 %pa0, %he0; cvt.rn.f16x2.e4m3x2 %pa1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb1; cvt.rn.f16x2.e4m3x2 %pa2, %he0; cvt.rn.f16x2.e4m3x2 %pa3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t3}], {{%pa0, %pa1, %pa2, %pa3}};"
            );
        }
        for (idx, &sl) in slices.iter().enumerate() {
            let r0 = idx * 4;
            let r1 = r0 + 1;
            let r2 = r0 + 2;
            let r3 = r0 + 3;
            let _ = writeln!(
                dst,
                "    ld.shared.v2.b32 {{%hb{r0}, %hb{r1}}}, [%rd26 + {sl}];\n\
                 \x20   ld.shared.v2.b32 {{%hb{r2}, %hb{r3}}}, [%rd27 + {sl}];"
            );
        }
        dst.push_str("    bar.sync 1, 128;\n");
        for (idx, &sl) in slices.iter().enumerate() {
            let r0 = idx * 4;
            let r1 = r0 + 1;
            let r2 = r0 + 2;
            let r3 = r0 + 3;
            let dst_t1 = 8192 + sl;
            let _ = writeln!(
                dst,
                "    mov.b32 {{%he0, %he1}}, %hb{r0}; cvt.rn.f16x2.e4m3x2 %pa0, %he0; cvt.rn.f16x2.e4m3x2 %pa1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r1}; cvt.rn.f16x2.e4m3x2 %pa2, %he0; cvt.rn.f16x2.e4m3x2 %pa3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {sl}], {{%pa0, %pa1, %pa2, %pa3}};\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r2}; cvt.rn.f16x2.e4m3x2 %pa0, %he0; cvt.rn.f16x2.e4m3x2 %pa1, %he1;\n\
                 \x20   mov.b32 {{%he0, %he1}}, %hb{r3}; cvt.rn.f16x2.e4m3x2 %pa2, %he0; cvt.rn.f16x2.e4m3x2 %pa3, %he1;\n\
                 \x20   st.shared.v4.b32 [%rd13 + {dst_t1}], {{%pa0, %pa1, %pa2, %pa3}};"
            );
        }
    };

    let emit_o_rescale = |dst: &mut String, tag: &str| {
        let _ = writeln!(dst, "    setp.eq.f32 %p0, %fx4, 1.0; vote.sync.all.pred %p0, %p0, 0xffffffff; @%p0 bra L_Q2W_{tag}_SK0;");
        for g in 0..16usize {
            let a = g * 8;
            let _ = writeln!(
                dst,
                "    mul.rn.f32 %fo{a}, %fo{a}, %fx4; mul.rn.f32 %fo{}, %fo{}, %fx4; mul.rn.f32 %fo{}, %fo{}, %fx4; mul.rn.f32 %fo{}, %fo{}, %fx4;",
                a + 1, a + 1, a + 4, a + 4, a + 5, a + 5
            );
        }
        let _ = writeln!(dst, "L_Q2W_{tag}_SK0:\n    setp.eq.f32 %p1, %fx5, 1.0; vote.sync.all.pred %p1, %p1, 0xffffffff; @%p1 bra L_Q2W_{tag}_SK1;");
        for g in 0..16usize {
            let a = g * 8 + 2;
            let _ = writeln!(
                dst,
                "    mul.rn.f32 %fo{a}, %fo{a}, %fx5; mul.rn.f32 %fo{}, %fo{}, %fx5; mul.rn.f32 %fo{}, %fo{}, %fx5; mul.rn.f32 %fo{}, %fo{}, %fx5;",
                a + 1, a + 1, a + 4, a + 4, a + 5, a + 5
            );
        }
        let _ = writeln!(dst, "L_Q2W_{tag}_SK1:");
    };

    let fo_all: String = (0..128usize).map(|i| format!("%fo{i}")).collect::<Vec<_>>().join(",");
    let fs_32: String = (0..32usize).map(|i| format!("%fs{i}")).collect::<Vec<_>>().join(",");
    let fs_16: String = (0..16usize).map(|i| format!("%fs{i}")).collect::<Vec<_>>().join(",");

    s.push_str(
        ".visible .entry ent_wgmma_qsa_gqa_verify_bq4_2wg_f16_fp8kv(\n\
         \x20   .param .u64 p_q,\n\
         \x20   .param .u64 p_gate,\n\
         \x20   .param .u64 p_k_cache_fp8,\n\
         \x20   .param .u64 p_v_cache_fp8,\n\
         \x20   .param .u64 p_k_scale,\n\
         \x20   .param .u64 p_v_scale,\n\
         \x20   .param .u64 p_block_tables,\n\
         \x20   .param .u64 p_slot_ids,\n\
         \x20   .param .u64 p_pos_arr,\n\
         \x20   .param .u64 p_union,\n\
         \x20   .param .u64 p_union_cnt,\n\
         \x20   .param .u64 p_out_bf16,\n\
         \x20   .param .u32 p_row_off,\n\
         \x20   .param .u32 p_max_blocks,\n\
         \x20   .param .u32 p_max_union\n\
         )\n\
         .maxntid 256, 1, 1\n\
         {\n\
         \x20   .reg .pred %p<16>, %pq<16>, %p_wg1, %p_s0, %p_s1;\n\
         \x20   .reg .b16  %he<2>;\n\
         \x20   .reg .u32  %r<50>, %r_tm0, %r_tm1, %r_b, %r_w, %r_rem, %r_tw;\n\
         \x20   .reg .u64  %rd<30>, %rd_qa0, %rd_ka0, %rd_va0, %rd_va1, %rd_ta2, %rd_tb2;\n\
         \x20   .reg .u64  %rd_o0, %rd_o1, %rd_g0, %rd_g1, %rd_bt, %rd_un;\n\
         \x20   .reg .u64  %rd_gks, %rd_gvs, %rd_ks0, %rd_vs0, %rd_mk0, %rd_mb;\n\
         \x20   .reg .f32  %fo<128>, %fs<32>, %fx<8>, %fm0, %fm1, %fl0, %fl1;\n\
         \x20   .reg .b32  %pa<16>, %hb<16>;\n\
         \n\
         \x20   ld.param.u64 %rd0,    [p_q];\n\
         \x20   ld.param.u64 %rd1,    [p_gate];\n\
         \x20   ld.param.u64 %rd2,    [p_k_cache_fp8];\n\
         \x20   ld.param.u64 %rd3,    [p_v_cache_fp8];\n\
         \x20   ld.param.u64 %rd_gks, [p_k_scale];\n\
         \x20   ld.param.u64 %rd_gvs, [p_v_scale];\n\
         \x20   ld.param.u64 %rd4,    [p_block_tables];\n\
         \x20   ld.param.u64 %rd5,    [p_slot_ids];\n\
         \x20   ld.param.u64 %rd6,    [p_pos_arr];\n\
         \x20   ld.param.u64 %rd_un,  [p_union];\n\
         \x20   ld.param.u64 %rd22,   [p_union_cnt];\n\
         \x20   ld.param.u64 %rd23,   [p_out_bf16];\n\
         \x20   ld.param.u32 %r10,    [p_row_off];\n\
         \x20   ld.param.u32 %r11,    [p_max_blocks];\n\
         \x20   ld.param.u32 %r12,    [p_max_union];\n\
         \n\
         \x20   setp.ne.u64 %p10, %rd4, 0;\n\
         \x20   setp.ne.u64 %p11, %rd1, 0;\n\
         \x20   and.b32 %r_b, %r10, 0xFFFF;\n\
         \x20   shr.u32 %r_w, %r10, 16;\n\
         \n\
         \x20   mov.u32 %r0, %tid.x;\n\
         \x20   setp.ge.u32 %p_wg1, %r0, 128;\n\
         \x20   mov.u32 %r7, %ctaid.x;\n\
         \x20   mov.u32 %r6, %ctaid.y;\n\
         \x20   shl.b32 %r29, %r6, 3;\n\
         \n\
         \x20   // Dynamic SMEM (132,352 B):\n\
         \x20   //   s_q:    +0..32768        (32 KiB FP16)\n\
         \x20   //   s_k:    +32768..65536    (32 KiB FP16, single-buffered)\n\
         \x20   //   s_v[0]: +65536..98304    (32 KiB FP16)\n\
         \x20   //   s_v[1]: +98304..131072   (32 KiB FP16)\n\
         \x20   //   s_ks:   +131072..131584  (2 x 64 f32)\n\
         \x20   //   s_vs:   +131584..132096  (2 x 64 f32)\n\
         \x20   //   s_mk:   +132096..132224  (2 x 16 u32)\n\
         \x20   //   s_mbar: +132224..132280  (7 mbarriers, all count=128)\n\
         \x20   mov.u64 %rd7, s_dyn;\n\
         \x20   add.u64 %rd_ks0, %rd7, 131072;\n\
         \x20   add.u64 %rd_vs0, %rd7, 131584;\n\
         \x20   add.u64 %rd_mk0, %rd7, 132096;\n\
         \x20   add.u64 %rd_mb,  %rd7, 132224;\n\
         \n\
         \x20   setp.eq.u32 %p0, %r0, 0;\n\
         \x20   @!%p0 bra L_Q2W_MB_DONE;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb +  0], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb +  8], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb + 16], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb + 24], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb + 32], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb + 40], 128;\n\
         \x20   mbarrier.init.shared::cta.b64 [%rd_mb + 48], 128;\n\
         L_Q2W_MB_DONE:\n\
         \x20   griddepcontrol.wait;\n\
         \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd6, %rd9;\n\
         \x20   ld.global.u32 %r9, [%rd9];\n\
         \x20   and.b32 %r_rem, %r9, 3;\n\
         \x20   and.b32 %r13, %r9, 0xFFFFFFFC;\n\
         \x20   add.u32 %r_tw, %r_rem, %r_w;\n\
         \n\
         \x20   mov.u64 %rd_bt, 0;\n\
         \x20   @!%p10 bra L_Q2W_BT_OK;\n\
         \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;\n\
         \x20   ld.global.u32 %r16, [%rd9];\n\
         \x20   mul.lo.u32 %r16, %r16, %r11;\n\
         \x20   cvt.u64.u32 %rd_bt, %r16; shl.b64 %rd_bt, %rd_bt, 2; add.u64 %rd_bt, %rd4, %rd_bt;\n\
         L_Q2W_BT_OK:\n\
         \x20   cvt.u64.u32 %rd9, %r7; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd22, %rd9;\n\
         \x20   ld.global.u32 %r25, [%rd9];\n\
         \x20   add.u32 %r24, %r25, 15; shr.u32 %r24, %r24, 4;\n\
         \x20   mul.wide.u32 %rd9, %r7, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd_un, %rd_un, %rd9;\n\
         \n\
         \x20   // Cooperative Q[64, 256] load across all 256 threads (2 iters x 32 rows) -> FP16 into s_q\n\
         \x20   and.b32 %r19, %r0, 7;\n\
         \x20   shr.u32 %r20, %r0, 3;\n\
         \x20   and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;\n\
         \x20   shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd8, %r22; add.u64 %rd8, %rd7, %rd8;\n\
         \x20   shl.b32 %r23, %r19, 3;\n\
         \x20   mov.u32 %r26, 0;\n\
         L_Q2W_LDQ:\n\
         \x20   shl.b32 %r27, %r26, 5; add.u32 %r27, %r27, %r20;\n\
         \x20   shr.u32 %r28, %r27, 3;\n\
         \x20   sub.u32 %r39, %r28, %r_rem;\n\
         \x20   setp.ge.u32 %p0, %r28, %r_rem; setp.lt.u32 %p1, %r39, %r_w; and.pred %p0, %p0, %p1;\n\
         \x20   @!%p0 bra L_Q2W_LDQ_Z;\n\
         \x20   mad.lo.u32 %r28, %r39, %r_b, %r7;\n\
         \x20   and.b32 %r36, %r27, 7; add.u32 %r36, %r29, %r36;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r23;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +   0];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 +  16];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 +     0], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 256];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 272];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 +  8192], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 512];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 528];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 + 16384], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 + 768];\n\
         \x20   ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 784];\n\
         \x20   cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; cvt.rn.f16x2.f32 %hb2, %fx5, %fx4; cvt.rn.f16x2.f32 %hb3, %fx7, %fx6;\n\
         \x20   st.shared.v4.b32 [%rd8 + 24576], {%hb0, %hb1, %hb2, %hb3};\n\
         \x20   bra L_Q2W_LDQ_NX;\n\
         L_Q2W_LDQ_Z:\n\
         \x20   mov.b32 %hb0, 0;\n\
         \x20   st.shared.v4.b32 [%rd8 +     0], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 +  8192], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 + 16384], {%hb0, %hb0, %hb0, %hb0};\n\
         \x20   st.shared.v4.b32 [%rd8 + 24576], {%hb0, %hb0, %hb0, %hb0};\n\
         L_Q2W_LDQ_NX:\n\
         \x20   add.u64 %rd8, %rd8, 4096;\n\
         \x20   add.u32 %r26, %r26, 1; setp.lt.u32 %p3, %r26, 2; @%p3 bra L_Q2W_LDQ;\n\
         \n\
         \x20   bar.sync 0;\n\
         \x20   fence.proxy.async.shared::cta;\n\
         \x20   @%p_wg1 bra L_Q2W_PROD;\n\
         \n\
         \x20   // ==================== CONSUMER WG0 (tid 0..127) ====================\n\
         \x20   setmaxnreg.inc.sync.aligned.u32 240;\n\
         \x20   shr.u32 %r1, %r0, 5;\n\
         \x20   and.b32 %r2, %r0, 31;\n\
         \x20   shr.u32 %r3, %r2, 2;\n\
         \x20   and.b32 %r4, %r2, 3;\n\
         \x20   shl.b32 %r14, %r4, 1;\n\
         \x20   shr.u32 %r15, %r14, 2;\n\
         \n\
         \x20   and.b64 %rd_qa0, %rd7, 0x3FFFF; shr.b64 %rd_qa0, %rd_qa0, 4; or.b64 %rd_qa0, %rd_qa0, 0x4000004000010000;\n\
         \x20   add.u64 %rd11, %rd7, 32768;\n\
         \x20   and.b64 %rd_ka0, %rd11, 0x3FFFF; shr.b64 %rd_ka0, %rd_ka0, 4; or.b64 %rd_ka0, %rd_ka0, 0x4000004000010000;\n\
         \x20   add.u64 %rd11, %rd7, 65536;\n\
         \x20   and.b64 %rd_va0, %rd11, 0x3FFFF; shr.b64 %rd_va0, %rd_va0, 4; or.b64 %rd_va0, %rd_va0, 0x4000004002000000;\n\
         \x20   add.u64 %rd11, %rd7, 98304;\n\
         \x20   and.b64 %rd_va1, %rd11, 0x3FFFF; shr.b64 %rd_va1, %rd_va1, 4; or.b64 %rd_va1, %rd_va1, 0x4000004002000000;\n\
         \n\
         \x20   shl.b32 %r26, %r1, 1;\n\
         \x20   mov.u32 %r27, 1; shl.b32 %r40, %r27, %r26; shl.b32 %r41, %r40, 1;\n\
         \x20   setp.eq.u32 %p0, %r1, 0; setp.eq.u32 %p1, %r1, 1; setp.eq.u32 %p2, %r1, 2;\n\
         \x20   selp.u32 %r_tm0, 0x10, 0x70, %p2; selp.u32 %r_tm0, 0x07, %r_tm0, %p1; selp.u32 %r_tm0, 0x01, %r_tm0, %p0;\n\
         \x20   selp.u32 %r_tm1, 0x30, 0x00, %p2; selp.u32 %r_tm1, 0x00, %r_tm1, %p1; selp.u32 %r_tm1, 0x03, %r_tm1, %p0;\n\
         \n\
         \x20   sub.u32 %r37, %r26, %r_rem;\n\
         \x20   setp.ge.u32 %p_s0, %r26, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s0, %p_s0, %p0;\n\
         \x20   selp.u32 %r37, %r37, 0, %p_s0;\n\
         \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
         \x20   add.u32 %r36, %r29, %r3;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd_o0, %rd23, %rd10; add.u64 %rd_g0, %rd1, %rd9;\n\
         \x20   add.u32 %r39, %r26, 1; sub.u32 %r37, %r39, %r_rem;\n\
         \x20   setp.ge.u32 %p_s1, %r39, %r_rem; setp.lt.u32 %p0, %r37, %r_w; and.pred %p_s1, %p_s1, %p0;\n\
         \x20   selp.u32 %r37, %r37, 0, %p_s1;\n\
         \x20   mad.lo.u32 %r28, %r37, %r_b, %r7;\n\
         \x20   shl.b32 %r37, %r28, 12; shl.b32 %r38, %r36, 8; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;\n\
         \x20   cvt.u64.u32 %rd9, %r37; shl.b64 %rd10, %rd9, 1; shl.b64 %rd9, %rd9, 2;\n\
         \x20   add.u64 %rd_o1, %rd23, %rd10; add.u64 %rd_g1, %rd1, %rd9;\n\
         \n\
         \x20   mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA;\n\
         \x20   mov.f32 %fl0, 0.0;        mov.f32 %fl1, 0.0;\n",
    );
    for g in 0..32usize {
        let a = g * 4;
        let _ = writeln!(
            s,
            "    mov.f32 %fo{a}, 0.0; mov.f32 %fo{}, 0.0; mov.f32 %fo{}, 0.0; mov.f32 %fo{}, 0.0;",
            a + 1, a + 2, a + 3
        );
    }
    s.push_str(
        "    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0;\n\
         L_Q2W_C_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r30, %r24;\n\
         \x20   @%p0 bra L_Q2W_C_TAIL;\n\
         \x20   and.b32 %r33, %r30, 1; setp.eq.u32 %p12, %r33, 0;\n\
         \x20   selp.u32 %r34, %r31, %r32, %p12;\n\
         \x20   mov.u64 %rd9, %rd_mb; @!%p12 add.u64 %rd9, %rd9, 8;\n\
         L_Q2W_CW_F:\n\
         \x20   mbarrier.try_wait.parity.shared::cta.b64 %p0, [%rd9], %r34;\n\
         \x20   @!%p0 bra L_Q2W_CW_F;\n\
         \x20   @%p12 xor.b32 %r31, %r31, 1;\n\
         \x20   @!%p12 xor.b32 %r32, %r32, 1;\n\
         \n\
         \x20   wgmma.fence.sync.aligned;\n",
    );
    for kt in 0..4u32 {
        for kk in 0..4u32 {
            let off = kt * 512 + kk * 2;
            let acc = if off == 0 { 0 } else { 1 };
            if off == 0 {
                let _ = writeln!(
                    s,
                    "    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{fs_32}}}, %rd_qa0, %rd_ka0, {acc}, 1, 1, 0, 0;"
                );
            } else {
                let _ = writeln!(
                    s,
                    "    add.u64 %rd_ta2, %rd_qa0, {off}; add.u64 %rd_tb2, %rd_ka0, {off};\n\
                     \x20   wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{fs_32}}}, %rd_ta2, %rd_tb2, {acc}, 1, 1, 0, 0;"
                );
            }
        }
    }
    s.push_str(
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   mbarrier.arrive.shared::cta.b64 %rd25, [%rd_mb + 16];\n\
         \n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_ks0, %rd9;\n\
         \x20   @!%p12 add.u64 %rd9, %rd9, 256;\n",
    );
    for g in 0..8usize {
        let off = g * 32;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd9 + {off}]; mul.rn.f32 %fx0, %fx0, 0f3DB8AA3B; mul.rn.f32 %fx1, %fx1, 0f3DB8AA3B;\n\
             \x20   mul.rn.f32 %fs{a}, %fs{a}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1; mul.rn.f32 %fs{}, %fs{}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1;",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        "    mov.f32 %fx7, 0fF149F2CA;\n\
         \x20   cvt.u64.u32 %rd9, %r15; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_mk0, %rd9;\n\
         \x20   @!%p12 add.u64 %rd9, %rd9, 64;\n",
    );
    for g in 0..8usize {
        let off = g * 8;
        let q0 = g * 2;
        let q1 = q0 + 1;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    ld.shared.u32 %r47, [%rd9 + {off}];\n\
             \x20   and.b32 %r46, %r47, %r40; setp.ne.u32 %pq{q0}, %r46, 0; selp.f32 %fs{a}, %fs{a}, %fx7, %pq{q0}; selp.f32 %fs{}, %fs{}, %fx7, %pq{q0};\n\
             \x20   and.b32 %r46, %r47, %r41; setp.ne.u32 %pq{q1}, %r46, 0; selp.f32 %fs{}, %fs{}, %fx7, %pq{q1}; selp.f32 %fs{}, %fs{}, %fx7, %pq{q1};",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3
        );
    }
    s.push_str(
        "    max.f32 %fx0, %fs0, %fs1;   max.f32 %fx1, %fs4, %fs5;   max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs8, %fs9;   max.f32 %fx2, %fs12, %fs13; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs16, %fs17; max.f32 %fx2, %fs20, %fs21; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs24, %fs25; max.f32 %fx2, %fs28, %fs29; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx4, %fm0, %fx2; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
         \x20   max.f32 %fx0, %fs2, %fs3;   max.f32 %fx1, %fs6, %fs7;   max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs10, %fs11; max.f32 %fx2, %fs14, %fs15; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs18, %fs19; max.f32 %fx2, %fs22, %fs23; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx1, %fs26, %fs27; max.f32 %fx2, %fs30, %fs31; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx5, %fm1, %fx3; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n",
    );
    for g in 0..8usize {
        let q0 = g * 2;
        let q1 = q0 + 1;
        let a = g * 4;
        let _ = writeln!(
            s,
            "    sub.rn.f32 %fs{a}, %fs{a}, %fm0; ex2.approx.f32 %fs{a}, %fs{a}; selp.f32 %fs{a}, %fs{a}, 0.0, %pq{q0}; selp.f32 %fs{a}, 0.0, %fs{a}, %p4;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm0; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q0}; selp.f32 %fs{}, 0.0, %fs{}, %p4;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm1; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q1}; selp.f32 %fs{}, 0.0, %fs{}, %p5;\n\
             \x20   sub.rn.f32 %fs{}, %fs{}, %fm1; ex2.approx.f32 %fs{}, %fs{}; selp.f32 %fs{}, %fs{}, 0.0, %pq{q1}; selp.f32 %fs{}, 0.0, %fs{}, %p5;",
            a+1, a+1, a+1, a+1, a+1, a+1, a+1, a+1,
            a+2, a+2, a+2, a+2, a+2, a+2, a+2, a+2,
            a+3, a+3, a+3, a+3, a+3, a+3, a+3, a+3
        );
    }
    s.push_str(
        "    add.rn.f32 %fx0, %fs0, %fs1;   add.rn.f32 %fx1, %fs4, %fs5;   add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs8, %fs9;   add.rn.f32 %fx2, %fs12, %fs13; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs16, %fs17; add.rn.f32 %fx2, %fs20, %fs21; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs24, %fs25; add.rn.f32 %fx2, %fs28, %fs29; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
         \x20   add.rn.f32 %fx0, %fs2, %fs3;   add.rn.f32 %fx1, %fs6, %fs7;   add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs10, %fs11; add.rn.f32 %fx2, %fs14, %fs15; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs18, %fs19; add.rn.f32 %fx2, %fs22, %fs23; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   add.rn.f32 %fx1, %fs26, %fs27; add.rn.f32 %fx2, %fs30, %fs31; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_vs0, %rd9;\n\
         \x20   @!%p12 add.u64 %rd9, %rd9, 256;\n",
    );
    for g in 0..8usize {
        let off = g * 32;
        let a = g * 4;
        let p0 = g * 2;
        let p1 = p0 + 1;
        let _ = writeln!(
            s,
            "    ld.shared.v2.f32 {{%fx0, %fx1}}, [%rd9 + {off}]; mul.rn.f32 %fx0, %fx0, 0f42800000; mul.rn.f32 %fx1, %fx1, 0f42800000;\n\
             \x20   mul.rn.f32 %fs{a}, %fs{a}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1; mul.rn.f32 %fs{}, %fs{}, %fx0; mul.rn.f32 %fs{}, %fs{}, %fx1;\n\
             \x20   cvt.rn.f16x2.f32 %pa{p0}, %fs{}, %fs{a}; cvt.rn.f16x2.f32 %pa{p1}, %fs{}, %fs{};",
            a + 1, a + 1, a + 2, a + 2, a + 3, a + 3,
            a + 1, a + 3, a + 2
        );
    }
    emit_o_rescale(&mut s, "M");
    let _ = writeln!(
        s,
        "    selp.u64 %rd_ta2, %rd_va0, %rd_va1, %p12;\n\
         \x20   wgmma.fence.sync.aligned;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_ta2, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_ta2, 128;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa4,%pa5,%pa6,%pa7}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_ta2, 256;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa8,%pa9,%pa10,%pa11}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   add.u64 %rd_tb2, %rd_ta2, 384;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa12,%pa13,%pa14,%pa15}}, %rd_tb2, 1, 1, 1, 1;\n\
         \x20   wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   add.u64 %rd9, %rd_mb, 24; @!%p12 add.u64 %rd9, %rd9, 8;\n\
         \x20   mbarrier.arrive.shared::cta.b64 %rd25, [%rd9];\n\
         \x20   add.u32 %r30, %r30, 1;\n\
         \x20   bra L_Q2W_C_LOOP;\n\
         \n\
         \x20   // Consumer causal tail\n\
         L_Q2W_C_TAIL:\n\
         \x20   mbarrier.arrive.shared::cta.b64 %rd25, [%rd_mb + 40];\n\
         L_Q2W_CW_T:\n\
         \x20   mbarrier.try_wait.parity.shared::cta.b64 %p0, [%rd_mb + 48], 0;\n\
         \x20   @!%p0 bra L_Q2W_CW_T;\n\
         \x20   wgmma.fence.sync.aligned;"
    );
    for kt in 0..4u32 {
        for kk in 0..4u32 {
            let off = kt * 512 + kk * 2;
            let acc = if off == 0 { 0 } else { 1 };
            if off == 0 {
                let _ = writeln!(
                    s,
                    "    wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{fs_16}}}, %rd_qa0, %rd_ka0, {acc}, 1, 1, 0, 0;"
                );
            } else {
                let _ = writeln!(
                    s,
                    "    add.u64 %rd_ta2, %rd_qa0, {off}; add.u64 %rd_tb2, %rd_ka0, {off};\n\
                     \x20   wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{fs_16}}}, %rd_ta2, %rd_tb2, {acc}, 1, 1, 0, 0;"
                );
            }
        }
    }
    s.push_str(
        "    wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_ks0, %rd9;\n\
         \x20   ld.shared.v2.f32 {%fx0, %fx1}, [%rd9 + 0]; mul.rn.f32 %fx0, %fx0, 0f3DB8AA3B; mul.rn.f32 %fx1, %fx1, 0f3DB8AA3B;\n\
         \x20   mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx1; mul.rn.f32 %fs2, %fs2, %fx0; mul.rn.f32 %fs3, %fs3, %fx1;\n\
         \x20   mov.f32 %fx7, 0fF149F2CA;\n\
         \x20   shr.u32 %r46, %r_tm0, %r14;\n\
         \x20   and.b32 %r47, %r46, 1; setp.ne.u32 %pq0, %r47, 0; selp.f32 %fs0, %fs0, %fx7, %pq0;\n\
         \x20   and.b32 %r47, %r46, 2; setp.ne.u32 %pq1, %r47, 0; selp.f32 %fs1, %fs1, %fx7, %pq1;\n\
         \x20   shr.u32 %r46, %r_tm1, %r14;\n\
         \x20   and.b32 %r47, %r46, 1; setp.ne.u32 %pq2, %r47, 0; selp.f32 %fs2, %fs2, %fx7, %pq2;\n\
         \x20   and.b32 %r47, %r46, 2; setp.ne.u32 %pq3, %r47, 0; selp.f32 %fs3, %fs3, %fx7, %pq3;\n\
         \x20   max.f32 %fx0, %fs0, %fs1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx4, %fm0, %fx2; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
         \x20   max.f32 %fx0, %fs2, %fs3;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
         \x20   max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
         \x20   sub.rn.f32 %fx5, %fm1, %fx3; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n\
         \x20   sub.rn.f32 %fs0, %fs0, %fm0; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0.0, %pq0; selp.f32 %fs0, 0.0, %fs0, %p4;\n\
         \x20   sub.rn.f32 %fs1, %fs1, %fm0; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0.0, %pq1; selp.f32 %fs1, 0.0, %fs1, %p4;\n\
         \x20   sub.rn.f32 %fs2, %fs2, %fm1; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0.0, %pq2; selp.f32 %fs2, 0.0, %fs2, %p5;\n\
         \x20   sub.rn.f32 %fs3, %fs3, %fm1; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0.0, %pq3; selp.f32 %fs3, 0.0, %fs3, %p5;\n\
         \x20   add.rn.f32 %fx0, %fs0, %fs1; shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
         \x20   add.rn.f32 %fx0, %fs2, %fs3; shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1; fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n\
         \x20   cvt.u64.u32 %rd9, %r14; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_vs0, %rd9;\n\
         \x20   ld.shared.v2.f32 {%fx0, %fx1}, [%rd9 + 0]; mul.rn.f32 %fx0, %fx0, 0f42800000; mul.rn.f32 %fx1, %fx1, 0f42800000;\n\
         \x20   mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx1; mul.rn.f32 %fs2, %fs2, %fx0; mul.rn.f32 %fs3, %fs3, %fx1;\n\
         \x20   cvt.rn.f16x2.f32 %pa0, %fs1, %fs0; cvt.rn.f16x2.f32 %pa1, %fs3, %fs2; mov.b32 %pa2, 0; mov.b32 %pa3, 0;\n",
    );
    emit_o_rescale(&mut s, "T");
    let _ = writeln!(
        s,
        "    wgmma.fence.sync.aligned;\n\
         \x20   wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {{{fo_all}}}, {{%pa0,%pa1,%pa2,%pa3}}, %rd_va0, 1, 1, 1, 1;\n\
         \x20   wgmma.commit_group.sync.aligned;\n\
         \x20   wgmma.wait_group.sync.aligned 0;\n\
         \x20   griddepcontrol.launch_dependents;\n\
         \x20   rcp.approx.f32 %fx0, %fl0; rcp.approx.f32 %fx1, %fl1; mul.rn.f32 %fx0, %fx0, 0f3C800000; mul.rn.f32 %fx1, %fx1, 0f3C800000;\n\
         \x20   @!%p11 bra L_Q2W_PLAIN;"
    );
    for i in 0..32usize {
        let g_off = i * 32;
        let o_off = i * 16;
        let a = i * 4;
        let _ = writeln!(
            s,
            "    @%p_s0 ld.global.v2.f32 {{%fx2, %fx3}}, [%rd_g0 + {g_off}]; mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fo{a}, %fo{a}, %fx0; mul.rn.f32 %fo{a}, %fo{a}, %fx2; mul.rn.f32 %fo{}, %fo{}, %fx0; mul.rn.f32 %fo{}, %fo{}, %fx3; cvt.rn.bf16x2.f32 %pa0, %fo{}, %fo{a}; @%p_s0 st.global.b32 [%rd_o0 + {o_off}], %pa0;\n\
             \x20   @%p_s1 ld.global.v2.f32 {{%fx2, %fx3}}, [%rd_g1 + {g_off}]; mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx2; mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx3; cvt.rn.bf16x2.f32 %pa1, %fo{}, %fo{}; @%p_s1 st.global.b32 [%rd_o1 + {o_off}], %pa1;",
            a+1, a+1, a+1, a+1, a+1,
            a+2, a+2, a+2, a+2, a+3, a+3, a+3, a+3, a+3, a+2
        );
    }
    s.push_str("    ret;\nL_Q2W_PLAIN:\n");
    for i in 0..32usize {
        let o_off = i * 16;
        let a = i * 4;
        let _ = writeln!(
            s,
            "    mul.rn.f32 %fo{a}, %fo{a}, %fx0; mul.rn.f32 %fo{}, %fo{}, %fx0; cvt.rn.bf16x2.f32 %pa0, %fo{}, %fo{a}; @%p_s0 st.global.b32 [%rd_o0 + {o_off}], %pa0;\n\
             \x20   mul.rn.f32 %fo{}, %fo{}, %fx1; mul.rn.f32 %fo{}, %fo{}, %fx1; cvt.rn.bf16x2.f32 %pa1, %fo{}, %fo{}; @%p_s1 st.global.b32 [%rd_o1 + {o_off}], %pa1;",
            a+1, a+1, a+1,
            a+2, a+2, a+3, a+3, a+3, a+2
        );
    }
    s.push_str(
        "    ret;\n\
         \n\
         \x20   // ==================== PRODUCER WG1 (tid 128..255, 1 KV head) ====================\n\
         L_Q2W_PROD:\n\
         \x20   setmaxnreg.dec.sync.aligned.u32 40;\n\
         \x20   sub.u32 %r0, %r0, 128;\n\
         \x20   and.b32 %r19, %r0, 7;\n\
         \x20   shr.u32 %r20, %r0, 3;\n\
         \x20   setp.eq.u32 %p13, %r19, 0;\n\
         \x20   shr.u32 %r40, %r20, 2;\n\
         \x20   and.b32 %r41, %r20, 3;\n\
         \n\
         \x20   and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;\n\
         \x20   shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;\n\
         \x20   cvt.u64.u32 %rd12, %r22;\n\
         \x20   shr.u32 %r26, %r19, 1; and.b32 %r27, %r20, 7;\n\
         \x20   xor.b32 %r28, %r26, %r27; add.u32 %r29, %r26, 4; xor.b32 %r29, %r29, %r27;\n\
         \x20   and.b32 %r43, %r19, 1; shl.b32 %r43, %r43, 3;\n\
         \x20   shl.b32 %r47, %r20, 7; add.u32 %r47, %r47, %r43;\n\
         \x20   shl.b32 %r28, %r28, 4; add.u32 %r28, %r47, %r28; cvt.u64.u32 %rd17, %r28;\n\
         \x20   shl.b32 %r29, %r29, 4; add.u32 %r29, %r47, %r29; cvt.u64.u32 %rd18, %r29;\n\
         \n\
         \x20   shl.b32 %r26, %r6, 8; shl.b32 %r27, %r19, 4; add.u32 %r26, %r26, %r27; cvt.u64.u32 %rd9, %r26;\n\
         \x20   add.u64 %rd14, %rd2, %rd9;\n\
         \x20   add.u64 %rd15, %rd3, %rd9;\n\
         \x20   shl.b32 %r26, %r6, 2; cvt.u64.u32 %rd9, %r26;\n\
         \x20   add.u64 %rd_gks, %rd_gks, %rd9;\n\
         \x20   add.u64 %rd_gvs, %rd_gvs, %rd9;\n\
         \x20   add.u64 %rd28, %rd7, 32768;\n\
         \n\
         \x20   mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;\n\
         L_Q2W_P_LOOP:\n\
         \x20   setp.ge.u32 %p0, %r30, %r24;\n\
         \x20   @%p0 bra L_Q2W_P_TAIL;\n\
         \x20   and.b32 %r34, %r30, 1; setp.eq.u32 %p12, %r34, 0;\n\
         \x20   setp.lt.u32 %p0, %r30, 2; @%p0 bra L_Q2W_PVR;\n\
         \x20   selp.u32 %r35, %r32, %r33, %p12;\n\
         \x20   add.u64 %rd9, %rd_mb, 24; @!%p12 add.u64 %rd9, %rd9, 8;\n\
         L_Q2W_PWV:\n\
         \x20   mbarrier.try_wait.parity.shared::cta.b64 %p1, [%rd9], %r35; @!%p1 bra L_Q2W_PWV;\n\
         \x20   @%p12 xor.b32 %r32, %r32, 1; @!%p12 xor.b32 %r33, %r33, 1;\n\
         L_Q2W_PVR:\n\
         \x20   shl.b32 %r35, %r30, 4;\n\
         \x20   mov.u64 %rd19, %rd_mk0; @!%p12 add.u64 %rd19, %rd19, 64;\n\
         \x20   setp.lt.u32 %p0, %r0, 16; @!%p0 bra L_Q2W_PMK;\n\
         \x20   add.u32 %r36, %r35, %r0; setp.lt.u32 %p1, %r36, %r25;\n\
         \x20   mov.u32 %r37, 0;\n\
         \x20   @%p1 cvt.u64.u32 %rd9, %r36; @%p1 shl.b64 %rd9, %rd9, 2; @%p1 add.u64 %rd9, %rd_un, %rd9; @%p1 ld.global.u32 %r37, [%rd9];\n\
         \x20   cvt.u64.u32 %rd9, %r0; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd19, %rd9;\n\
         \x20   st.shared.u32 [%rd9], %r37;\n\
         L_Q2W_PMK:\n\
         \x20   bar.sync 1, 128;\n\
         \x20   setp.eq.u32 %p0, %r30, 0; @%p0 bra L_Q2W_PKR;\n\
         L_Q2W_PWK:\n\
         \x20   mbarrier.try_wait.parity.shared::cta.b64 %p1, [%rd_mb + 16], %r31; @!%p1 bra L_Q2W_PWK;\n\
         \x20   xor.b32 %r31, %r31, 1;\n\
         L_Q2W_PKR:\n\
         \x20   add.u64 %rd16, %rd28, %rd12;\n\
         \x20   add.u64 %rd20, %rd7, 65536; @!%p12 add.u64 %rd20, %rd20, 32768;\n\
         \x20   add.u64 %rd21, %rd20, %rd12;\n\
         \x20   mov.u64 %rd24, %rd_ks0; @!%p12 add.u64 %rd24, %rd24, 256;\n\
         \x20   mov.u64 %rd25, %rd_vs0; @!%p12 add.u64 %rd25, %rd25, 256;\n",
    );
    for sl in 0..4usize {
        let slot_add = sl * 4;
        let h0 = sl * 2048;
        let h1 = 8192 + h0;
        let row_add = sl * 16;
        let _ = writeln!(
            s,
            "    add.u32 %r45, %r40, {slot_add};\n\
             \x20   cvt.u64.u32 %rd9, %r45; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd19, %rd9; ld.shared.u32 %r42, [%rd9];\n\
             \x20   setp.ne.u32 %p0, %r42, 0; selp.u32 %r38, 16, 0, %p0; selp.u32 %r39, 4, 0, %p0;\n\
             \x20   shr.u32 %r42, %r42, 8; shl.b32 %r42, %r42, 2; add.u32 %r42, %r42, %r41;\n\
             \x20   cvt.u64.u32 %rd9, %r42; shl.b64 %rd9, %rd9, 9;\n\
             \x20   add.u64 %rd10, %rd14, %rd9; add.u64 %rd11, %rd15, %rd9;\n\
             \x20   selp.u64 %rd10, %rd10, %rd14, %p0; selp.u64 %rd11, %rd11, %rd15, %p0;\n\
             \x20   cp.async.cg.shared.global [%rd16 + {h0}], [%rd10 +   0], 16, %r38;\n\
             \x20   cp.async.cg.shared.global [%rd16 + {h1}], [%rd10 + 128], 16, %r38;\n\
             \x20   cp.async.cg.shared.global [%rd21 + {h0}], [%rd11 +   0], 16, %r38;\n\
             \x20   cp.async.cg.shared.global [%rd21 + {h1}], [%rd11 + 128], 16, %r38;\n\
             \x20   @%p13 cvt.u64.u32 %rd9, %r42; @%p13 shl.b64 %rd9, %rd9, 3;\n\
             \x20   @%p13 add.u64 %rd10, %rd_gks, %rd9; @%p13 add.u64 %rd11, %rd_gvs, %rd9;\n\
             \x20   @%p13 selp.u64 %rd10, %rd10, %rd_gks, %p0; @%p13 selp.u64 %rd11, %rd11, %rd_gvs, %p0;\n\
             \x20   @%p13 add.u32 %r46, %r20, {row_add}; @%p13 cvt.u64.u32 %rd9, %r46; @%p13 shl.b64 %rd9, %rd9, 2;\n\
             \x20   @%p13 add.u64 %rd13, %rd24, %rd9; @%p13 cp.async.ca.shared.global [%rd13], [%rd10], 4, %r39;\n\
             \x20   @%p13 add.u64 %rd13, %rd25, %rd9; @%p13 cp.async.ca.shared.global [%rd13], [%rd11], 4, %r39;"
        );
    }
    s.push_str(
        "    cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 1, 128;\n",
    );
    emit_prod_dequant(&mut s, "%rd28", true);
    emit_prod_dequant(&mut s, "%rd20", true);
    s.push_str(
        "    fence.proxy.async.shared::cta;\n\
         \x20   mov.u64 %rd9, %rd_mb; @!%p12 add.u64 %rd9, %rd9, 8;\n\
         \x20   mbarrier.arrive.shared::cta.b64 %rd25, [%rd9];\n\
         \x20   add.u32 %r30, %r30, 1;\n\
         \x20   bra L_Q2W_P_LOOP;\n\
         \n\
         \x20   // Producer causal tail [tail_base .. tail_base + rem + width - 1]\n\
         L_Q2W_P_TAIL:\n\
         L_Q2W_PWT:\n\
         \x20   mbarrier.try_wait.parity.shared::cta.b64 %p0, [%rd_mb + 40], 0;\n\
         \x20   @!%p0 bra L_Q2W_PWT;\n\
         \x20   add.u64 %rd16, %rd28, %rd12;\n\
         \x20   add.u64 %rd20, %rd7, 65536;\n\
         \x20   add.u64 %rd21, %rd20, %rd12;\n\
         \x20   setp.lt.u32 %p0, %r20, %r_tw; selp.u32 %r38, 16, 0, %p0; selp.u32 %r39, 4, 0, %p0;\n\
         \x20   mov.u64 %rd10, %rd14; mov.u64 %rd11, %rd15; mov.u64 %rd24, %rd_gks; mov.u64 %rd25, %rd_gvs;\n\
         \x20   @!%p0 bra L_Q2W_PT_CP;\n\
         \x20   add.u32 %r42, %r13, %r20;\n\
         \x20   @!%p10 bra L_Q2W_PT_CT;\n\
         \x20   shr.u32 %r44, %r42, 6; and.b32 %r45, %r42, 63;\n\
         \x20   cvt.u64.u32 %rd9, %r44; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd_bt, %rd9; ld.global.u32 %r44, [%rd9];\n\
         \x20   shl.b32 %r44, %r44, 6; add.u32 %r42, %r44, %r45;\n\
         L_Q2W_PT_CT:\n\
         \x20   cvt.u64.u32 %rd9, %r42; shl.b64 %rd9, %rd9, 9;\n\
         \x20   add.u64 %rd10, %rd14, %rd9; add.u64 %rd11, %rd15, %rd9;\n\
         \x20   @%p13 cvt.u64.u32 %rd9, %r42; @%p13 shl.b64 %rd9, %rd9, 3;\n\
         \x20   @%p13 add.u64 %rd24, %rd_gks, %rd9; @%p13 add.u64 %rd25, %rd_gvs, %rd9;\n\
         L_Q2W_PT_CP:\n\
         \x20   cp.async.cg.shared.global [%rd16 +    0], [%rd10 +   0], 16, %r38;\n\
         \x20   cp.async.cg.shared.global [%rd16 + 8192], [%rd10 + 128], 16, %r38;\n\
         \x20   cp.async.cg.shared.global [%rd21 +    0], [%rd11 +   0], 16, %r38;\n\
         \x20   cp.async.cg.shared.global [%rd21 + 8192], [%rd11 + 128], 16, %r38;\n\
         \x20   @%p13 cvt.u64.u32 %rd9, %r20; @%p13 shl.b64 %rd9, %rd9, 2;\n\
         \x20   @%p13 add.u64 %rd13, %rd_ks0, %rd9; @%p13 cp.async.ca.shared.global [%rd13], [%rd24], 4, %r39;\n\
         \x20   @%p13 add.u64 %rd13, %rd_vs0, %rd9; @%p13 cp.async.ca.shared.global [%rd13], [%rd25], 4, %r39;\n\
         \x20   cp.async.commit_group;\n\
         \x20   cp.async.wait_group 0;\n\
         \x20   bar.sync 1, 128;\n",
    );
    emit_prod_dequant(&mut s, "%rd28", false);
    s.push_str(
        "    mov.b32 %pa0, 0;\n\
         \x20   st.shared.v4.b32 [%rd13 +  2048], {%pa0, %pa0, %pa0, %pa0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 10240], {%pa0, %pa0, %pa0, %pa0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 18432], {%pa0, %pa0, %pa0, %pa0};\n\
         \x20   st.shared.v4.b32 [%rd13 + 26624], {%pa0, %pa0, %pa0, %pa0};\n",
    );
    emit_prod_dequant(&mut s, "%rd20", false);
    s.push_str(
        "    fence.proxy.async.shared::cta;\n\
         \x20   mbarrier.arrive.shared::cta.b64 %rd25, [%rd_mb + 48];\n\
         \x20   ret;\n}\n",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ptx_ent_mtp_builds_cleanly() {
        let ptx_sm80 = ptx_ent_mtp_sm80();
        assert!(ptx_sm80.is_ascii(), "ptx_ent_mtp_sm80 must be pure ASCII");
        for sym in [
            "ent_dflash2_gdn_verify_k_s0_f32",
            "ent_dflash2_conv1d_silu_verify_k_s0_f32",
            "ent_dflash2_conv1d_silu_verify_k_pre0_f32",
            "ent_dflash2_qsa_prep_verify_k_s0_f32",
            "ent_dflash2_gdn_verify_k_s0_bf16s",
            "ent_mtp_chain_step_batched_f32",
            "ent_ple_rollback_replay_s0_f32",
            "ent_conv1d_rollback_replay_s0_f32",
            "ent_conv1d_rollback_replay_pre0_f32",
            "ent_qsa_tail_rollback_replay_s0_f32",
            "ent_gdn_rollback_replay_s0_bf16s",
            "ent_dflash2_gdn_verify_k_pingpong_bf16s",
            "ent_dflash2_gdn_verify_k_pingpong_bf16s_v2",
            "ent_gdn_rollback_pingpong_bf16s",
            "ent_flip_gdn_parity_u32",
            "ent_sync_gdn_parity_bf16s",
        ] {
            assert!(ptx_sm80.contains(sym), "missing sm80 symbol {sym}");
        }
        assert!(!ptx_sm80.contains("sm120_dflash2_"), "leftover sm120_dflash2_ prefix");
        assert!(!ptx_sm80.contains("for i in"), "raw Rust code leaked into PTX");
        assert!(ptx_sm80.contains(".reg .b32  %ps<32>;"), "missing 32-reg packed GDN state");

        let ptx_h = ptx_ent_hopper_mtile();
        assert!(ptx_h.is_ascii(), "ptx_ent_hopper_mtile must be pure ASCII");
        for sym in [
            "ent_wgmma_bf16_gemm_decode_n32_sk_4s_mtile",
            "ent_wgmma_bf16_gemm_decode_n64_sk_4s_mtile",
            "ent_wgmma_bf16_multi_decode_128_4s_mtile",
            "ent_wgmma_bf16_multi_decode_32_4s_mtile",
            "ent_wgmma_bf16_router_shared_gu_sk_4s_b32_mtile",
            "ent_wgmma_bf16_shared_down_raw_sk_n16_mtile",
            "ent_tc_qsa_gqa_paged_splitk_fp8kv_l2",
            "ent_tc_qsa_gqa_paged_sk16exact_bf16_fp8kv",
            "ent_tc_qsa_gqa_paged_splitk_q4_fp8kv",
            "ent_qsa_scores_pdl_f32_l2",
            "ent_qsa_build_union_verify_bq4",
            "ent_wgmma_qsa_gqa_verify_bq4_3wg_fp8kv",
            "ent_wgmma_qsa_gqa_verify_bq4_bkv64_f16_fp8kv",
            "ent_wgmma_qsa_gqa_verify_bq4_2wg_f16_fp8kv",
            "ent_wgmma_bf16_hc_down_silu_sk16exact_64x32",
            "ent_wgmma_bf16_hc_down_silu_sk16exact_64x64",
            "ent_wgmma_bf16_out_proj_sk4exact_64x64",
            "ent_moe_bucket_p1_hist_64",
            "ent_moe_bucket_p3_scatter_64",
            "ent_wgmma_bf16_out_proj_sk4exact_2wg_128x128",
            "ent_wgmma_bf16_hc_down_silu_prefill_2wg_64x256_xbf16",
            "ent_moe_bucket_p2_scan_tiles_m128",
            "ent_wgmma_fp8_moe_gu_swiglu_quant_b32_m128_64_pp",
            "ent_wgmma_fp8_moe_down_b32_m128_128_fp16_pp",
        ] {
            assert!(ptx_h.contains(sym), "missing hopper symbol {sym}");
        }
    }
}
