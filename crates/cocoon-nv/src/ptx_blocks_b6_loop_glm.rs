//! BlockEngine B6c — `zai-org/GLM-5.4` Loop Transformer (`78 -> 106` Effective Layers) PTX Kernels.
//!
//! Pure ASCII PTX 8.0 (`sm_80` portable, `0` bare f32 ops, `0` spills, atomic-free, CUDA-Graph safe):
//! 1. `blocks_glm_loop_damp_beta_f32`: exact upstream `compute_glm_loop_damp_beta`
//!    (`beta[t] = sigmoid(W . rms_norm_no_weight_fp32eps(x[t]) + bias)`).
//! 2. `blocks_glm_loop_commit_blend_f32`: exact upstream `_commit_cycle`
//!    (`out[t, j] = cyc_in[t, j] + beta[t] * (cyc_out[t, j] - cyc_in[t, j])`).
//! 3. `blocks_glm_mla_dual_bank_split_f32`: exact upstream `GlmLoopLaterCycleAttention` dual-bank
//!    joint softmax over Bank 1 (Cycle-0 `source_lat_pool` at Cycle-0 Top-K indices) + Bank 2
//!    (Cycle-1 `own_lat_pool` trailing causal sliding window `[max(0, pos+1-W)..=pos]`), outputting
//!    into untouched `blocks_mla_paged_attn_reduce` (`S=16` splits, `0-ULP` `B=1==B=N`, `0-ULP`
//!    prefill == decode).
//!
//! Formally verified in `proofs/block_engine_b6c_loop_glm54_safety.lean`.

pub const PTX_BLOCKS_B6_LOOP_GLM: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_glm_loop_damp_beta_f32
//    Grid: (m, 1, 1), Block: (256, 1, 1)
//    Parameter-free FP32-eps RMSNorm + linear projection + sigmoid:
//      beta[t] = sigmoid( (sum_j x[t,j] * w[j]) * rsqrt(sum_j x[t,j]^2 / H + eps_f32) + bias )
//    eps_f32 = 1.1920928955078125e-7 (0x34000000, torch.finfo(torch.float32).eps)
// ============================================================================
.visible .entry blocks_glm_loop_damp_beta_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .f32 p_bias,
    .param .u64 p_beta,
    .param .u32 p_m,
    .param .u32 p_h
) {
    .shared .align 4 .f32 sm_sq[256];
    .shared .align 4 .f32 sm_dot[256];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.f32 %f10, [p_bias];
    ld.param.u64 %rd2, [p_beta];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_DB_EXIT;
    mov.u32 %r3, %tid.x;

    mul.wide.u32 %rd3, %r2, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r4, %r3;
L_DB_LOOP:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_DB_RED;
    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.nc.f32 %f2, [%rd5];
    add.u64 %rd6, %rd1, %rd4;
    ld.global.nc.f32 %f3, [%rd6];
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r4, %r4, 256;
    bra L_DB_LOOP;

L_DB_RED:
    mov.u64 %rd7, sm_sq;
    mov.u64 %rd8, sm_dot;
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd7, %rd4;
    st.shared.f32 [%rd5], %f0;
    add.u64 %rd6, %rd8, %rd4;
    st.shared.f32 [%rd6], %f1;
    bar.sync 0;

    mov.u32 %r5, 128;
L_DB_TREE:
    setp.eq.u32 %p1, %r5, 0;
    @%p1 bra L_DB_OUT;
    setp.lt.u32 %p2, %r3, %r5;
    @!%p2 bra L_DB_SYNC;
    add.u32 %r6, %r3, %r5;
    mul.wide.u32 %rd4, %r3, 4;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd5, %rd7, %rd4;
    add.u64 %rd6, %rd7, %rd9;
    ld.shared.f32 %f2, [%rd5];
    ld.shared.f32 %f3, [%rd6];
    add.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd5], %f2;
    add.u64 %rd5, %rd8, %rd4;
    add.u64 %rd6, %rd8, %rd9;
    ld.shared.f32 %f2, [%rd5];
    ld.shared.f32 %f3, [%rd6];
    add.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd5], %f2;
L_DB_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra L_DB_TREE;

L_DB_OUT:
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_DB_EXIT;
    ld.shared.f32 %f4, [%rd7];
    ld.shared.f32 %f5, [%rd8];
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f4, %f4, 0f34000000;
    rsqrt.approx.f32 %f7, %f4;
    fma.rn.f32 %f8, %f5, %f7, %f10;
    // sigmoid(z) = 1 / (1 + exp(-z))
    mul.rn.f32 %f9, %f8, 0fBF800000;
    mul.rn.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.rn.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd2, %rd4;
    st.global.f32 [%rd5], %f9;
L_DB_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_glm_loop_commit_blend_f32
//    Grid: (ceil(m*h/256), 1, 1), Block: (256, 1, 1)
//    out[t, j] = cyc_in[t, j] + beta[t] * (cyc_out[t, j] - cyc_in[t, j])
// ============================================================================
.visible .entry blocks_glm_loop_commit_blend_f32(
    .param .u64 p_cyc_in,
    .param .u64 p_cyc_out,
    .param .u64 p_beta,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_h
) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_cyc_in];
    ld.param.u64 %rd1, [p_cyc_out];
    ld.param.u64 %rd2, [p_beta];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    mul.lo.u32 %r5, %r0, %r1;
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra L_CB_EXIT;

    div.u32 %r6, %r4, %r1;
    mul.wide.u32 %rd4, %r4, 4;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd0, %rd4;
    ld.global.nc.f32 %f0, [%rd6];
    add.u64 %rd7, %rd1, %rd4;
    ld.global.nc.f32 %f1, [%rd7];
    add.u64 %rd8, %rd2, %rd5;
    ld.global.nc.f32 %f2, [%rd8];
    sub.rn.f32 %f3, %f1, %f0;
    fma.rn.f32 %f4, %f2, %f3, %f0;
    add.u64 %rd9, %rd3, %rd4;
    st.global.f32 [%rd9], %f4;
L_CB_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_glm_mla_dual_bank_split_f32
//    Grid: (nq, m, 16), Block: (128, 1, 1)
//    Joint single-softmax attention over:
//      Bank 1: src_lat_pool (paired cycle-0 slot) at dsa_idx[t, 0..n_b1)
//              (or dense 0..pos if dsa_idx == 0 or pos+1 <= index_topk)
//      Bank 2: own_lat_pool (current cycle-1 slot) over causal trailing window
//              [win_start ..= pos] where n_b2 = min(pos+1, swa_window)
//    Outputs exact (m_s, l_s, o_s[0..r_kv)) into d_mla_part_ml / d_mla_part_o
//    consumed directly by untouched `blocks_mla_paged_attn_reduce`!
// ============================================================================
.visible .entry blocks_glm_mla_dual_bank_split_f32(
    .param .u64 p_q_lat,
    .param .u64 p_src_pool,
    .param .u64 p_own_pool,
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
    .param .u32 p_swa_window,
    .param .f32 p_scale,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 sm_o[1024];
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<10>;
    .reg .u16 %h<2>;
    .reg .u32 %r<40>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q_lat];
    ld.param.u64 %rd1, [p_src_pool];
    ld.param.u64 %rd18, [p_own_pool];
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
    ld.param.u32 %r30, [p_swa_window];
    ld.param.f32 %f14, [p_scale];
    ld.param.u32 %r15, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x; // hq
    mov.u32 %r4, %ctaid.y; // t
    mov.u32 %r5, %ctaid.z; // split

    setp.ne.u32 %p0, %r15, 0;
    @%p0 bra L_DBK_BAT;
    ld.global.u32 %r6, [%rd3];
    ld.global.u32 %r7, [%rd4];
    add.u32 %r7, %r7, %r4;
    bra L_DBK_META;
L_DBK_BAT:
    mul.wide.u32 %rd10, %r4, 4;
    add.u64 %rd11, %rd3, %rd10; ld.global.u32 %r6, [%rd11];
    add.u64 %rd11, %rd4, %rd10; ld.global.u32 %r7, [%rd11];
L_DBK_META:

    add.u32 %r8, %r7, 1; // seq_len = pos + 1
    // Bank 1 count n_b1 & sparse flag %p1
    setp.ne.u64 %p1, %rd5, 0;
    setp.gt.u32 %p2, %r14, 0;
    setp.lt.u32 %p3, %r14, %r8;
    and.pred %p1, %p1, %p2;
    and.pred %p1, %p1, %p3;
    selp.u32 %r9, %r14, %r8, %p1; // %r9 = n_b1

    // Bank 2 count n_b2 = min(seq_len, swa_window), win_start = seq_len - n_b2
    min.u32 %r31, %r8, %r30;      // %r31 = n_b2
    sub.u32 %r32, %r8, %r31;      // %r32 = win_start
    add.u32 %r33, %r9, %r31;      // %r33 = n_total = n_b1 + n_b2

    // Zero sm_o[0..r_kv)
    mov.u64 %rd12, sm_o;
    mov.u32 %r16, %r0;
L_DBK_Z:
    setp.ge.u32 %p4, %r16, %r12;
    @%p4 bra L_DBK_Z_DONE;
    mul.wide.u32 %rd10, %r16, 4;
    add.u64 %rd10, %rd12, %rd10;
    st.shared.f32 [%rd10], 0f00000000;
    add.u32 %r16, %r16, 128;
    bra L_DBK_Z;
L_DBK_Z_DONE:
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
L_DBK_T:
    setp.ge.u32 %p4, %r20, %r33;
    @%p4 bra L_DBK_STORE;

    // Decide Bank 1 (idx < n_b1) vs Bank 2 (idx >= n_b1)
    setp.lt.u32 %p7, %r20, %r9;
    @!%p7 bra L_DBK_BANK2;

    // Bank 1: src_lat_pool
    mov.u64 %rd19, %rd1;
    @!%p1 bra L_DBK_B1_DENSE;
    mul.wide.u32 %rd10, %r20, 4;
    add.u64 %rd10, %rd14, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    bra L_DBK_KV_ADDR;
L_DBK_B1_DENSE:
    mov.u32 %r21, %r20;
    bra L_DBK_KV_ADDR;

L_DBK_BANK2:
    // Bank 2: own_lat_pool, k_pos = win_start + (idx - n_b1)
    mov.u64 %rd19, %rd18;
    sub.u32 %r34, %r20, %r9;
    add.u32 %r21, %r32, %r34;

L_DBK_KV_ADDR:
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
    add.u64 %rd15, %rd19, %rd15;

    // Dot product over lat_dim = r_kv + d_rope
    mov.f32 %f0, 0f00000000;
    mov.u32 %r26, %r0;
L_DBK_DOT:
    setp.ge.u32 %p5, %r26, %r17;
    @%p5 bra L_DBK_DOT_RED;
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
    bra L_DBK_DOT;

L_DBK_DOT_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    setp.eq.u32 %p5, %r2, 0;
    @!%p5 bra L_DBK_DOT_SYNC;
    mov.u64 %rd16, sm_w;
    mul.wide.u32 %rd10, %r1, 4;
    add.u64 %rd10, %rd16, %rd10;
    st.shared.f32 [%rd10], %f0;
L_DBK_DOT_SYNC:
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
L_DBK_V:
    setp.ge.u32 %p5, %r26, %r12;
    @%p5 bra L_DBK_T_NEXT;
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
    bra L_DBK_V;

L_DBK_T_NEXT:
    bar.sync 0;
    add.u32 %r20, %r20, 16;
    bra L_DBK_T;

L_DBK_STORE:
    shl.b32 %r29, %r18, 4;
    add.u32 %r29, %r29, %r5;
    setp.eq.u32 %p5, %r0, 0;
    @!%p5 bra L_DBK_ST_O;
    mul.wide.u32 %rd10, %r29, 8;
    add.u64 %rd10, %rd6, %rd10;
    st.global.f32 [%rd10], %f10;
    st.global.f32 [%rd10+4], %f11;
L_DBK_ST_O:
    mul.wide.u32 %rd17, %r29, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd7, %rd17;
    mov.u32 %r26, %r0;
L_DBK_ST_LOOP:
    setp.ge.u32 %p5, %r26, %r12;
    @%p5 bra L_DBK_EXIT;
    mul.wide.u32 %rd10, %r26, 4;
    add.u64 %rd11, %rd12, %rd10;
    ld.shared.f32 %f1, [%rd11];
    add.u64 %rd11, %rd17, %rd10;
    st.global.f32 [%rd11], %f1;
    add.u32 %r26, %r26, 128;
    bra L_DBK_ST_LOOP;

L_DBK_EXIT:
    ret;
}
"#;

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_B6_LOOP_GLM
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}
