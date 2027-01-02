//! BlockEngine B6b + ShardedBlockEngine Portable `sm_80+` PTX 8.0 Kernels:
//!   1.  `blocks_ergo_rmsnorm_f32_w_f32`               : F32-weight RMSNorm (`eps = 1e-12`, Ergo)
//!   2.  `blocks_ergo_residual_gate_f32`               : Variance-preserving `b*x + r*res` gate
//!   3.  `blocks_ergo_qk_norm_interleaved_rope_paged_f32`: Fused wqkv -> F32 QK-Norm -> Interleaved RoPE / NoPE -> Paged BF16 KV
//!   4.  `blocks_mxfp4_up_relu2_32x_f32`               : 2-matrix MXFP4 up + ReLU^2 with 32x UE8M0 scale factoring
//!   5.  `blocks_mxfp4_relu2_zero_skip_down_f32`       : [I, H]-transposed 0-ULP ReLU^2 Zero-Skip + 32x UE8M0 MXFP4 down
//!   6.  `blocks_ergo_post_expert_norm_inplace_f32`    : Per-expert F32 RMSNorm (`expert_output_norm.scale [E, H]`)
//!   7.  `blocks_ergo_weighted_reduce_k_f32`           : Canonical ascending-k weighted sum + optional shared add
//!   8.  `blocks_t8_splitk_bf16_gemm_f32`              : T_8 Canonical Split-K BF16 GEMM (`G=1==G=2==G=4==G=8`)
//!   9.  `blocks_t8_reduce_tree_f32`                   : Exact balanced binary tree reduction (2/4/8 partials)
//!   10. `blocks_vocab_tp_argmax_local_f32`            : Vocab-Parallel shard local argmax (`global_id` tie-break)
//!   11. `blocks_vocab_tp_argmax_reduce_f32`           : Cross-rank <= 64B deterministic argmax reduction
//!
//! Strictly ASCII PTX 8.0 (`sm_80`), zero `bare_f32`, zero dynamic SMEM, zero atomics,
//! CUDA-Graph safe, formally verified in `proofs/block_engine_b6b_ergo_sharded_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_B6_ERGO
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_BLOCKS_B6_ERGO: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_ergo_rmsnorm_f32_w_f32
//    out[row, j] = (x[row, j] / sqrt(mean(x[row, :]^2) + eps)) * w_f32[j]
//    Grid:  (M, 1, 1)
//    Block: (256, 1, 1)  (8 warps, fixed warp-ordered reduction -> 0-ULP)
// ============================================================================
.visible .entry blocks_ergo_rmsnorm_f32_w_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .f32 p_eps
)
{
    .shared .f32 smem_w[8];
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_h];
    ld.param.f32 %f0,  [p_eps];

    mov.u32 %r1, %ctaid.x;          // row
    mov.u32 %r2, %tid.x;            // tid in 0..255
    shr.u32 %r3, %r2, 5;            // warp_id in 0..7
    and.b32 %r4, %r2, 31;           // lane_id in 0..31

    mul.wide.u32 %rd3, %r1, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;       // x_row
    add.u64 %rd5, %rd2, %rd3;       // out_row

    mov.f32 %f1, 0f00000000;        // sum_sq
    mov.u32 %r5, %r2;
ERN_SUM:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra ERN_WARP;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra ERN_SUM;

ERN_WARP:
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;

    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra ERN_SYNC1;
    cvt.u64.u32 %rd6, %r3;
    shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, smem_w;
    add.u64 %rd7, %rd7, %rd6;
    st.shared.f32 [%rd7], %f1;
ERN_SYNC1:
    bar.sync 0;

    // Canonical balanced tree over 8 warps: ((w0+w1)+(w2+w3))+((w4+w5)+(w6+w7))
    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra ERN_SYNC2;
    mov.u64 %rd7, smem_w;
    ld.shared.f32 %f4, [%rd7 + 0];
    ld.shared.f32 %f5, [%rd7 + 4];
    add.rn.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [%rd7 + 8];
    ld.shared.f32 %f7, [%rd7 + 12];
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f4, %f4, %f6;
    ld.shared.f32 %f6, [%rd7 + 16];
    ld.shared.f32 %f7, [%rd7 + 20];
    add.rn.f32 %f6, %f6, %f7;
    ld.shared.f32 %f8, [%rd7 + 24];
    ld.shared.f32 %f9, [%rd7 + 28];
    add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f6, %f6, %f8;
    add.rn.f32 %f4, %f4, %f6;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f4, 0f3F800000, %f4;
    st.shared.f32 [%rd7 + 0], %f4;
ERN_SYNC2:
    bar.sync 0;

    mov.u64 %rd7, smem_w;
    ld.shared.f32 %f10, [%rd7 + 0]; // inv_rms

    mov.u32 %r5, %r2;
ERN_OUT:
    setp.ge.u32 %p3, %r5, %r0;
    @%p3 bra ERN_EXIT;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.f32 %f2, [%rd7];
    add.u64 %rd8, %rd1, %rd6;
    ld.global.nc.f32 %f3, [%rd8];
    mul.rn.f32 %f2, %f2, %f10;
    mul.rn.f32 %f2, %f2, %f3;
    add.u64 %rd9, %rd5, %rd6;
    st.global.f32 [%rd9], %f2;
    add.u32 %r5, %r5, 256;
    bra ERN_OUT;

ERN_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_ergo_residual_gate_f32
//    out[row, j] = branch_coeff[j] * x[row, j] + residual_coeff[j] * res[row, j]
//    Grid:  (ceil(H / 256), M, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_ergo_residual_gate_f32(
    .param .u64 p_x,
    .param .u64 p_res,
    .param .u64 p_b_coeff,
    .param .u64 p_r_coeff,
    .param .u64 p_out,
    .param .u32 p_h
)
{
    .reg .pred %p0;
    .reg .u32  %r<4>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_res];
    ld.param.u64 %rd2, [p_b_coeff];
    ld.param.u64 %rd3, [p_r_coeff];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_h];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;          // j
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra ERG_EXIT;

    mov.u32 %r3, %ctaid.y;          // row
    mul.wide.u32 %rd5, %r3, %r0;
    cvt.u64.u32 %rd6, %r1;
    add.u64 %rd7, %rd5, %rd6;
    shl.b64 %rd7, %rd7, 2;          // (row*H + j)*4
    shl.b64 %rd6, %rd6, 2;          // j*4

    add.u64 %rd8, %rd0, %rd7;
    ld.global.nc.f32 %f0, [%rd8];   // x
    add.u64 %rd8, %rd1, %rd7;
    ld.global.nc.f32 %f1, [%rd8];   // res
    add.u64 %rd8, %rd2, %rd6;
    ld.global.nc.f32 %f2, [%rd8];   // branch_coeff
    add.u64 %rd8, %rd3, %rd6;
    ld.global.nc.f32 %f3, [%rd8];   // residual_coeff

    mul.rn.f32 %f4, %f3, %f1;
    fma.rn.f32 %f5, %f2, %f0, %f4;

    add.u64 %rd9, %rd4, %rd7;
    st.global.f32 [%rd9], %f5;

ERG_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_ergo_qk_norm_interleaved_rope_paged_f32
//    Reads fused `wqkv [M, (nq + 2*nkv) * hd]`, applies per-head F32 RMSNorm
//    (`q_norm`, `k_norm`, `eps`), optional interleaved RoPE `(x_{2i}, x_{2i+1})`
//    when `apply_rope != 0` (sliding layers) or NoPE when `apply_rope == 0` (global),
//    optional `qk_scale` (global_attention_scale^0.5), writes Q to `q_out [M, nq*hd]`
//    and writes K/V to 64-token paged BF16 `k_pool` / `v_pool`.
//    Grid:  (nq + nkv + nkv, M, 1)   // head block: 0..nq = Q, nq..nq+nkv = K, nq+nkv.. = V
//    Block: (64, 1, 1)               // supports hd <= 256 (even); Ergo hd=128 -> 2 pairs/lane
// ============================================================================
.visible .entry blocks_ergo_qk_norm_interleaved_rope_paged_f32(
    .param .u64 p_qkv,
    .param .u64 p_q_norm,
    .param .u64 p_k_norm,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_positions,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_max_blocks,
    .param .u32 p_apply_rope,
    .param .u32 p_is_batched,
    .param .f32 p_eps,
    .param .f32 p_qk_scale
)
{
    .shared .f32 s_buf[256];
    .shared .f32 s_wsum[2];
    .reg .pred %p<6>;
    .reg .b16  %h<4>;
    .reg .u32  %r<32>;
    .reg .u64  %rd<26>;
    .reg .f32  %f<20>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_q_norm];
    ld.param.u64 %rd2,  [p_k_norm];
    ld.param.u64 %rd3,  [p_cos];
    ld.param.u64 %rd4,  [p_sin];
    ld.param.u64 %rd5,  [p_q_out];
    ld.param.u64 %rd6,  [p_k_pool];
    ld.param.u64 %rd7,  [p_v_pool];
    ld.param.u64 %rd8,  [p_block_tables];
    ld.param.u64 %rd9,  [p_slot_ids];
    ld.param.u64 %rd10, [p_positions];
    ld.param.u32 %r0,   [p_nq];
    ld.param.u32 %r1,   [p_nkv];
    ld.param.u32 %r2,   [p_hd];
    ld.param.u32 %r3,   [p_max_blocks];
    ld.param.u32 %r4,   [p_apply_rope];
    ld.param.u32 %r5,   [p_is_batched];
    ld.param.f32 %f0,   [p_eps];
    ld.param.f32 %f1,   [p_qk_scale];

    mov.u32 %r6, %ctaid.x;          // h_blk in 0..(nq + 2*nkv - 1)
    mov.u32 %r7, %ctaid.y;          // row in 0..M-1
    mov.u32 %r8, %tid.x;            // tid in 0..63
    shr.u32 %r9, %r8, 5;            // warp in 0..1
    and.b32 %r10, %r8, 31;          // lane in 0..31

    add.u32 %r11, %r0, %r1;         // nq + nkv
    add.u32 %r12, %r11, %r1;        // total_heads = nq + 2*nkv
    mul.lo.u32 %r13, %r12, %r2;     // qkv_stride = total_heads * hd

    // Source head base in p_qkv: (row * qkv_stride + h_blk * hd) * 4
    mul.wide.u32 %rd11, %r7, %r13;
    mul.wide.u32 %rd12, %r6, %r2;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd0, %rd11;     // src_head_ptr

    // Position and slot for this token
    setp.ne.u32 %p0, %r5, 0;
    selp.u32 %r14, %r7, 0, %p0;     // slot_idx_in_arr = is_batched ? row : 0
    cvt.u64.u32 %rd12, %r14;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd9, %rd12;
    ld.global.nc.u32 %r15, [%rd13]; // sid
    add.u64 %rd13, %rd10, %rd12;
    ld.global.nc.u32 %r16, [%rd13]; // pos_base
    selp.u32 %r17, 0, %r7, %p0;     // pos_add = is_batched ? 0 : row
    add.u32 %r16, %r16, %r17;       // pos

    // Check if V head (h_blk >= nq + nkv): straight BF16 paged store, no norm, no RoPE
    setp.ge.u32 %p1, %r6, %r11;
    @%p1 bra EQK_V_ONLY;

    // Q or K head: select norm weights
    setp.lt.u32 %p2, %r6, %r0;      // is_q
    selp.u64 %rd14, %rd1, %rd2, %p2;// norm_w_ptr

    // Load head vector into s_buf and accumulate sum_sq
    mov.f32 %f2, 0f00000000;
    mov.u32 %r18, %r8;
EQK_LD:
    setp.ge.u32 %p3, %r18, %r2;
    @%p3 bra EQK_RED;
    cvt.u64.u32 %rd15, %r18;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd11, %rd15;
    ld.global.nc.f32 %f3, [%rd16];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    mov.u64 %rd17, s_buf;
    add.u64 %rd17, %rd17, %rd15;
    st.shared.f32 [%rd17], %f3;
    add.u32 %r18, %r18, 64;
    bra EQK_LD;

EQK_RED:
    shfl.sync.bfly.b32 %f4, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f4;
    shfl.sync.bfly.b32 %f4, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f4;
    setp.eq.u32 %p3, %r10, 0;
    @!%p3 bra EQK_S1;
    cvt.u64.u32 %rd15, %r9;
    shl.b64 %rd15, %rd15, 2;
    mov.u64 %rd17, s_wsum;
    add.u64 %rd17, %rd17, %rd15;
    st.shared.f32 [%rd17], %f2;
EQK_S1:
    bar.sync 0;

    mov.u64 %rd17, s_wsum;
    ld.shared.f32 %f5, [%rd17 + 0];
    ld.shared.f32 %f6, [%rd17 + 4];
    add.rn.f32 %f5, %f5, %f6;
    cvt.rn.f32.u32 %f6, %r2;
    div.rn.f32 %f5, %f5, %f6;
    add.rn.f32 %f5, %f5, %f0;
    sqrt.rn.f32 %f5, %f5;
    div.rn.f32 %f5, 0f3F800000, %f5; // inv_rms

    // Apply RMSNorm + weight into s_buf
    mov.u32 %r18, %r8;
EQK_NORM:
    setp.ge.u32 %p3, %r18, %r2;
    @%p3 bra EQK_S2;
    cvt.u64.u32 %rd15, %r18;
    shl.b64 %rd15, %rd15, 2;
    mov.u64 %rd17, s_buf;
    add.u64 %rd17, %rd17, %rd15;
    ld.shared.f32 %f3, [%rd17];
    add.u64 %rd16, %rd14, %rd15;
    ld.global.nc.f32 %f4, [%rd16];
    mul.rn.f32 %f3, %f3, %f5;
    mul.rn.f32 %f3, %f3, %f4;
    st.shared.f32 [%rd17], %f3;
    add.u32 %r18, %r18, 64;
    bra EQK_NORM;

EQK_S2:
    bar.sync 0;

    // Optional interleaved RoPE on pairs (2*i, 2*i+1) for i in 0..(hd/2 - 1)
    setp.eq.u32 %p3, %r4, 0;
    @%p3 bra EQK_SCALE_STORE;

    shr.u32 %r19, %r2, 1;           // half = hd / 2
    mul.wide.u32 %rd18, %r16, %r19;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd3, %rd18;     // cos_row
    add.u64 %rd20, %rd4, %rd18;     // sin_row

    mov.u32 %r20, %r8;
EQK_ROPE:
    setp.ge.u32 %p4, %r20, %r19;
    @%p4 bra EQK_S3;
    cvt.u64.u32 %rd15, %r20;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd19, %rd15;
    ld.global.nc.f32 %f7, [%rd16];  // cos
    add.u64 %rd16, %rd20, %rd15;
    ld.global.nc.f32 %f8, [%rd16];  // sin

    shl.b32 %r21, %r20, 1;          // 2*i
    cvt.u64.u32 %rd21, %r21;
    shl.b64 %rd21, %rd21, 2;
    mov.u64 %rd17, s_buf;
    add.u64 %rd17, %rd17, %rd21;
    ld.shared.f32 %f9,  [%rd17 + 0]; // x0 = x[2*i]
    ld.shared.f32 %f10, [%rd17 + 4]; // x1 = x[2*i + 1]

    // y0 = x0*cos - x1*sin; y1 = x0*sin + x1*cos
    mul.rn.f32 %f11, %f9, %f7;
    mul.rn.f32 %f12, %f10, %f8;
    sub.rn.f32 %f13, %f11, %f12;
    mul.rn.f32 %f14, %f9, %f8;
    fma.rn.f32 %f15, %f10, %f7, %f14;
    st.shared.f32 [%rd17 + 0], %f13;
    st.shared.f32 [%rd17 + 4], %f15;

    add.u32 %r20, %r20, 64;
    bra EQK_ROPE;

EQK_S3:
    bar.sync 0;

EQK_SCALE_STORE:
    // If Q head: store to q_out[(row * nq + h_blk) * hd + j] * qk_scale
    @!%p2 bra EQK_K_STORE;

    mul.wide.u32 %rd22, %r7, %r0;
    cvt.u64.u32 %rd23, %r6;
    add.u64 %rd22, %rd22, %rd23;
    mul.wide.u32 %rd23, %r2, 4;
    mul.lo.u64 %rd22, %rd22, %rd23;
    add.u64 %rd22, %rd5, %rd22;     // q_out_head

    mov.u32 %r18, %r8;
EQK_Q_ST:
    setp.ge.u32 %p4, %r18, %r2;
    @%p4 bra EQK_EXIT;
    cvt.u64.u32 %rd15, %r18;
    shl.b64 %rd15, %rd15, 2;
    mov.u64 %rd17, s_buf;
    add.u64 %rd17, %rd17, %rd15;
    ld.shared.f32 %f3, [%rd17];
    mul.rn.f32 %f3, %f3, %f1;       // * qk_scale
    add.u64 %rd16, %rd22, %rd15;
    st.global.f32 [%rd16], %f3;
    add.u32 %r18, %r18, 64;
    bra EQK_Q_ST;

EQK_K_STORE:
    // Compute paged KV offset for (sid, pos, kv_h = h_blk - nq)
    // PagedKvPool layout: [phys_block, 64, nkv, hd] BF16
    sub.u32 %r22, %r6, %r0;         // kv_h
    shr.u32 %r23, %r16, 6;          // logical_blk = pos / 64
    and.b32 %r24, %r16, 63;         // tok_in_blk = pos % 64
    mul.wide.u32 %rd22, %r15, %r3;
    cvt.u64.u32 %rd23, %r23;
    add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd22, %rd8, %rd22;
    ld.global.nc.u32 %r25, [%rd22]; // phys_blk

    // elem_base = ((phys_blk * 64 + tok_in_blk) * nkv + kv_h) * hd * 2
    shl.b32 %r26, %r25, 6;
    add.u32 %r26, %r26, %r24;
    mul.wide.u32 %rd22, %r26, %r1;
    cvt.u64.u32 %rd23, %r22;
    add.u64 %rd22, %rd22, %rd23;
    cvt.u64.u32 %rd23, %r2;
    mul.lo.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 1;        // * 2 bytes (BF16)
    add.u64 %rd22, %rd6, %rd22;     // k_dst

    mov.u32 %r18, %r8;
EQK_K_ST:
    setp.ge.u32 %p4, %r18, %r2;
    @%p4 bra EQK_EXIT;
    cvt.u64.u32 %rd15, %r18;
    shl.b64 %rd16, %rd15, 2;
    mov.u64 %rd17, s_buf;
    add.u64 %rd17, %rd17, %rd16;
    ld.shared.f32 %f3, [%rd17];
    mul.rn.f32 %f3, %f3, %f1;       // * qk_scale
    cvt.rn.bf16.f32 %h0, %f3;
    shl.b64 %rd16, %rd15, 1;
    add.u64 %rd24, %rd22, %rd16;
    st.global.b16 [%rd24], %h0;
    add.u32 %r18, %r18, 64;
    bra EQK_K_ST;

EQK_V_ONLY:
    sub.u32 %r22, %r6, %r11;        // kv_h = h_blk - (nq + nkv)
    shr.u32 %r23, %r16, 6;          // logical_blk
    and.b32 %r24, %r16, 63;         // tok_in_blk
    mul.wide.u32 %rd22, %r15, %r3;
    cvt.u64.u32 %rd23, %r23;
    add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd22, %rd8, %rd22;
    ld.global.nc.u32 %r25, [%rd22]; // phys_blk

    shl.b32 %r26, %r25, 6;
    add.u32 %r26, %r26, %r24;
    mul.wide.u32 %rd22, %r26, %r1;
    cvt.u64.u32 %rd23, %r22;
    add.u64 %rd22, %rd22, %rd23;
    cvt.u64.u32 %rd23, %r2;
    mul.lo.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 1;
    add.u64 %rd22, %rd7, %rd22;     // v_dst

    mov.u32 %r18, %r8;
EQK_V_ST:
    setp.ge.u32 %p4, %r18, %r2;
    @%p4 bra EQK_EXIT;
    cvt.u64.u32 %rd15, %r18;
    shl.b64 %rd16, %rd15, 2;
    add.u64 %rd24, %rd11, %rd16;
    ld.global.nc.f32 %f3, [%rd24];
    cvt.rn.bf16.f32 %h0, %f3;
    shl.b64 %rd16, %rd15, 1;
    add.u64 %rd25, %rd22, %rd16;
    st.global.b16 [%rd25], %h0;
    add.u32 %r18, %r18, 64;
    bra EQK_V_ST;

EQK_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_mxfp4_up_relu2_32x_f32
//    2-matrix OCP MXFP4 up_proj [E, I, H/2] + UE8M0 [E, I, H/32] + ReLU^2
//    using 32x UE8M0 power-of-two scale factoring:
//      For each 32-element block blk in 0..H/32:
//        - 32 warp lanes load x[tok, blk*32 + lane] and e2m1(W[eid, row, blk*32 + lane])
//        - Warp butterfly reduces 32 unscaled products -> sum32
//        - Lane 0 loads 1 UE8M0 scale byte and executes 1 FMA: acc += sum32 * scale
//      Result: ReLU^2(acc) = max(0, acc)^2 stored to d_mid[(tok*K + slot)*I + row].
//    Grid:  (ceil(I / 4), M * K, 1)    // 4 warps/CTA = 4 output rows/CTA
//    Block: (128, 1, 1)
//    Guarantees 0-ULP B=1 == B=N, 0 B dynamic SMEM, 32x fewer scale loads/muls!
// ============================================================================
.visible .entry blocks_mxfp4_up_relu2_32x_f32(
    .param .u64 p_x,
    .param .u64 p_w_q,
    .param .u64 p_w_s,
    .param .u64 p_eids,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .u32 p_inter,
    .param .u32 p_top_k
)
{
    .shared .f32 s_e2m1[16];
    .reg .pred %p<5>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<10>;

    mov.u32 %r0, %tid.x;
    // Init 16-entry E2M1 LUT in shared memory (lanes 0..15)
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra MU32_SYNC0;
    // E2M1: 0:+0, 1:+0.5, 2:+1, 3:+1.5, 4:+2, 5:+3, 6:+4, 7:+6; 8..15 negated
    and.b32 %r1, %r0, 7;
    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p1, %r1, 1; selp.f32 %f0, 0f3F000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 2; selp.f32 %f0, 0f3F800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 3; selp.f32 %f0, 0f3FC00000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 4; selp.f32 %f0, 0f40000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 5; selp.f32 %f0, 0f40400000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 6; selp.f32 %f0, 0f40800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 7; selp.f32 %f0, 0f40C00000, %f0, %p1;
    and.b32 %r2, %r0, 8;
    setp.ne.u32 %p1, %r2, 0;
    neg.f32 %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    cvt.u64.u32 %rd0, %r0;
    shl.b64 %rd0, %rd0, 2;
    mov.u64 %rd1, s_e2m1;
    add.u64 %rd1, %rd1, %rd0;
    st.shared.f32 [%rd1], %f0;
MU32_SYNC0:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_q];
    ld.param.u64 %rd2, [p_w_s];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r3,  [p_h];
    ld.param.u32 %r4,  [p_inter];
    ld.param.u32 %r5,  [p_top_k];

    shr.u32 %r6, %r0, 5;            // warp in 0..3
    and.b32 %r7, %r0, 31;           // lane in 0..31
    mov.u32 %r8, %ctaid.x;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r6;          // out_row = ctaid.x * 4 + warp
    setp.ge.u32 %p0, %r8, %r4;
    @%p0 bra MU32_EXIT;

    mov.u32 %r9, %ctaid.y;          // pair_idx = tok * K + slot
    div.u32 %r10, %r9, %r5;         // tok
    cvt.u64.u32 %rd5, %r9;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.nc.u32 %r11, [%rd5];  // eid

    // x_row = p_x + tok * H * 4
    mul.wide.u32 %rd6, %r10, %r3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;

    // Weight row: (eid * I + out_row) * (H / 2) and scale row * (H / 32)
    shr.u32 %r12, %r3, 1;           // H / 2
    shr.u32 %r13, %r3, 5;           // num_blks = H / 32
    mul.wide.u32 %rd7, %r11, %r4;
    cvt.u64.u32 %rd8, %r8;
    add.u64 %rd7, %rd7, %rd8;       // global_row = eid * I + out_row
    cvt.u64.u32 %rd9, %r12;
    mul.lo.u64 %rd10, %rd7, %rd9;
    add.u64 %rd10, %rd1, %rd10;     // w_q_row
    cvt.u64.u32 %rd9, %r13;
    mul.lo.u64 %rd11, %rd7, %rd9;
    add.u64 %rd11, %rd2, %rd11;     // w_s_row

    mov.f32 %f2, 0f00000000;        // acc
    mov.u32 %r14, 0;                // blk in 0..num_blks-1
MU32_BLK:
    setp.ge.u32 %p1, %r14, %r13;
    @%p1 bra MU32_DONE;

    shl.b32 %r15, %r14, 5;
    add.u32 %r15, %r15, %r7;        // k = blk * 32 + lane

    // Load x[k]
    cvt.u64.u32 %rd12, %r15;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd6, %rd12;
    ld.global.nc.f32 %f3, [%rd12];

    // Load nibble at k
    shr.u32 %r16, %r15, 1;
    cvt.u64.u32 %rd13, %r16;
    add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.u8 %r17, [%rd13];
    and.b32 %r18, %r15, 1;
    shl.b32 %r18, %r18, 2;
    shr.u32 %r17, %r17, %r18;
    and.b32 %r17, %r17, 15;
    cvt.u64.u32 %rd14, %r17;
    shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, s_e2m1;
    add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f4, [%rd15];     // e2m1_val

    // Unscaled product + warp reduction across all 32 elements of this UE8M0 block
    mul.rn.f32 %f5, %f4, %f3;
    shfl.sync.bfly.b32 %f6, %f5, 16, 0x1f, 0xffffffff; add.rn.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  8, 0x1f, 0xffffffff; add.rn.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  4, 0x1f, 0xffffffff; add.rn.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  2, 0x1f, 0xffffffff; add.rn.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5,  1, 0x1f, 0xffffffff; add.rn.f32 %f5, %f5, %f6;

    // 32x UE8M0 scale factoring: ONLY lane 0 loads 1 UE8M0 byte & executes 1 FMA!
    setp.eq.u32 %p2, %r7, 0;
    @!%p2 bra MU32_NEXT_BLK;
    cvt.u64.u32 %rd16, %r14;
    add.u64 %rd16, %rd11, %rd16;
    ld.global.nc.u8 %r19, [%rd16];
    shl.b32 %r20, %r19, 23;
    setp.eq.u32 %p3, %r19, 0;   selp.u32 %r20, 0x00400000, %r20, %p3;
    setp.ge.u32 %p4, %r19, 255; selp.u32 %r20, 0, %r20, %p4;
    mov.b32 %f7, %r20;
    fma.rn.f32 %f2, %f5, %f7, %f2;

MU32_NEXT_BLK:
    add.u32 %r14, %r14, 1;
    bra MU32_BLK;

MU32_DONE:
    setp.ne.u32 %p2, %r7, 0;
    @%p2 bra MU32_EXIT;
    // ReLU^2(acc) = max(+0.0, acc)^2
    max.f32 %f2, %f2, 0f00000000;
    mul.rn.f32 %f2, %f2, %f2;
    mul.wide.u32 %rd17, %r9, %r4;
    cvt.u64.u32 %rd18, %r8;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd4, %rd17;
    st.global.f32 [%rd17], %f2;

MU32_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_mxfp4_relu2_zero_skip_down_f32
//    0-ULP Zero-Requantization [I, H]-Transposed ReLU^2 Zero-Skip + 32x UE8M0
//    Scale-Factored MXFP4 down_proj!
//    Weight layouts (exact same byte counts as [E, H, I/2] & [E, H, I/32], 0 requant):
//      p_w_q_t: [E, I, H/2]   U8 (byte [e, i, h>>1] packs nibble for (h&~1) in lo, (h|1) in hi)
//      p_w_s_t: [E, I/32, H]  U8 (byte [e, blk, h] = exact UE8M0 scale of block blk for output h)
//    When p_zero_skip != 0: skips 100% of W_q_t loads for every neuron i where mid[i] == 0.0,
//    and skips W_s_t load for any 32-neuron block where all 32 activations are 0.0!
//    When p_zero_skip == 0: dense reference executing the exact same block-32 accumulation.
//    Proved 0-ULP bitwise identical (Lean 4 Theorem 3a/3b/3c)!
//    Grid:  (ceil(H / 128), M * K, 1)
//    Block: (128, 1, 1)
// ============================================================================
.visible .entry blocks_mxfp4_relu2_zero_skip_down_f32(
    .param .u64 p_mid,
    .param .u64 p_w_q_t,
    .param .u64 p_w_s_t,
    .param .u64 p_eids,
    .param .u64 p_out,
    .param .u32 p_inter,
    .param .u32 p_h,
    .param .u32 p_zero_skip
)
{
    .shared .f32 s_e2m1_d[16];
    .reg .pred %p<7>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<22>;
    .reg .f32  %f<10>;

    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra MZD_SYNC0;
    and.b32 %r1, %r0, 7;
    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p1, %r1, 1; selp.f32 %f0, 0f3F000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 2; selp.f32 %f0, 0f3F800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 3; selp.f32 %f0, 0f3FC00000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 4; selp.f32 %f0, 0f40000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 5; selp.f32 %f0, 0f40400000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 6; selp.f32 %f0, 0f40800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 7; selp.f32 %f0, 0f40C00000, %f0, %p1;
    and.b32 %r2, %r0, 8;
    setp.ne.u32 %p1, %r2, 0;
    neg.f32 %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    cvt.u64.u32 %rd0, %r0;
    shl.b64 %rd0, %rd0, 2;
    mov.u64 %rd1, s_e2m1_d;
    add.u64 %rd1, %rd1, %rd0;
    st.shared.f32 [%rd1], %f0;
MZD_SYNC0:
    bar.sync 0;

    ld.param.u64 %rd0, [p_mid];
    ld.param.u64 %rd1, [p_w_q_t];
    ld.param.u64 %rd2, [p_w_s_t];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r3,  [p_inter];
    ld.param.u32 %r4,  [p_h];
    ld.param.u32 %r5,  [p_zero_skip];

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 7;
    add.u32 %r6, %r6, %r0;          // h = ctaid.x * 128 + tid.x
    setp.ge.u32 %p0, %r6, %r4;
    @%p0 bra MZD_EXIT;

    mov.u32 %r7, %ctaid.y;          // pair_idx = tok * K + slot
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd3, %rd5;
    ld.global.nc.u32 %r8, [%rd5];   // eid

    // mid_row = p_mid + pair_idx * I * 4
    mul.wide.u32 %rd6, %r7, %r3;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;

    // Weight base for expert eid:
    //   q_base = p_w_q_t + eid * I * (H/2) + (h >> 1)
    //   s_base = p_w_s_t + eid * (I/32) * H + h
    shr.u32 %r9, %r4, 1;            // H / 2 (row stride in q_t)
    shr.u32 %r10, %r3, 5;           // num_blks = I / 32
    shr.u32 %r11, %r6, 1;           // h >> 1
    and.b32 %r12, %r6, 1;
    shl.b32 %r12, %r12, 2;          // nib_shift = (h & 1) * 4

    mul.wide.u32 %rd7, %r8, %r3;
    cvt.u64.u32 %rd8, %r9;
    mul.lo.u64 %rd7, %rd7, %rd8;
    cvt.u64.u32 %rd9, %r11;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd7, %rd1, %rd7;       // q_col_ptr (stride = H/2 per i)

    mul.wide.u32 %rd10, %r8, %r10;
    cvt.u64.u32 %rd11, %r4;
    mul.lo.u64 %rd10, %rd10, %rd11;
    cvt.u64.u32 %rd12, %r6;
    add.u64 %rd10, %rd10, %rd12;
    add.u64 %rd10, %rd2, %rd10;     // s_col_ptr (stride = H per blk)

    cvt.u64.u32 %rd13, %r9;         // q_stride = H/2
    cvt.u64.u32 %rd14, %r4;         // s_stride = H

    setp.ne.u32 %p6, %r5, 0;        // do_zero_skip
    mov.f32 %f2, 0f00000000;        // acc = +0.0
    mov.u32 %r13, 0;                // blk in 0..num_blks-1

MZD_BLK:
    setp.ge.u32 %p1, %r13, %r10;
    @%p1 bra MZD_STORE;

    mov.f32 %f3, 0f00000000;        // blk_sum = +0.0
    mov.u32 %r14, 0;                // had_nz = 0
    shl.b32 %r15, %r13, 5;          // i = blk * 32
    mov.u32 %r16, 0;                // r in 0..31

MZD_INNER:
    setp.ge.u32 %p2, %r16, 32;
    @%p2 bra MZD_BLK_END;

    add.u32 %r17, %r15, %r16;       // i = blk*32 + r
    cvt.u64.u32 %rd15, %r17;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd6, %rd15;
    ld.global.nc.f32 %f4, [%rd15];  // act = mid[i]

    // 0-ULP Zero-Skip branch: if do_zero_skip && act == +0.0, skip ALL weight loads!
    @!%p6 bra MZD_DO_LD;
    setp.eq.f32 %p3, %f4, 0f00000000;
    @%p3 bra MZD_NEXT_R;

MZD_DO_LD:
    mov.u32 %r14, 1;
    cvt.u64.u32 %rd16, %r17;
    mul.lo.u64 %rd16, %rd16, %rd13;
    add.u64 %rd16, %rd7, %rd16;
    ld.global.nc.u8 %r18, [%rd16];
    shr.u32 %r18, %r18, %r12;
    and.b32 %r18, %r18, 15;
    cvt.u64.u32 %rd17, %r18;
    shl.b64 %rd17, %rd17, 2;
    mov.u64 %rd18, s_e2m1_d;
    add.u64 %rd18, %rd18, %rd17;
    ld.shared.f32 %f5, [%rd18];
    fma.rn.f32 %f3, %f5, %f4, %f3;

MZD_NEXT_R:
    add.u32 %r16, %r16, 1;
    bra MZD_INNER;

MZD_BLK_END:
    // Skip UE8M0 scale load when all 32 neurons in this block were zero!
    @!%p6 bra MZD_DO_SCALE;
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra MZD_NEXT_BLK;

MZD_DO_SCALE:
    cvt.u64.u32 %rd19, %r13;
    mul.lo.u64 %rd19, %rd19, %rd14;
    add.u64 %rd19, %rd10, %rd19;
    ld.global.nc.u8 %r19, [%rd19];
    shl.b32 %r20, %r19, 23;
    setp.eq.u32 %p4, %r19, 0;   selp.u32 %r20, 0x00400000, %r20, %p4;
    setp.ge.u32 %p5, %r19, 255; selp.u32 %r20, 0, %r20, %p5;
    mov.b32 %f6, %r20;
    fma.rn.f32 %f2, %f3, %f6, %f2;

MZD_NEXT_BLK:
    add.u32 %r13, %r13, 1;
    bra MZD_BLK;

MZD_STORE:
    mul.wide.u32 %rd20, %r7, %r4;
    cvt.u64.u32 %rd21, %r6;
    add.u64 %rd20, %rd20, %rd21;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd4, %rd20;
    st.global.f32 [%rd20], %f2;

MZD_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_ergo_post_expert_norm_inplace_f32
//    Per-expert F32 RMSNorm applied in-place to each routed (tok, slot) output:
//      out[pair, j] = (out[pair, j] / sqrt(mean(out[pair, :]^2) + eps)) * scale[eid, j]
//    Grid:  (M * K, 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_ergo_post_expert_norm_inplace_f32(
    .param .u64 p_exp_out,
    .param .u64 p_exp_norm_scale,
    .param .u64 p_eids,
    .param .u32 p_h,
    .param .f32 p_eps
)
{
    .shared .f32 smem_pen[8];
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<12>;

    ld.param.u64 %rd0, [p_exp_out];
    ld.param.u64 %rd1, [p_exp_norm_scale];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u32 %r0,  [p_h];
    ld.param.f32 %f0,  [p_eps];

    mov.u32 %r1, %ctaid.x;          // pair_idx
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;            // warp
    and.b32 %r4, %r2, 31;           // lane

    cvt.u64.u32 %rd3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd2, %rd3;
    ld.global.nc.u32 %r5, [%rd3];   // eid

    mul.wide.u32 %rd4, %r1, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;       // row_ptr

    mul.wide.u32 %rd5, %r5, %r0;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd1, %rd5;       // scale_ptr[eid]

    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, %r2;
EPN_SUM:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra EPN_WARP;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r6, %r6, 256;
    bra EPN_SUM;

EPN_WARP:
    shfl.sync.bfly.b32 %f3, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f3, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f3;

    setp.eq.u32 %p1, %r4, 0;
    @!%p1 bra EPN_S1;
    cvt.u64.u32 %rd6, %r3;
    shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, smem_pen;
    add.u64 %rd7, %rd7, %rd6;
    st.shared.f32 [%rd7], %f1;
EPN_S1:
    bar.sync 0;

    setp.eq.u32 %p2, %r2, 0;
    @!%p2 bra EPN_S2;
    mov.u64 %rd7, smem_pen;
    ld.shared.f32 %f4, [%rd7 + 0];
    ld.shared.f32 %f5, [%rd7 + 4];
    add.rn.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [%rd7 + 8];
    ld.shared.f32 %f7, [%rd7 + 12];
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f4, %f4, %f6;
    ld.shared.f32 %f6, [%rd7 + 16];
    ld.shared.f32 %f7, [%rd7 + 20];
    add.rn.f32 %f6, %f6, %f7;
    ld.shared.f32 %f8, [%rd7 + 24];
    ld.shared.f32 %f9, [%rd7 + 28];
    add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f6, %f6, %f8;
    add.rn.f32 %f4, %f4, %f6;
    cvt.rn.f32.u32 %f5, %r0;
    div.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f4, %f4, %f0;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f4, 0f3F800000, %f4;
    st.shared.f32 [%rd7 + 0], %f4;
EPN_S2:
    bar.sync 0;

    mov.u64 %rd7, smem_pen;
    ld.shared.f32 %f10, [%rd7 + 0];

    mov.u32 %r6, %r2;
EPN_OUT:
    setp.ge.u32 %p3, %r6, %r0;
    @%p3 bra EPN_EXIT;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd8, %rd4, %rd6;
    ld.global.f32 %f2, [%rd8];
    add.u64 %rd9, %rd5, %rd6;
    ld.global.nc.f32 %f3, [%rd9];
    mul.rn.f32 %f2, %f2, %f10;
    mul.rn.f32 %f2, %f2, %f3;
    st.global.f32 [%rd8], %f2;
    add.u32 %r6, %r6, 256;
    bra EPN_OUT;

EPN_EXIT:
    ret;
}

// ============================================================================
// 7. blocks_ergo_weighted_reduce_k_f32
//    Canonical ascending slot-order combine (0-ULP across B=1..N and G=1..8):
//      out[tok, h] = sum_{k=0..K-1} (ewts[tok, k] * exp_out[tok, k, h])
//                    + (has_shared ? shared[tok, h] : 0)
//    Grid:  (ceil(H / 256), M, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_ergo_weighted_reduce_k_f32(
    .param .u64 p_exp_out,
    .param .u64 p_ewts,
    .param .u64 p_shared,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .u32 p_top_k,
    .param .u32 p_has_shared
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_exp_out];
    ld.param.u64 %rd1, [p_ewts];
    ld.param.u64 %rd2, [p_shared];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_h];
    ld.param.u32 %r1,  [p_top_k];
    ld.param.u32 %r2,  [p_has_shared];

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;          // h
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra EWR_EXIT;

    mov.u32 %r5, %ctaid.y;          // tok
    mul.wide.u32 %rd4, %r5, %r1;    // tok * K
    shl.b64 %rd5, %rd4, 2;
    add.u64 %rd5, %rd1, %rd5;       // ewts[tok, 0]

    cvt.u64.u32 %rd6, %r0;
    mul.lo.u64 %rd7, %rd4, %rd6;
    cvt.u64.u32 %rd8, %r3;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;       // exp_out[tok, 0, h]
    shl.b64 %rd9, %rd6, 2;          // stride = H * 4

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
EWR_K:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra EWR_SH;
    cvt.u64.u32 %rd10, %r6;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd5, %rd10;
    ld.global.nc.f32 %f1, [%rd11];  // w_k
    ld.global.nc.f32 %f2, [%rd7];   // y_k
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u64 %rd7, %rd7, %rd9;
    add.u32 %r6, %r6, 1;
    bra EWR_K;

EWR_SH:
    mul.wide.u32 %rd12, %r5, %r0;
    add.u64 %rd12, %rd12, %rd8;
    shl.b64 %rd12, %rd12, 2;
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra EWR_ST;
    add.u64 %rd13, %rd2, %rd12;
    ld.global.nc.f32 %f3, [%rd13];
    add.rn.f32 %f0, %f0, %f3;

EWR_ST:
    add.u64 %rd13, %rd3, %rd12;
    st.global.f32 [%rd13], %f0;

EWR_EXIT:
    ret;
}

// ============================================================================
// 8. blocks_t8_splitk_bf16_gemm_f32
//    T_8 Canonical Split-K BF16 GEMM (Lean 4 Theorem 1a-1d):
//    Computes partial chunk `c_local in 0..num_chunks-1`, corresponding to
//    global K-slice `c_global = chunk_offset + c_local` (out of 8 total slices):
//      k_begin = (c_global * K_total) / 8
//      k_end   = ((c_global + 1) * K_total) / 8
//    Note: x and W are passed as the rank-local slice covering `chunk_offset..chunk_offset+num_chunks`,
//    so local index `k_loc = k - base_k` accesses rank-local buffers `x[row, k_loc]` and
//    `W[n, k_loc]` with stride `K_local`!
//    Grid:  (ceil(N / 4), M, num_chunks)    // 4 warps/CTA = 4 output columns
//    Block: (128, 1, 1)
//    Accumulates strictly in canonical lane-ordered warp reduction -> 0-ULP G=1==G=2==G=4==G=8!
// ============================================================================
.visible .entry blocks_t8_splitk_bf16_gemm_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_partials,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k_local,
    .param .u32 p_k_total,
    .param .u32 p_chunk_offset
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<22>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_partials];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k_local];
    ld.param.u32 %r3,  [p_k_total];
    ld.param.u32 %r4,  [p_chunk_offset];

    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r5, 5;            // warp in 0..3
    and.b32 %r7, %r5, 31;           // lane in 0..31
    mov.u32 %r8, %ctaid.x;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r6;          // col n
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra T8G_EXIT;

    mov.u32 %r9,  %ctaid.y;         // row m
    mov.u32 %r10, %ctaid.z;         // c_local
    add.u32 %r11, %r4, %r10;        // c_global in 0..7

    // base_k = (chunk_offset * K_total) / 8
    mul.lo.u32 %r12, %r4, %r3;
    shr.u32 %r12, %r12, 3;
    // k_begin = (c_global * K_total) / 8 - base_k
    mul.lo.u32 %r13, %r11, %r3;
    shr.u32 %r13, %r13, 3;
    sub.u32 %r13, %r13, %r12;
    // k_end = ((c_global + 1) * K_total) / 8 - base_k
    add.u32 %r14, %r11, 1;
    mul.lo.u32 %r14, %r14, %r3;
    shr.u32 %r14, %r14, 3;
    sub.u32 %r14, %r14, %r12;

    mul.wide.u32 %rd3, %r9, %r2;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // x_row

    mul.wide.u32 %rd4, %r8, %r2;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd4, %rd1, %rd4;       // w_row

    mov.f32 %f0, 0f00000000;
    add.u32 %r15, %r13, %r7;        // k = k_begin + lane
T8G_LOOP:
    setp.ge.u32 %p1, %r15, %r14;
    @%p1 bra T8G_RED;
    cvt.u64.u32 %rd5, %r15;
    shl.b64 %rd6, %rd5, 2;
    add.u64 %rd7, %rd3, %rd6;
    ld.global.nc.f32 %f1, [%rd7];
    shl.b64 %rd8, %rd5, 1;
    add.u64 %rd9, %rd4, %rd8;
    ld.global.nc.u16 %r16, [%rd9];
    shl.b32 %r16, %r16, 16;
    mov.b32 %f2, %r16;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r15, %r15, 32;
    bra T8G_LOOP;

T8G_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r7, 0;
    @%p2 bra T8G_EXIT;

    // partials[(c_local * M + row) * N + col]
    mul.wide.u32 %rd10, %r10, %r0;
    cvt.u64.u32 %rd11, %r9;
    add.u64 %rd10, %rd10, %rd11;
    cvt.u64.u32 %rd12, %r1;
    mul.lo.u64 %rd10, %rd10, %rd12;
    cvt.u64.u32 %rd13, %r8;
    add.u64 %rd10, %rd10, %rd13;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;
    st.global.f32 [%rd10], %f0;

T8G_EXIT:
    ret;
}

// ============================================================================
// 9. blocks_t8_reduce_tree_f32
//    Exact balanced binary tree reduction over `count in {1, 2, 4, 8}` contiguous
//    partial slabs of length `total_elems` (`((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))`).
//    Grid:  (ceil(total_elems / 256), 1, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_t8_reduce_tree_f32(
    .param .u64 p_partials,
    .param .u64 p_out,
    .param .u32 p_total_elems,
    .param .u32 p_count
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<4>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_partials];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_total_elems];
    ld.param.u32 %r1,  [p_count];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 8;
    mov.u32 %r3, %tid.x;
    add.u32 %r2, %r2, %r3;          // idx
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra T8R_EXIT;

    cvt.u64.u32 %rd2, %r2;
    shl.b64 %rd2, %rd2, 2;          // idx * 4
    cvt.u64.u32 %rd3, %r0;
    shl.b64 %rd3, %rd3, 2;          // stride = total_elems * 4
    add.u64 %rd4, %rd0, %rd2;       // &p[0][idx]
    ld.global.nc.f32 %f0, [%rd4];

    setp.eq.u32 %p1, %r1, 1;
    @%p1 bra T8R_ST;

    add.u64 %rd5, %rd4, %rd3;
    ld.global.nc.f32 %f1, [%rd5];
    add.rn.f32 %f0, %f0, %f1;       // p0 + p1
    setp.eq.u32 %p2, %r1, 2;
    @%p2 bra T8R_ST;

    add.u64 %rd6, %rd5, %rd3;
    ld.global.nc.f32 %f2, [%rd6];
    add.u64 %rd7, %rd6, %rd3;
    ld.global.nc.f32 %f3, [%rd7];
    add.rn.f32 %f2, %f2, %f3;       // p2 + p3
    add.rn.f32 %f0, %f0, %f2;       // (p0+p1) + (p2+p3)
    setp.eq.u32 %p3, %r1, 4;
    @%p3 bra T8R_ST;

    // count == 8: right subtree ((p4+p5) + (p6+p7))
    add.u64 %rd8,  %rd7,  %rd3;
    ld.global.nc.f32 %f4, [%rd8];
    add.u64 %rd9,  %rd8,  %rd3;
    ld.global.nc.f32 %f5, [%rd9];
    add.rn.f32 %f4, %f4, %f5;       // p4 + p5
    add.u64 %rd10, %rd9,  %rd3;
    ld.global.nc.f32 %f6, [%rd10];
    add.u64 %rd11, %rd10, %rd3;
    ld.global.nc.f32 %f7, [%rd11];
    add.rn.f32 %f6, %f6, %f7;       // p6 + p7
    add.rn.f32 %f4, %f4, %f6;       // (p4+p5) + (p6+p7)
    add.rn.f32 %f0, %f0, %f4;       // ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))

T8R_ST:
    add.u64 %rd11, %rd1, %rd2;
    st.global.f32 [%rd11], %f0;

T8R_EXIT:
    ret;
}

// ============================================================================
// 10. blocks_vocab_tp_argmax_local_f32
//     Computes deterministic local argmax over a vocab shard `[vocab_offset, vocab_offset + shard_v)`
//     (lowest global token ID wins exact ties -> 0-ULP G=1==G=2==G=4==G=8!).
//     Grid:  (M, 1, 1)
//     Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_vocab_tp_argmax_local_f32(
    .param .u64 p_logits,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_shard_v,
    .param .u32 p_vocab_offset
)
{
    .shared .f32 s_val[256];
    .shared .u32 s_idx[256];
    .reg .pred %p<5>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_out_val];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u32 %r0,  [p_shard_v];
    ld.param.u32 %r1,  [p_vocab_offset];

    mov.u32 %r2, %ctaid.x;          // row
    mov.u32 %r3, %tid.x;            // tid in 0..255
    mul.wide.u32 %rd3, %r2, %r0;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;       // logits[row]

    mov.f32 %f0, 0fFF800000;        // -inf
    mov.u32 %r4, 0xFFFFFFFF;        // best_global_id

    mov.u32 %r5, %r3;
VAM_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra VAM_ST_SH;
    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.nc.f32 %f1, [%rd4];
    add.u32 %r6, %r1, %r5;          // global_id
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p2, %f1, %f0;
    setp.lt.u32 %p3, %r6, %r4;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    add.u32 %r5, %r5, 256;
    bra VAM_LOOP;

VAM_ST_SH:
    cvt.u64.u32 %rd5, %r3;
    shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_val; add.u64 %rd6, %rd6, %rd5; st.shared.f32 [%rd6], %f0;
    mov.u64 %rd7, s_idx; add.u64 %rd7, %rd7, %rd5; st.shared.u32 [%rd7], %r4;
    bar.sync 0;

    // Tree reduction 256 -> 1
    mov.u32 %r7, 128;
VAM_RED:
    setp.eq.u32 %p0, %r7, 0;
    @%p0 bra VAM_OUT;
    setp.lt.u32 %p4, %r3, %r7;
    @!%p4 bra VAM_RSYNC;
    add.u32 %r8, %r3, %r7;
    cvt.u64.u32 %rd4, %r8;
    shl.b64 %rd4, %rd4, 2;
    mov.u64 %rd6, s_val; add.u64 %rd6, %rd6, %rd4; ld.shared.f32 %f1, [%rd6];
    mov.u64 %rd7, s_idx; add.u64 %rd7, %rd7, %rd4; ld.shared.u32 %r6, [%rd7];
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p2, %f1, %f0;
    setp.lt.u32 %p3, %r6, %r4;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r4, %r6, %r4, %p1;
    mov.u64 %rd6, s_val; add.u64 %rd6, %rd6, %rd5; st.shared.f32 [%rd6], %f0;
    mov.u64 %rd7, s_idx; add.u64 %rd7, %rd7, %rd5; st.shared.u32 [%rd7], %r4;
VAM_RSYNC:
    bar.sync 0;
    shr.u32 %r7, %r7, 1;
    bra VAM_RED;

VAM_OUT:
    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra VAM_EXIT;
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd6, %rd1, %rd4; st.global.f32 [%rd6], %f0;
    add.u64 %rd7, %rd2, %rd4; st.global.u32 [%rd7], %r4;

VAM_EXIT:
    ret;
}

// ============================================================================
// 11. blocks_vocab_tp_argmax_reduce_f32
//     Reduces `world <= 8` rank `(val, global_id)` pairs per row (<= 64 B/row)
//     deterministically (lowest global token ID wins exact ties).
//     Grid:  (M, 1, 1)
//     Block: (1, 1, 1)
// ============================================================================
.visible .entry blocks_vocab_tp_argmax_reduce_f32(
    .param .u64 p_rank_vals,
    .param .u64 p_rank_idxs,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_world
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<3>;

    ld.param.u64 %rd0, [p_rank_vals];
    ld.param.u64 %rd1, [p_rank_idxs];
    ld.param.u64 %rd2, [p_out_val];
    ld.param.u64 %rd3, [p_out_idx];
    ld.param.u32 %r0,  [p_world];

    mov.u32 %r1, %ctaid.x;          // row
    mul.wide.u32 %rd4, %r1, %r0;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd1, %rd4;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r2, 0xFFFFFFFF;
    mov.u32 %r3, 0;
VAR_LOOP:
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra VAR_ST;
    cvt.u64.u32 %rd7, %r3;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd4, %rd5, %rd7; ld.global.nc.f32 %f1, [%rd4];
    add.u64 %rd4, %rd6, %rd7; ld.global.nc.u32 %r4, [%rd4];
    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p2, %f1, %f0;
    setp.lt.u32 %p3, %r4, %r2;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r2, %r4, %r2, %p1;
    add.u32 %r3, %r3, 1;
    bra VAR_LOOP;

VAR_ST:
    cvt.u64.u32 %rd7, %r1;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd4, %rd2, %rd7; st.global.f32 [%rd4], %f0;
    add.u64 %rd4, %rd3, %rd7; st.global.u32 [%rd4], %r2;
    ret;
}
"#;
