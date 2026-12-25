//! Hand-crafted NVIDIA PTX 8.0 Transformer & Hybrid MoE Kernels (`ptx_ops.rs`).
//!
//! Pure ASCII PTX compiled natively by NVIDIA's driver JIT (SM80-SM120):
//! 1. `rmsnorm_f32`         - Warp-parallel RMSNorm across batch_k tokens.
//! 2. `swiglu_mul_f32`      - Fused SiLU(gate) * up using 1-cycle hardware `ex2.approx.f32`.
//! 3. `weighted_accum_f32`  - Fused `dst[i] += weight * src[i]` (MoE expert combine & residuals).
//! 4. `rope_apply_f32`      - In-place RoPE (automatically skipped for NoPE models like Kimi K3.1).
//! 5. `gqa_attn_decode_f32` - Online-softmax Grouped-Query Attention decode (1 warp/head).
//! 6. `kda_delta_step_f32`  - Kimi K3.1 Kimi Delta Attention (KDA) O(1)-memory recurrent update!

pub const COCOON_NV_OPS_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. rmsnorm_f32: grid_x = batch_k, block_x = 128 (4 warps)
//    out[b, i] = x[b, i] * rsqrt(mean(x[b]^2) + eps) * w[i]
// ============================================================================
.visible .entry rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f9, [p_eps];

    mov.u32 %r1, %ctaid.x;        // batch token b
    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp_id 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31

    mul.wide.u32 %rd3, %r1, %r0;
    shl.b64 %rd3, %rd3, 2;        // batch byte offset
    add.u64 %rd4, %rd0, %rd3;     // x_row
    add.u64 %rd5, %rd2, %rd3;     // out_row

    mov.f32 %f0, 0.0;             // partial sum_sq
    mov.u32 %r5, %r2;             // idx = tid

L_RMS_SUM:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_RMS_REDUCE;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.nc.f32 %f1, [%rd7];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r5, %r5, 128;
    bra L_RMS_SUM;

L_RMS_REDUCE:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;

    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_RMS_SYNC;
    mov.u64 %rd10, s_warp;
    cvt.u64.u32 %rd11, %r3;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd10, %rd10, %rd11;
    st.shared.f32 [%rd10], %f0;

L_RMS_SYNC:
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp];
    ld.shared.f32 %f4, [s_warp + 4];
    ld.shared.f32 %f5, [s_warp + 8];
    ld.shared.f32 %f6, [s_warp + 12];
    add.f32 %f3, %f3, %f4;
    add.f32 %f5, %f5, %f6;
    add.f32 %f3, %f3, %f5;        // total sum_sq

    cvt.rn.f32.u32 %f7, %r0;
    rcp.approx.f32 %f7, %f7;
    fma.rn.f32 %f8, %f3, %f7, %f9; // mean_sq + eps
    rsqrt.approx.f32 %f8, %f8;     // inv_rms

    mov.u32 %r5, %r2;
L_RMS_WRITE:
    setp.ge.u32 %p2, %r5, %r0;
    @%p2 bra L_RMS_EXIT;
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    add.u64 %rd9, %rd5, %rd6;
    ld.global.nc.f32 %f1, [%rd7];
    ld.global.nc.f32 %f2, [%rd8];
    mul.f32 %f1, %f1, %f8;
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd9], %f1;
    add.u32 %r5, %r5, 128;
    bra L_RMS_WRITE;

L_RMS_EXIT:
    ret;
}

// ============================================================================
// 2. swiglu_mul_f32: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
// ============================================================================
.visible .entry swiglu_mul_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SWI_EXIT;

    cvt.u64.u32 %rd3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;

    ld.global.nc.f32 %f0, [%rd4];     // g
    ld.global.nc.f32 %f1, [%rd5];     // u
    // exp(-g) = 2^(-g * log2(e)), -log2(e) = -1.4426950408889634
    mul.f32 %f2, %f0, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    rcp.approx.f32 %f4, %f3;          // sigmoid(g)
    mul.f32 %f5, %f0, %f4;            // silu(g)
    mul.f32 %f6, %f5, %f1;            // silu(g) * u
    st.global.f32 [%rd6], %f6;

L_SWI_EXIT:
    ret;
}

// ============================================================================
// 3. weighted_accum_f32: dst[i] += weight * src[i]
// ============================================================================
.visible .entry weighted_accum_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_weight,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.f32 %f0, [p_weight];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_ACC_EXIT;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;

    ld.global.f32 %f1, [%rd3];
    ld.global.nc.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f0, %f1;
    st.global.f32 [%rd3], %f1;

L_ACC_EXIT:
    ret;
}

// ============================================================================
// 4. rope_apply_f32: in-place RoPE on [num_heads, head_dim] for token position `pos`
//    Each thread rotates one pair (2*j, 2*j + 1) inside a head.
// ============================================================================
.visible .entry rope_apply_f32(
    .param .u64 p_vec,
    .param .u32 p_pos,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u32 %r0, [p_pos];
    ld.param.u32 %r1, [p_num_heads];
    ld.param.u32 %r2, [p_head_dim];

    shr.u32 %r3, %r2, 1;          // half_dim = head_dim / 2
    mul.lo.u32 %r4, %r1, %r3;     // total pairs

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra L_ROPE_EXIT;

    div.u32 %r8, %r5, %r3;        // head_id
    rem.u32 %r9, %r5, %r3;        // pair_id j in 0..half_dim

    // freq = 10000^(-2*j / head_dim) = 2^(-2*j / head_dim * log2(10000))
    // log2(10000) = 13.287712379549449 -> -2 * log2(10000) = -26.57542476
    cvt.rn.f32.u32 %f0, %r9;
    cvt.rn.f32.u32 %f1, %r2;
    rcp.approx.f32 %f1, %f1;
    mul.f32 %f2, %f0, %f1;
    mul.f32 %f2, %f2, 0fC1D49A78; // -26.57542476
    ex2.approx.f32 %f3, %f2;
    cvt.rn.f32.u32 %f4, %r0;      // pos
    mul.f32 %f5, %f4, %f3;        // theta = pos * freq
    cos.approx.f32 %f6, %f5;
    sin.approx.f32 %f7, %f5;

    // index0 = head_id * head_dim + 2*j
    mul.lo.u32 %r6, %r8, %r2;
    shl.b32 %r7, %r9, 1;
    add.u32 %r6, %r6, %r7;
    cvt.u64.u32 %rd1, %r6;
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;

    ld.global.f32 %f8, [%rd2];
    ld.global.f32 %f9, [%rd2 + 4];
    mul.f32 %f10, %f8, %f6;
    fma.rn.f32 %f10, %f9, %f7, 0.0; // temp
    neg.f32 %f11, %f7;
    fma.rn.f32 %f10, %f8, %f6, 0.0;
    fma.rn.f32 %f10, %f9, %f11, %f10; // x0*cos - x1*sin
    mul.f32 %f11, %f8, %f7;
    fma.rn.f32 %f11, %f9, %f6, %f11;  // x0*sin + x1*cos

    st.global.f32 [%rd2], %f10;
    st.global.f32 [%rd2 + 4], %f11;

L_ROPE_EXIT:
    ret;
}

// ============================================================================
// 5. gqa_attn_decode_f32: 1 warp per query head (grid_x = num_heads, block_x = 32)
//    Supports head_dim <= 128 (4 elems/lane: lane, lane+32, lane+64, lane+96).
//    Computes exact online-softmax GQA:
//    out[h] = sum_{t < seq_len} softmax(Q[h].K[kv_h, t] * inv_sqrt_d) * V[kv_h, t]
// ============================================================================
.visible .entry gqa_attn_decode_f32(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_out,
    .param .u32 p_seq_len,
    .param .u32 p_num_heads,
    .param .u32 p_num_kv_heads,
    .param .u32 p_head_dim,
    .param .f32 p_inv_sqrt_d
)
{
    .reg .pred %p<6>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_cache];
    ld.param.u64 %rd2, [p_v_cache];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_seq_len];
    ld.param.u32 %r1, [p_num_heads];
    ld.param.u32 %r2, [p_num_kv_heads];
    ld.param.u32 %r3, [p_head_dim];
    ld.param.f32 %f24, [p_inv_sqrt_d];

    mov.u32 %r4, %ctaid.x;        // head h
    mov.u32 %r5, %tid.x;          // lane 0..31
    div.u32 %r6, %r1, %r2;        // gqa_group = num_heads / num_kv_heads
    div.u32 %r7, %r4, %r6;        // kv_head

    mul.lo.u32 %r8, %r4, %r3;     // q head offset
    add.u32 %r9, %r8, %r5;        // q elem0
    cvt.u64.u32 %rd4, %r9;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;

    setp.lt.u32 %p0, %r5, %r3;
    add.u32 %r10, %r5, 32;
    setp.lt.u32 %p1, %r10, %r3;
    add.u32 %r14, %r5, 64;
    setp.lt.u32 %p2, %r14, %r3;
    add.u32 %r15, %r5, 96;
    setp.lt.u32 %p3, %r15, %r3;

    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    @%p0 ld.global.nc.f32 %f0, [%rd5];
    @%p1 ld.global.nc.f32 %f1, [%rd5 + 128];
    @%p2 ld.global.nc.f32 %f2, [%rd5 + 256];
    @%p3 ld.global.nc.f32 %f3, [%rd5 + 384];

    // Online softmax state: acc0..acc3 = 0, m = -inf, l = 0
    mov.f32 %f4, 0.0;
    mov.f32 %f5, 0.0;
    mov.f32 %f6, 0.0;
    mov.f32 %f7, 0.0;
    mov.f32 %f8, 0fFF800000;      // -inf
    mov.f32 %f9, 0.0;             // l_sum

    // kv stride per token = num_kv_heads * head_dim * 4
    mul.lo.u32 %r11, %r2, %r3;
    cvt.u64.u32 %rd6, %r11;
    shl.b64 %rd6, %rd6, 2;        // tok_stride_bytes

    mul.lo.u32 %r12, %r7, %r3;
    add.u32 %r12, %r12, %r5;
    cvt.u64.u32 %rd7, %r12;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd1, %rd7;     // k_ptr
    add.u64 %rd9, %rd2, %rd7;     // v_ptr

    mov.u32 %r13, 0;              // t = 0
L_GQA_LOOP:
    setp.ge.u32 %p4, %r13, %r0;
    @%p4 bra L_GQA_FINAL;

    mov.f32 %f10, 0.0;
    mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0;
    mov.f32 %f13, 0.0;
    @%p0 ld.global.nc.f32 %f10, [%rd8];
    @%p1 ld.global.nc.f32 %f11, [%rd8 + 128];
    @%p2 ld.global.nc.f32 %f12, [%rd8 + 256];
    @%p3 ld.global.nc.f32 %f13, [%rd8 + 384];

    mul.f32 %f14, %f0, %f10;
    fma.rn.f32 %f14, %f1, %f11, %f14;
    fma.rn.f32 %f14, %f2, %f12, %f14;
    fma.rn.f32 %f14, %f3, %f13, %f14;

    // Warp reduce dot product
    shfl.sync.bfly.b32 %f15, %f14, 16, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  8, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  4, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  2, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  1, 0x1f, 0xffffffff; add.f32 %f14, %f14, %f15;
    mul.f32 %f14, %f14, %f24;     // score = dot * inv_sqrt_d

    // Online softmax update
    max.f32 %f16, %f8, %f14;      // m_new
    sub.f32 %f17, %f8, %f16;      // m_old - m_new
    mul.f32 %f17, %f17, 0f3FB8AA3B;
    ex2.approx.f32 %f18, %f17;    // alpha = exp(m_old - m_new)

    sub.f32 %f19, %f14, %f16;     // score - m_new
    mul.f32 %f19, %f19, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f19;    // w = exp(score - m_new)

    fma.rn.f32 %f9, %f9, %f18, %f20; // l_new = l*alpha + w
    mov.f32 %f8, %f16;               // m = m_new

    mov.f32 %f10, 0.0;
    mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0;
    mov.f32 %f13, 0.0;
    @%p0 ld.global.nc.f32 %f10, [%rd9];
    @%p1 ld.global.nc.f32 %f11, [%rd9 + 128];
    @%p2 ld.global.nc.f32 %f12, [%rd9 + 256];
    @%p3 ld.global.nc.f32 %f13, [%rd9 + 384];

    mul.f32 %f4, %f4, %f18; fma.rn.f32 %f4, %f10, %f20, %f4;
    mul.f32 %f5, %f5, %f18; fma.rn.f32 %f5, %f11, %f20, %f5;
    mul.f32 %f6, %f6, %f18; fma.rn.f32 %f6, %f12, %f20, %f6;
    mul.f32 %f7, %f7, %f18; fma.rn.f32 %f7, %f13, %f20, %f7;

    add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd9, %rd6;
    add.u32 %r13, %r13, 1;
    bra L_GQA_LOOP;

L_GQA_FINAL:
    rcp.approx.f32 %f21, %f9;
    mul.f32 %f4, %f4, %f21;
    mul.f32 %f5, %f5, %f21;
    mul.f32 %f6, %f6, %f21;
    mul.f32 %f7, %f7, %f21;

    add.u64 %rd10, %rd3, %rd4;
    @%p0 st.global.f32 [%rd10], %f4;
    @%p1 st.global.f32 [%rd10 + 128], %f5;
    @%p2 st.global.f32 [%rd10 + 256], %f6;
    @%p3 st.global.f32 [%rd10 + 384], %f7;
    ret;
}

// ============================================================================
// 6. kda_delta_step_f32: Kimi K3.1 Kimi Delta Attention (KDA) O(1) Recurrent Step!
//    grid_x = num_heads, block_x = head_dim (e.g. 64).
//    Thread `r` owns row `r` of head `h`'s [head_dim x head_dim] state matrix S:
//      1. pred_v[r] = sum_j S[r, j] * k[j]
//      2. delta[r]  = v[r] - pred_v[r]
//      3. S[r, j]   = decay * S[r, j] + delta[r] * k[j]
//      4. out[r]    = sum_j S[r, j] * q[j]
// ============================================================================
.visible .entry kda_delta_step_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_head_dim,
    .param .f32 p_decay
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_state];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0, [p_head_dim];
    ld.param.f32 %f9, [p_decay];

    mov.u32 %r1, %ctaid.x;        // head h
    mov.u32 %r2, %tid.x;          // row r in 0..head_dim
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_KDA_EXIT;

    // head_vec_off = h * head_dim * 4
    mul.wide.u32 %rd5, %r1, %r0;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5;     // q_h
    add.u64 %rd7, %rd1, %rd5;     // k_h
    add.u64 %rd8, %rd2, %rd5;     // v_h
    add.u64 %rd9, %rd4, %rd5;     // out_h

    // state_row_ptr = state + (h * head_dim * head_dim + r * head_dim) * 4
    mul.lo.u32 %r3, %r1, %r0;
    add.u32 %r3, %r3, %r2;
    mul.wide.u32 %rd10, %r3, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;   // S[h, r, 0]

    // Pass 1: pred_v = dot(S[r, :], k[:])
    mov.f32 %f0, 0.0;
    mov.u32 %r4, 0;
L_KDA_PRED:
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra L_KDA_UPD_PREP;
    cvt.u64.u32 %rd12, %r4;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f1, [%rd13];
    add.u64 %rd13, %rd7, %rd12;
    ld.global.nc.f32 %f2, [%rd13];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r4, %r4, 1;
    bra L_KDA_PRED;

L_KDA_UPD_PREP:
    cvt.u64.u32 %rd12, %r2;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd8, %rd12;
    ld.global.nc.f32 %f3, [%rd13]; // v[r]
    sub.f32 %f4, %f3, %f0;         // delta = v[r] - pred_v

    // Pass 2: update S[r, j] = decay*S[r, j] + delta*k[j], and accumulate out = dot(S_new, q)
    mov.f32 %f5, 0.0;
    mov.u32 %r4, 0;
L_KDA_UPD:
    setp.ge.u32 %p2, %r4, %r0;
    @%p2 bra L_KDA_STORE;
    cvt.u64.u32 %rd12, %r4;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f1, [%rd13];
    add.u64 %rd5, %rd7, %rd12;
    ld.global.nc.f32 %f2, [%rd5];  // k[j]
    mul.f32 %f1, %f1, %f9;
    fma.rn.f32 %f1, %f4, %f2, %f1; // S_new[r, j]
    st.global.f32 [%rd13], %f1;

    add.u64 %rd5, %rd6, %rd12;
    ld.global.nc.f32 %f6, [%rd5];  // q[j]
    fma.rn.f32 %f5, %f1, %f6, %f5;
    add.u32 %r4, %r4, 1;
    bra L_KDA_UPD;

L_KDA_STORE:
    cvt.u64.u32 %rd12, %r2;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd9, %rd12;
    st.global.f32 [%rd13], %f5;

L_KDA_EXIT:
    ret;
}

// ============================================================================
// 7. rope_neox_f32: HuggingFace / Llama / OLMoE / Qwen Half-Split NeoX RoPE!
//    Rotates pairs (j, j + head_dim/2) inside each head with arbitrary theta.
//    p_neg2_log2_theta = -2.0 * log2(rope_theta).
// ============================================================================
.visible .entry rope_neox_f32(
    .param .u64 p_vec,
    .param .u32 p_pos,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .f32 p_neg2_log2_theta
)
{
    .reg .pred %p0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u32 %r0, [p_pos];
    ld.param.u32 %r1, [p_num_heads];
    ld.param.u32 %r2, [p_head_dim];
    ld.param.f32 %f12, [p_neg2_log2_theta];

    shr.u32 %r3, %r2, 1;          // half = head_dim / 2
    mul.lo.u32 %r4, %r1, %r3;     // total_pairs

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r5, %r5, %r6, %r7;
    setp.ge.u32 %p0, %r5, %r4;
    @%p0 bra L_NEOX_EXIT;

    div.u32 %r8, %r5, %r3;        // head_id
    rem.u32 %r9, %r5, %r3;        // j in 0..half

    cvt.rn.f32.u32 %f0, %r9;
    cvt.rn.f32.u32 %f1, %r2;
    div.rn.f32 %f2, %f0, %f1;     // j / head_dim
    mul.f32 %f2, %f2, %f12;       // * (-2 * log2(theta))
    ex2.approx.f32 %f3, %f2;      // inv_freq = theta^(-2*j / head_dim)
    cvt.rn.f32.u32 %f4, %r0;      // pos
    mul.f32 %f5, %f4, %f3;        // angle = pos * inv_freq
    cos.approx.f32 %f6, %f5;
    sin.approx.f32 %f7, %f5;

    // idx0 = head_id * head_dim + j, idx1 = idx0 + half
    mul.lo.u32 %r10, %r8, %r2;
    add.u32 %r10, %r10, %r9;
    cvt.u64.u32 %rd1, %r10;
    shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;     // &vec[idx0]
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd2, %rd3;     // &vec[idx0 + half]

    ld.global.f32 %f8, [%rd2];    // x0
    ld.global.f32 %f9, [%rd4];    // x1
    neg.f32 %f13, %f7;            // -sin
    mul.f32 %f10, %f8, %f6;
    fma.rn.f32 %f10, %f9, %f13, %f10; // x0*cos - x1*sin
    mul.f32 %f11, %f9, %f6;
    fma.rn.f32 %f11, %f8, %f7, %f11;  // x1*cos + x0*sin

    st.global.f32 [%rd2], %f10;
    st.global.f32 [%rd4], %f11;

L_NEOX_EXIT:
    ret;
}

// ============================================================================
// 8. bf16_embed_row_f32: out[i] = bf16_to_f32(table[token_id * dim + i])
// ============================================================================
.visible .entry bf16_embed_row_f32(
    .param .u64 p_table,
    .param .u64 p_out,
    .param .u32 p_token_id,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u16 %rs0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<6>;
    .reg .f32 %f0;

    ld.param.u64 %rd0, [p_table];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_token_id];
    ld.param.u32 %r1, [p_dim];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_EMB_EXIT;

    mul.wide.u32 %rd2, %r0, %r1;
    cvt.u64.u32 %rd3, %r2;
    add.u64 %rd2, %rd2, %rd3;
    shl.b64 %rd2, %rd2, 1;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.nc.u16 %rs0, [%rd4];
    cvt.u32.u16 %r5, %rs0;
    shl.b32 %r5, %r5, 16;
    mov.b32 %f0, %r5;

    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd1, %rd3;
    st.global.f32 [%rd5], %f0;

L_EMB_EXIT:
    ret;
}

// ============================================================================
// 9. moe_scatter_accum_k8_f32: exact sparse-weight K=8 MoE expert combine!
//    For d in 0..8: if w[d] != 0.0, dst[d*dim + i] += w[d] * src[d*dim + i].
// ============================================================================
.visible .entry moe_scatter_accum_k8_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .f32 p_w0,
    .param .f32 p_w1,
    .param .f32 p_w2,
    .param .f32 p_w3,
    .param .f32 p_w4,
    .param .f32 p_w5,
    .param .f32 p_w6,
    .param .f32 p_w7,
    .param .u32 p_dim
)
{
    .reg .pred %p<10>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.f32 %f0, [p_w0];
    ld.param.f32 %f1, [p_w1];
    ld.param.f32 %f2, [p_w2];
    ld.param.f32 %f3, [p_w3];
    ld.param.f32 %f4, [p_w4];
    ld.param.f32 %f5, [p_w5];
    ld.param.f32 %f6, [p_w6];
    ld.param.f32 %f7, [p_w7];
    ld.param.u32 %r0, [p_dim];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SCAT_EXIT;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;     // dst + i*4
    add.u64 %rd4, %rd1, %rd2;     // src + i*4
    cvt.u64.u32 %rd5, %r0;
    shl.b64 %rd5, %rd5, 2;        // stride = dim * 4

    setp.ne.f32 %p1, %f0, 0.0;
    @!%p1 bra L_S1;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f0, %f8; st.global.f32 [%rd3], %f8;
L_S1:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p2, %f1, 0.0;
    @!%p2 bra L_S2;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f1, %f8; st.global.f32 [%rd3], %f8;
L_S2:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p3, %f2, 0.0;
    @!%p3 bra L_S3;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f2, %f8; st.global.f32 [%rd3], %f8;
L_S3:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p4, %f3, 0.0;
    @!%p4 bra L_S4;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f3, %f8; st.global.f32 [%rd3], %f8;
L_S4:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p5, %f4, 0.0;
    @!%p5 bra L_S5;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f4, %f8; st.global.f32 [%rd3], %f8;
L_S5:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p6, %f5, 0.0;
    @!%p6 bra L_S6;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f5, %f8; st.global.f32 [%rd3], %f8;
L_S6:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p7, %f6, 0.0;
    @!%p7 bra L_S7;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f6, %f8; st.global.f32 [%rd3], %f8;
L_S7:
    add.u64 %rd3, %rd3, %rd5; add.u64 %rd4, %rd4, %rd5;
    setp.ne.f32 %p8, %f7, 0.0;
    @!%p8 bra L_SCAT_EXIT;
    ld.global.f32 %f8, [%rd3]; ld.global.nc.f32 %f9, [%rd4];
    fma.rn.f32 %f8, %f9, %f7, %f8; st.global.f32 [%rd3], %f8;

L_SCAT_EXIT:
    ret;
}
"#;
