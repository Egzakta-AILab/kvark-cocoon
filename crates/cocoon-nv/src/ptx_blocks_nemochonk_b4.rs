//! Production `BlockEngine` `B4` Mistral 5 ("NemoChonk") Reusable Composable PTX Kernels.
//!
//! Strictly additive pure-ASCII `.version 8.0` / `.target sm_80` PTX (zero mutation of frozen
//! PTX modules, zero `bare_f32` instructions, zero atomics, zero local-memory spills, strictly
//! canonical reduction order for `0-ULP` batch invariance across `B = 1..=64`).
//!
//! Kernels (all 17 bounds/occupancy/bijection proofs in `proofs/block_engine_b4_nemochonk_safety.lean`):
//!  1. `blocks_gemm_mxfp4_f32`                        : OCP MXFP4 (E2M1 block-32 + UE8M0) dense linear
//!  2. `blocks_gemm_mxfp8_f32`                        : OCP MXFP8 (E4M3 block-32 + UE8M0) dense linear
//!  3. `blocks_moe_mxfp4_gu_f32`                      : General Routed MoE OCP MXFP4 Gate+Up+(SwiGLU|GeGLU)
//!  4. `blocks_moe_mxfp4_down_f32`                    : General Routed MoE OCP MXFP4 Down + router-weight scale
//!  5. `blocks_gdp_step_f32`                          : Gated DeltaProduct (`1 <= H <= 4`, `dk <= 128`, `dv <= 128`)
//!  6. `blocks_gdp_rmsnorm_gated_silu_f32`            : General `dv <= 128` Gated RMSNorm * (SiLU | Sigmoid)
//!  7. `blocks_gqa_paged_attn_hd512_sparse_split_f32` : `S=16` Split-KV Sparse Indexed Paged GQA (`hd <= 512`)
//!  8. `blocks_wide_residual_read_f32`                : `W`-stream wide residual weighted read (`1 <= W <= 8`)
//!  9. `blocks_wide_residual_write_f32`               : `W`-stream wide residual retain+write update (`1 <= W <= 8`)
//! 10. `blocks_clamped_relu2_f32`                     : B4.1 Clamped Squared-ReLU (`relu(c*tanh(x/c))^2`)
//! 11. `blocks_layernorm_f32`                         : B4.1 Exact LayerNorm (`indexer.q_input_norm`)
//! 12. `blocks_moe_mxfp4_relu2_w1_f32`                : B4.1 2-matrix MXFP4 Latent MoE `w1` + ClampedReLU2
//! 13. `blocks_moe_router_sigmoid_bias_topk_f32`      : B4.1 NORMALIZED_SIGMOID + logit/score bias top-K router
//! 14. `blocks_gdp_step_v2_f32`                       : B4.1 Split Q/K[H]/V[H] GDP + `decay_lower_bound`
//! 15. `blocks_gdp_rmsnorm_gated_mamba2_f32`          : B4.1 Mamba2 `norm_before_gate=false` per-head RMSNormGated
//! 16. `blocks_nope_mqa_prep_paged_f32`               : B4.1 NoPE MQA/GQA paged KV prep (`hd <= 512`, 0 RoPE)
//! 17. `blocks_nope_indexer_k_prep_paged_f32`         : B4.1 NoPE Indexer K LayerNorm + paged BF16 write

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_NEMOCHONK_B4.replace("\r\n", "\n").into_bytes()
}

pub const PTX_BLOCKS_NEMOCHONK_B4: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_gemm_mxfp4_f32
//    OCP MXFP4 (E2M1 nibble-packed [N, K/2] + UE8M0 [N, K/32], K % 32 == 0).
//    Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1), SMEM: 64 B (s_e2m1[16]).
//    Exact 32-lane warp butterfly -> 0-ULP M=1 == M=64.
// ============================================================================
.visible .entry blocks_gemm_mxfp4_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<6>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_MX4G_LUT_SYNC;
    st.shared.f32 [s_e2m1 +  0], 0f00000000; //  0.0
    st.shared.f32 [s_e2m1 +  4], 0f3F000000; //  0.5
    st.shared.f32 [s_e2m1 +  8], 0f3F800000; //  1.0
    st.shared.f32 [s_e2m1 + 12], 0f3FC00000; //  1.5
    st.shared.f32 [s_e2m1 + 16], 0f40000000; //  2.0
    st.shared.f32 [s_e2m1 + 20], 0f40400000; //  3.0
    st.shared.f32 [s_e2m1 + 24], 0f40800000; //  4.0
    st.shared.f32 [s_e2m1 + 28], 0f40C00000; //  6.0
    st.shared.f32 [s_e2m1 + 32], 0f80000000; // -0.0
    st.shared.f32 [s_e2m1 + 36], 0fBF000000; // -0.5
    st.shared.f32 [s_e2m1 + 40], 0fBF800000; // -1.0
    st.shared.f32 [s_e2m1 + 44], 0fBFC00000; // -1.5
    st.shared.f32 [s_e2m1 + 48], 0fC0000000; // -2.0
    st.shared.f32 [s_e2m1 + 52], 0fC0400000; // -3.0
    st.shared.f32 [s_e2m1 + 56], 0fC0800000; // -4.0
    st.shared.f32 [s_e2m1 + 60], 0fC0C00000; // -6.0
L_MX4G_LUT_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_N];
    ld.param.u32 %r3, [p_K];

    mov.u32 %r4, %ctaid.y;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_MX4G_EXIT;

    shr.u32 %r5, %r0, 5;
    and.b32 %r6, %r0, 31;
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_MX4G_EXIT;

    // x_row = p_x + m * K * 4
    mul.wide.u32 %rd4, %r4, %r3;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    // w_row = p_w + row * (K / 2), s_row = p_s + row * (K / 32)
    shr.u32 %r8, %r3, 1;
    mul.wide.u32 %rd5, %r7, %r8;
    add.u64 %rd5, %rd1, %rd5;

    shr.u32 %r9, %r3, 5;
    mul.wide.u32 %rd6, %r7, %r9;
    add.u64 %rd6, %rd2, %rd6;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, %r6;
L_MX4G_K:
    setp.ge.u32 %p1, %r10, %r3;
    @%p1 bra L_MX4G_RED;

    cvt.u64.u32 %rd10, %r10;
    shl.b64 %rd11, %rd10, 2;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.f32 %f1, [%rd11];

    // UE8M0 scale for block (k >> 5)
    shr.u32 %r11, %r10, 5;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd12, %rd6, %rd12;
    ld.global.nc.u8 %r12, [%rd12];
    shl.b32 %r13, %r12, 23;
    setp.eq.u32 %p2, %r12, 0;
    selp.u32 %r13, 0x00400000, %r13, %p2;
    setp.ge.u32 %p3, %r12, 255;
    selp.u32 %r13, 0, %r13, %p3;
    mov.b32 %f2, %r13;

    // E2M1 nibble at byte (k >> 1)
    shr.u32 %r14, %r10, 1;
    cvt.u64.u32 %rd13, %r14;
    add.u64 %rd13, %rd5, %rd13;
    ld.global.nc.u8 %r15, [%rd13];
    and.b32 %r16, %r10, 1;
    shl.b32 %r16, %r16, 2;
    shr.u32 %r15, %r15, %r16;
    and.b32 %r15, %r15, 15;
    mov.u64 %rd14, s_e2m1;
    cvt.u64.u32 %rd15, %r15;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f3, [%rd14];

    mul.rn.f32 %f3, %f3, %f2;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u32 %r10, %r10, 32;
    bra L_MX4G_K;

L_MX4G_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;

    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_MX4G_EXIT;

    mul.wide.u32 %rd16, %r4, %r2;
    cvt.u64.u32 %rd17, %r7;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd3, %rd16;
    st.global.f32 [%rd16], %f0;

L_MX4G_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_gemm_mxfp8_f32
//    OCP MXFP8 (E4M3FN [N, K] + UE8M0 [N, K/32], K % 32 == 0).
//    Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1), SMEM: 1024 B (s_e4m3[256]).
//    Exact 32-lane warp butterfly -> 0-ULP M=1 == M=64.
// ============================================================================
.visible .entry blocks_gemm_mxfp8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_e4m3_lut,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 4 .f32 s_e4m3[256];
    .reg .pred %p<6>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd7, [p_e4m3_lut];
    mov.u32 %r0, %tid.x;
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.nc.f32 %f0, [%rd11];
    ld.global.nc.f32 %f1, [%rd11 + 512];
    mov.u64 %rd12, s_e4m3;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_N];
    ld.param.u32 %r3, [p_K];

    mov.u32 %r4, %ctaid.y;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_MX8G_EXIT;

    shr.u32 %r5, %r0, 5;
    and.b32 %r6, %r0, 31;
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_MX8G_EXIT;

    mul.wide.u32 %rd4, %r4, %r3;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    mul.wide.u32 %rd5, %r7, %r3;
    add.u64 %rd5, %rd1, %rd5;

    shr.u32 %r9, %r3, 5;
    mul.wide.u32 %rd6, %r7, %r9;
    add.u64 %rd6, %rd2, %rd6;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, %r6;
L_MX8G_K:
    setp.ge.u32 %p1, %r10, %r3;
    @%p1 bra L_MX8G_RED;

    cvt.u64.u32 %rd10, %r10;
    shl.b64 %rd11, %rd10, 2;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.f32 %f1, [%rd11];

    shr.u32 %r11, %r10, 5;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd12, %rd6, %rd12;
    ld.global.nc.u8 %r12, [%rd12];
    shl.b32 %r13, %r12, 23;
    setp.eq.u32 %p2, %r12, 0;
    selp.u32 %r13, 0x00400000, %r13, %p2;
    setp.ge.u32 %p3, %r12, 255;
    selp.u32 %r13, 0, %r13, %p3;
    mov.b32 %f2, %r13;

    add.u64 %rd13, %rd5, %rd10;
    ld.global.nc.u8 %r15, [%rd13];
    mov.u64 %rd14, s_e4m3;
    cvt.u64.u32 %rd15, %r15;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f3, [%rd14];

    mul.rn.f32 %f3, %f3, %f2;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u32 %r10, %r10, 32;
    bra L_MX8G_K;

L_MX8G_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;

    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_MX8G_EXIT;

    mul.wide.u32 %rd16, %r4, %r2;
    cvt.u64.u32 %rd17, %r7;
    add.u64 %rd16, %rd16, %rd17;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd3, %rd16;
    st.global.f32 [%rd16], %f0;

L_MX8G_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_moe_mxfp4_gu_f32
//    General OCP MXFP4 MoE Gate+Up+(SwiGLU|GeGLU) for E <= 1024, top_k <= 16.
//    Grid: (ceil(I / 4), num_exp, 1), Block: (128, 1, 1), SMEM: 64 B.
// ============================================================================
.visible .entry blocks_moe_mxfp4_gu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k,
    .param .u32 p_is_geglu
)
{
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<7>;
    .reg .u32 %r<40>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd3, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_M4GU_EXIT;

    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_M4GU_SYNC;
    st.shared.f32 [s_e2m1 +  0], 0f00000000;
    st.shared.f32 [s_e2m1 +  4], 0f3F000000;
    st.shared.f32 [s_e2m1 +  8], 0f3F800000;
    st.shared.f32 [s_e2m1 + 12], 0f3FC00000;
    st.shared.f32 [s_e2m1 + 16], 0f40000000;
    st.shared.f32 [s_e2m1 + 20], 0f40400000;
    st.shared.f32 [s_e2m1 + 24], 0f40800000;
    st.shared.f32 [s_e2m1 + 28], 0f40C00000;
    st.shared.f32 [s_e2m1 + 32], 0f80000000;
    st.shared.f32 [s_e2m1 + 36], 0fBF000000;
    st.shared.f32 [s_e2m1 + 40], 0fBF800000;
    st.shared.f32 [s_e2m1 + 44], 0fBFC00000;
    st.shared.f32 [s_e2m1 + 48], 0fC0000000;
    st.shared.f32 [s_e2m1 + 52], 0fC0400000;
    st.shared.f32 [s_e2m1 + 56], 0fC0800000;
    st.shared.f32 [s_e2m1 + 60], 0fC0C00000;
L_M4GU_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd4, [p_act];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];
    ld.param.u32 %r18, [p_is_geglu];

    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r15;
    @%p0 bra L_M4GU_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd5;
    add.u64 %rd1, %rd1, %rd10;

    shr.u32 %r7, %r14, 1;
    shr.u32 %r8, %r14, 5;
    mul.wide.u32 %rd14, %r6, %r7;
    mul.wide.u32 %rd15, %r6, %r8;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14; // gw_row
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15; // gs_row
    cvt.u64.u32 %rd18, %r12; add.u64 %rd18, %rd1, %rd18; add.u64 %rd18, %rd18, %rd14; // uw_row
    cvt.u64.u32 %rd19, %r13; add.u64 %rd19, %rd1, %rd19; add.u64 %rd19, %rd19, %rd15; // us_row

    mul.wide.u32 %rd20, %r1, %r16;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd2, %rd20;

    mov.u32 %r20, 0;
L_M4GU_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_M4GU_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd20, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.wide.u32 %rd21, %r22, %r14;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r24, %r5;
L_M4GU_K:
    setp.ge.u32 %p1, %r24, %r14;
    @%p1 bra L_M4GU_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd21, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shr.u32 %r25, %r24, 5;
    cvt.u64.u32 %rd22, %r25;

    // Gate UE8M0 scale
    add.u64 %rd12, %rd17, %rd22; ld.global.nc.u8 %r26, [%rd12];
    shl.b32 %r27, %r26, 23;
    setp.eq.u32 %p2, %r26, 0; selp.u32 %r27, 0x00400000, %r27, %p2;
    setp.ge.u32 %p3, %r26, 255; selp.u32 %r27, 0, %r27, %p3;
    mov.b32 %f3, %r27;

    // Up UE8M0 scale
    add.u64 %rd12, %rd19, %rd22; ld.global.nc.u8 %r28, [%rd12];
    shl.b32 %r29, %r28, 23;
    setp.eq.u32 %p2, %r28, 0; selp.u32 %r29, 0x00400000, %r29, %p2;
    setp.ge.u32 %p3, %r28, 255; selp.u32 %r29, 0, %r29, %p3;
    mov.b32 %f4, %r29;

    shr.u32 %r30, %r24, 1;
    cvt.u64.u32 %rd23, %r30;
    and.b32 %r31, %r24, 1;
    shl.b32 %r31, %r31, 2;

    // Gate E2M1 weight
    add.u64 %rd12, %rd16, %rd23; ld.global.nc.u8 %r32, [%rd12];
    shr.u32 %r32, %r32, %r31; and.b32 %r32, %r32, 15;
    mov.u64 %rd13, s_e2m1; cvt.u64.u32 %rd24, %r32; shl.b64 %rd24, %rd24, 2; add.u64 %rd13, %rd13, %rd24;
    ld.shared.f32 %f5, [%rd13];
    mul.rn.f32 %f5, %f5, %f3;
    fma.rn.f32 %f0, %f5, %f2, %f0;

    // Up E2M1 weight
    add.u64 %rd12, %rd18, %rd23; ld.global.nc.u8 %r33, [%rd12];
    shr.u32 %r33, %r33, %r31; and.b32 %r33, %r33, 15;
    mov.u64 %rd13, s_e2m1; cvt.u64.u32 %rd24, %r33; shl.b64 %rd24, %rd24, 2; add.u64 %rd13, %rd13, %rd24;
    ld.shared.f32 %f6, [%rd13];
    mul.rn.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f6, %f2, %f1;

    add.u32 %r24, %r24, 32;
    bra L_M4GU_K;

L_M4GU_RED:
    shfl.sync.bfly.b32 %f7, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;

    shfl.sync.bfly.b32 %f8, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;

    setp.ne.u32 %p4, %r5, 0;
    @%p4 bra L_M4GU_NEXT;

    setp.ne.u32 %p5, %r18, 0;
    @%p5 bra L_M4GU_GEGLU;

    neg.f32 %f12, %f0;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 0f3F800000;
    rcp.rn.f32 %f12, %f12;
    mul.rn.f32 %f12, %f0, %f12;
    mul.rn.f32 %f12, %f12, %f1;
    bra L_M4GU_STORE;

L_M4GU_GEGLU:
    mul.rn.f32 %f7, %f0, %f0;
    mul.rn.f32 %f7, %f7, %f0;
    fma.rn.f32 %f8, 0f3D372713, %f7, %f0;
    mul.rn.f32 %f8, %f8, 0f3F4C422A;
    abs.f32 %f9, %f8;
    mul.rn.f32 %f10, %f9, 0fC038AA3B;
    ex2.approx.f32 %f10, %f10;
    sub.rn.f32 %f11, 0f3F800000, %f10;
    add.rn.f32 %f13, 0f3F800000, %f10;
    div.rn.f32 %f14, %f11, %f13;
    setp.lt.f32 %p6, %f8, 0f00000000;
    neg.f32 %f15, %f14;
    selp.f32 %f14, %f15, %f14, %p6;
    add.rn.f32 %f14, %f14, 0f3F800000;
    mul.rn.f32 %f12, %f0, 0f3F000000;
    mul.rn.f32 %f12, %f12, %f14;
    mul.rn.f32 %f12, %f12, %f1;

L_M4GU_STORE:
    mul.lo.u32 %r34, %r22, %r17;
    add.u32 %r34, %r34, %r23;
    mul.wide.u32 %rd25, %r34, %r15;
    cvt.u64.u32 %rd26, %r6;
    add.u64 %rd25, %rd25, %rd26;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25], %f12;

L_M4GU_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_M4GU_TOK;
L_M4GU_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_moe_mxfp4_down_f32
//    General OCP MXFP4 MoE Down + router weight scaling -> d_tmp[(m*K+k)*H+r].
//    Grid: (ceil(H / 4), num_exp, 1), Block: (128, 1, 1), SMEM: 64 B.
// ============================================================================
.visible .entry blocks_moe_mxfp4_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_bwts,
    .param .u64 p_cnt,
    .param .u64 p_tmp,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k
)
{
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd4, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_M4DN_EXIT;

    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_M4DN_SYNC;
    st.shared.f32 [s_e2m1 +  0], 0f00000000;
    st.shared.f32 [s_e2m1 +  4], 0f3F000000;
    st.shared.f32 [s_e2m1 +  8], 0f3F800000;
    st.shared.f32 [s_e2m1 + 12], 0f3FC00000;
    st.shared.f32 [s_e2m1 + 16], 0f40000000;
    st.shared.f32 [s_e2m1 + 20], 0f40400000;
    st.shared.f32 [s_e2m1 + 24], 0f40800000;
    st.shared.f32 [s_e2m1 + 28], 0f40C00000;
    st.shared.f32 [s_e2m1 + 32], 0f80000000;
    st.shared.f32 [s_e2m1 + 36], 0fBF000000;
    st.shared.f32 [s_e2m1 + 40], 0fBF800000;
    st.shared.f32 [s_e2m1 + 44], 0fBFC00000;
    st.shared.f32 [s_e2m1 + 48], 0fC0000000;
    st.shared.f32 [s_e2m1 + 52], 0fC0400000;
    st.shared.f32 [s_e2m1 + 56], 0fC0800000;
    st.shared.f32 [s_e2m1 + 60], 0fC0C00000;
L_M4DN_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd3, [p_bwts];
    ld.param.u64 %rd5, [p_tmp];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];

    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r14;
    @%p0 bra L_M4DN_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd1, %rd1, %rd10;

    shr.u32 %r7, %r15, 1;
    shr.u32 %r8, %r15, 5;
    mul.wide.u32 %rd14, %r6, %r7;
    mul.wide.u32 %rd15, %r6, %r8;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14;
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15;

    mul.wide.u32 %rd18, %r1, %r16;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd3, %rd18;
    add.u64 %rd18, %rd2, %rd18;

    mov.u32 %r20, 0;
L_M4DN_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_M4DN_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd18, %rd10; ld.global.nc.u32 %r21, [%rd11];
    add.u64 %rd11, %rd19, %rd10; ld.global.nc.f32 %f6, [%rd11];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.lo.u32 %r27, %r22, %r17;
    add.u32 %r27, %r27, %r23;
    mul.wide.u32 %rd20, %r27, %r15;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd0, %rd20;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r24, %r5;
L_M4DN_K:
    setp.ge.u32 %p1, %r24, %r15;
    @%p1 bra L_M4DN_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd20, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shr.u32 %r25, %r24, 5;
    cvt.u64.u32 %rd22, %r25;
    add.u64 %rd12, %rd17, %rd22; ld.global.nc.u8 %r26, [%rd12];
    shl.b32 %r28, %r26, 23;
    setp.eq.u32 %p2, %r26, 0; selp.u32 %r28, 0x00400000, %r28, %p2;
    setp.ge.u32 %p3, %r26, 255; selp.u32 %r28, 0, %r28, %p3;
    mov.b32 %f3, %r28;

    shr.u32 %r29, %r24, 1;
    cvt.u64.u32 %rd23, %r29;
    and.b32 %r30, %r24, 1;
    shl.b32 %r30, %r30, 2;
    add.u64 %rd12, %rd16, %rd23; ld.global.nc.u8 %r31, [%rd12];
    shr.u32 %r31, %r31, %r30; and.b32 %r31, %r31, 15;
    mov.u64 %rd13, s_e2m1; cvt.u64.u32 %rd24, %r31; shl.b64 %rd24, %rd24, 2; add.u64 %rd13, %rd13, %rd24;
    ld.shared.f32 %f4, [%rd13];

    mul.rn.f32 %f4, %f4, %f3;
    fma.rn.f32 %f0, %f4, %f2, %f0;

    add.u32 %r24, %r24, 32;
    bra L_M4DN_K;

L_M4DN_RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;

    setp.ne.u32 %p4, %r5, 0;
    @%p4 bra L_M4DN_NEXT;

    mul.rn.f32 %f0, %f0, %f6;
    mul.wide.u32 %rd21, %r27, %r14;
    cvt.u64.u32 %rd22, %r6;
    add.u64 %rd21, %rd21, %rd22;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd5, %rd21;
    st.global.f32 [%rd21], %f0;

L_M4DN_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_M4DN_TOK;
L_M4DN_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_gdp_step_f32
//    Gated DeltaProduct (`1 <= H <= 4` Householder steps, `dk <= 128`, `dv <= 128`).
//    QKV layout per token t:
//      q: [nv, dk]            at offset 0
//      k: [H, nv, dk]         at offset nv * dk
//      v: [H, nv, dv]         at offset nv * dk + H * nv * dk
//    b layout per token t: [H, nv]
//    State layout: [slot, nv, dv, dk] F32 (4 state regs/lane, 0 B SMEM).
//    Grid: (nv, ceil(dv / 4), batched ? M : 1), Block: (128, 1, 1).
//    Identical arithmetic for batched=0 (prefill) and batched=1 (decode) -> 0-ULP!
// ============================================================================
.visible .entry blocks_gdp_step_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_a_log,
    .param .u64 p_dt_bias,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_M,
    .param .u32 p_nv,
    .param .u32 p_dk,
    .param .u32 p_dv,
    .param .u32 p_H,
    .param .u64 p_state_stride,
    .param .u32 p_allow_neg_eig,
    .param .u32 p_batched
)
{
    .reg .pred %p<10>;
    .reg .u16 %h<2>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<36>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_a_log];
    ld.param.u64 %rd4, [p_dt_bias];
    ld.param.u64 %rd5, [p_state];
    ld.param.u64 %rd6, [p_out];
    ld.param.u64 %rd7, [p_slot_ids];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_nv];
    ld.param.u32 %r3, [p_dk];
    ld.param.u32 %r4, [p_dv];
    ld.param.u32 %r5, [p_H];
    ld.param.u64 %rd8, [p_state_stride];
    ld.param.u32 %r6, [p_allow_neg_eig];
    ld.param.u32 %r7, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r8, %r0, 5;       // warp 0..3
    and.b32 %r9, %r0, 31;      // lane 0..31
    mov.u32 %r10, %ctaid.x;    // head < nv
    mov.u32 %r11, %ctaid.y;
    shl.b32 %r11, %r11, 2;
    add.u32 %r11, %r11, %r8;   // j < dv
    setp.ge.u32 %p0, %r11, %r4;
    @%p0 bra L_GDP_EXIT;

    // Resolve slot_id and token range [t_start, t_end)
    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra L_GDP_BAT_META;
    ld.global.u32 %r12, [%rd7];
    mov.u32 %r13, 0;
    mov.u32 %r14, %r1;
    bra L_GDP_META_DONE;
L_GDP_BAT_META:
    mov.u32 %r13, %ctaid.z;
    add.u32 %r14, %r13, 1;
    mul.wide.u32 %rd10, %r13, 4;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.u32 %r12, [%rd10];
L_GDP_META_DONE:

    // Load A_log[head] and dt_bias[head] (BF16 -> F32)
    mul.wide.u32 %rd10, %r10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.u16 %h0, [%rd11];
    cvt.u32.u16 %r15, %h0; shl.b32 %r15, %r15, 16; mov.b32 %f20, %r15; // a_log
    mul.rn.f32 %f20, %f20, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f20; // exp(a_log)

    add.u64 %rd11, %rd4, %rd10;
    ld.global.nc.u16 %h1, [%rd11];
    cvt.u32.u16 %r15, %h1; shl.b32 %r15, %r15, 16; mov.b32 %f21, %r15; // dt_bias

    // q_scale = 1 / sqrt(dk)
    cvt.rn.f32.u32 %f22, %r3;
    sqrt.rn.f32 %f22, %f22;
    div.rn.f32 %f22, 0f3F800000, %f22;

    // Indices i0..i3 owned by this lane
    mov.u32 %r20, %r9;
    add.u32 %r21, %r9, 32;
    add.u32 %r22, %r9, 64;
    add.u32 %r23, %r9, 96;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r3;
    setp.lt.u32 %p4, %r22, %r3;
    setp.lt.u32 %p5, %r23, %r3;

    // State row pointer: p_state + sid * state_stride + ((head * dv + j) * dk) * 4
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, %rd8;
    add.u64 %rd12, %rd5, %rd12;
    mul.lo.u32 %r16, %r10, %r4;
    add.u32 %r16, %r16, %r11;
    mul.wide.u32 %rd13, %r16, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13; // state_row_ptr

    // Load 4 state elements into registers %f0..%f3
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    @%p2 bra L_GDP_LS0; bra L_GDP_LS1C;
L_GDP_LS0:
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f0, [%rd14];
L_GDP_LS1C:
    @%p3 bra L_GDP_LS1; bra L_GDP_LS2C;
L_GDP_LS1:
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f1, [%rd14];
L_GDP_LS2C:
    @%p4 bra L_GDP_LS2; bra L_GDP_LS3C;
L_GDP_LS2:
    cvt.u64.u32 %rd14, %r22; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f2, [%rd14];
L_GDP_LS3C:
    @%p5 bra L_GDP_LS3; bra L_GDP_LS_DONE;
L_GDP_LS3:
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f3, [%rd14];
L_GDP_LS_DONE:

    // Precompute per-token strides
    // q_stride_elems = nv * dk, v_stride_elems = nv * dv
    // qkv_row_elems  = nv * (dk + H * dk + H * dv)
    mul.lo.u32 %r24, %r2, %r3;       // nv * dk
    mul.lo.u32 %r25, %r2, %r4;       // nv * dv
    mul.lo.u32 %r26, %r5, %r24;      // H * nv * dk
    mul.lo.u32 %r27, %r5, %r25;      // H * nv * dv
    add.u32 %r28, %r24, %r26;        // off_v_base = nv*dk + H*nv*dk
    add.u32 %r29, %r28, %r27;        // qkv_row_elems
    mul.lo.u32 %r30, %r5, %r2;       // b_row_elems = H * nv
    mul.lo.u32 %r31, %r10, %r3;      // head * dk
    mul.lo.u32 %r32, %r10, %r4;      // head * dv

    mov.u32 %r33, %r13;              // t = t_start
L_GDP_T_LOOP:
    setp.ge.u32 %p6, %r33, %r14;
    @%p6 bra L_GDP_STORE_STATE;

    // Token base pointer into p_qkv
    mul.wide.u32 %rd15, %r33, %r29;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd0, %rd15;

    // 1. Decay g = exp(-exp(a_log) * softplus(a[t, head] + dt_bias))
    mad.lo.u32 %r34, %r33, %r2, %r10;
    mul.wide.u32 %rd16, %r34, 4;
    add.u64 %rd16, %rd1, %rd16;
    ld.global.nc.f32 %f23, [%rd16];
    add.rn.f32 %f23, %f23, %f21; // x = a + dt_bias
    setp.gt.f32 %p7, %f23, 0f41A00000; // x > 20.0 -> softplus(x) = x
    @%p7 bra L_GDP_SP_DONE;
    mul.rn.f32 %f24, %f23, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;
    add.rn.f32 %f24, %f24, 0f3F800000;
    lg2.approx.f32 %f24, %f24;
    mul.rn.f32 %f23, %f24, 0f3F317218; // * ln(2)
L_GDP_SP_DONE:
    mul.rn.f32 %f24, %f20, %f23;
    neg.f32 %f24, %f24;
    mul.rn.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24; // g in (0, 1]
    mul.rn.f32 %f0, %f0, %f24;
    mul.rn.f32 %f1, %f1, %f24;
    mul.rn.f32 %f2, %f2, %f24;
    mul.rn.f32 %f3, %f3, %f24;

    // 2. Sequential Householder loop h = 0 .. H-1 (strict ascending order -> 0-ULP)
    mov.u32 %r35, 0;
L_GDP_H_LOOP:
    setp.ge.u32 %p7, %r35, %r5;
    @%p7 bra L_GDP_Q_OUT;

    // k_ptr = tok_qkv + (nv*dk + h*nv*dk + head*dk) * 4
    mad.lo.u32 %r36, %r35, %r24, %r24;
    add.u32 %r36, %r36, %r31;
    mul.wide.u32 %rd17, %r36, 4;
    add.u64 %rd17, %rd15, %rd17;

    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p2 bra L_GDP_LK0; bra L_GDP_LK1C;
L_GDP_LK0:
    cvt.u64.u32 %rd18, %r20; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f4, [%rd18];
L_GDP_LK1C:
    @%p3 bra L_GDP_LK1; bra L_GDP_LK2C;
L_GDP_LK1:
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f5, [%rd18];
L_GDP_LK2C:
    @%p4 bra L_GDP_LK2; bra L_GDP_LK3C;
L_GDP_LK2:
    cvt.u64.u32 %rd18, %r22; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f6, [%rd18];
L_GDP_LK3C:
    @%p5 bra L_GDP_LK3; bra L_GDP_LK_DONE;
L_GDP_LK3:
    cvt.u64.u32 %rd18, %r23; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f7, [%rd18];
L_GDP_LK_DONE:

    // L2-normalize k_h
    mov.f32 %f8, 0f00000000;
    fma.rn.f32 %f8, %f4, %f4, %f8;
    fma.rn.f32 %f8, %f5, %f5, %f8;
    fma.rn.f32 %f8, %f6, %f6, %f8;
    fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD; // + 1e-6
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, 0f3F800000, %f8;
    mul.rn.f32 %f4, %f4, %f8;
    mul.rn.f32 %f5, %f5, %f8;
    mul.rn.f32 %f6, %f6, %f8;
    mul.rn.f32 %f7, %f7, %f8;

    // old_v = dot(S[:, j], k_h)
    mov.f32 %f10, 0f00000000;
    fma.rn.f32 %f10, %f0, %f4, %f10;
    fma.rn.f32 %f10, %f1, %f5, %f10;
    fma.rn.f32 %f10, %f2, %f6, %f10;
    fma.rn.f32 %f10, %f3, %f7, %f10;
    shfl.sync.bfly.b32 %f9, %f10, 16, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;

    // Load v_h = qkv[off_v_base + h*nv*dv + head*dv + j]
    mad.lo.u32 %r37, %r35, %r25, %r28;
    add.u32 %r37, %r37, %r32;
    add.u32 %r37, %r37, %r11;
    mul.wide.u32 %rd19, %r37, 4;
    add.u64 %rd19, %rd15, %rd19;
    ld.global.nc.f32 %f11, [%rd19];

    // Load beta_h = (allow_neg_eig ? 2.0 : 1.0) * sigmoid(b[t * H * nv + h * nv + head])
    mad.lo.u32 %r38, %r33, %r30, %r10;
    mad.lo.u32 %r38, %r35, %r2, %r38;
    mul.wide.u32 %rd20, %r38, 4;
    add.u64 %rd20, %rd2, %rd20;
    ld.global.nc.f32 %f12, [%rd20];
    neg.f32 %f12, %f12;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 0f3F800000;
    rcp.rn.f32 %f12, %f12;
    setp.ne.u32 %p8, %r6, 0;
    @%p8 add.rn.f32 %f12, %f12, %f12;

    // Rank-1 Householder update: S[:, j] += beta_h * (v_h - old_v) * k_h
    sub.rn.f32 %f13, %f11, %f10;
    mul.rn.f32 %f13, %f13, %f12;
    fma.rn.f32 %f0, %f4, %f13, %f0;
    fma.rn.f32 %f1, %f5, %f13, %f1;
    fma.rn.f32 %f2, %f6, %f13, %f2;
    fma.rn.f32 %f3, %f7, %f13, %f3;

    add.u32 %r35, %r35, 1;
    bra L_GDP_H_LOOP;

L_GDP_Q_OUT:
    // 3. Query readout: o[t, head, j] = dot(S[:, j], q_norm * q_scale)
    mul.wide.u32 %rd17, %r31, 4;
    add.u64 %rd17, %rd15, %rd17;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p2 bra L_GDP_LQ0; bra L_GDP_LQ1C;
L_GDP_LQ0:
    cvt.u64.u32 %rd18, %r20; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f4, [%rd18];
L_GDP_LQ1C:
    @%p3 bra L_GDP_LQ1; bra L_GDP_LQ2C;
L_GDP_LQ1:
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f5, [%rd18];
L_GDP_LQ2C:
    @%p4 bra L_GDP_LQ2; bra L_GDP_LQ3C;
L_GDP_LQ2:
    cvt.u64.u32 %rd18, %r22; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f6, [%rd18];
L_GDP_LQ3C:
    @%p5 bra L_GDP_LQ3; bra L_GDP_LQ_DONE;
L_GDP_LQ3:
    cvt.u64.u32 %rd18, %r23; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f7, [%rd18];
L_GDP_LQ_DONE:

    mov.f32 %f8, 0f00000000;
    fma.rn.f32 %f8, %f4, %f4, %f8;
    fma.rn.f32 %f8, %f5, %f5, %f8;
    fma.rn.f32 %f8, %f6, %f6, %f8;
    fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, %f22, %f8; // q_scale / ||q||

    mov.f32 %f14, 0f00000000;
    fma.rn.f32 %f14, %f0, %f4, %f14;
    fma.rn.f32 %f14, %f1, %f5, %f14;
    fma.rn.f32 %f14, %f2, %f6, %f14;
    fma.rn.f32 %f14, %f3, %f7, %f14;
    shfl.sync.bfly.b32 %f9, %f14, 16, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  8, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  4, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  2, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  1, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    mul.rn.f32 %f14, %f14, %f8;

    setp.eq.u32 %p8, %r9, 0;
    @!%p8 bra L_GDP_T_NEXT;
    mad.lo.u32 %r39, %r33, %r25, %r32;
    add.u32 %r39, %r39, %r11;
    mul.wide.u32 %rd21, %r39, 4;
    add.u64 %rd21, %rd6, %rd21;
    st.global.f32 [%rd21], %f14;

L_GDP_T_NEXT:
    add.u32 %r33, %r33, 1;
    bra L_GDP_T_LOOP;

L_GDP_STORE_STATE:
    @%p2 bra L_GDP_SS0; bra L_GDP_SS1C;
L_GDP_SS0:
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f0;
L_GDP_SS1C:
    @%p3 bra L_GDP_SS1; bra L_GDP_SS2C;
L_GDP_SS1:
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f1;
L_GDP_SS2C:
    @%p4 bra L_GDP_SS2; bra L_GDP_SS3C;
L_GDP_SS2:
    cvt.u64.u32 %rd14, %r22; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f2;
L_GDP_SS3C:
    @%p5 bra L_GDP_SS3; bra L_GDP_EXIT;
L_GDP_SS3:
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f3;

L_GDP_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_gdp_rmsnorm_gated_silu_f32
//    General per-head Gated RMSNorm for arbitrary dv <= 128:
//      out[r, j] = RMSNorm(x[r, :], w[:])[j] * (use_sigmoid ? sigmoid(z) : silu(z))
//    Grid: (N, 1, 1), Block: (128, 1, 1), SMEM: 16 B.
// ============================================================================
.visible .entry blocks_gdp_rmsnorm_gated_silu_f32(
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_N,
    .param .u32 p_dv,
    .param .f32 p_eps,
    .param .u32 p_use_sigmoid
)
{
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<5>;
    .reg .u16 %h0;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_z];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_N];
    ld.param.u32 %r2, [p_dv];
    ld.param.f32 %f8, [p_eps];
    ld.param.u32 %r3, [p_use_sigmoid];

    mov.u32 %r4, %ctaid.x;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_GN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r5, %r0, 5;
    and.b32 %r6, %r0, 31;
    setp.lt.u32 %p1, %r0, %r2;

    mul.wide.u32 %rd4, %r4, %r2;
    cvt.u64.u32 %rd5, %r0;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    @!%p1 bra L_GN_SS;
    add.u64 %rd6, %rd0, %rd4;
    ld.global.f32 %f0, [%rd6];
    mul.rn.f32 %f1, %f0, %f0;
L_GN_SS:
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;

    setp.eq.u32 %p2, %r6, 0;
    @!%p2 bra L_GN_SYNC;
    mov.u64 %rd7, sm_w;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    st.shared.f32 [%rd7], %f1;
L_GN_SYNC:
    bar.sync 0;

    @!%p1 bra L_GN_EXIT;
    ld.shared.f32 %f2, [sm_w + 0];
    ld.shared.f32 %f3, [sm_w + 4];
    ld.shared.f32 %f4, [sm_w + 8];
    ld.shared.f32 %f5, [sm_w + 12];
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f2, %f2, %f4;
    cvt.rn.f32.u32 %f3, %r2;
    div.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f2, %f2, %f8;
    sqrt.rn.f32 %f2, %f2;
    div.rn.f32 %f2, 0f3F800000, %f2;

    // Load BF16 norm weight w[j] (if p_w != 0 else 1.0)
    mov.f32 %f6, 0f3F800000;
    setp.ne.u64 %p3, %rd2, 0;
    @!%p3 bra L_GN_W_DONE;
    shl.b64 %rd9, %rd5, 1;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u16 %h0, [%rd9];
    cvt.u32.u16 %r7, %h0; shl.b32 %r7, %r7, 16; mov.b32 %f6, %r7;
L_GN_W_DONE:
    mul.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, %f6;

    // Gate: silu(z) or sigmoid(z)
    add.u64 %rd10, %rd1, %rd4;
    ld.global.nc.f32 %f7, [%rd10];
    neg.f32 %f9, %f7;
    mul.rn.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.rn.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9; // sigmoid(z)
    setp.eq.u32 %p4, %r3, 0;
    @%p4 mul.rn.f32 %f9, %f9, %f7; // silu(z)
    mul.rn.f32 %f0, %f0, %f9;

    add.u64 %rd11, %rd3, %rd4;
    st.global.f32 [%rd11], %f0;

L_GN_EXIT:
    ret;
}

// ============================================================================
// 7. blocks_gqa_paged_attn_hd512_sparse_split_f32
//    S=16 Split-KV Sparse Indexed Paged GQA up to head_dim <= 512.
//    When p_idx_topk > 0 && (pos + 1) > p_idx_topk, attends strictly over the
//    ascending canonical Top-K positions in p_topk_idx[m, 0..idx_topk).
//    Otherwise attends densely over [t_start, pos + 1).
//    Feeds directly into B3 `blocks_gqa_paged_attn_hd512_merge_f32`.
//    Grid: (nq, m, 16), Block: (256, 1, 1), SMEM: 32 B.
// ============================================================================
.visible .entry blocks_gqa_paged_attn_hd512_sparse_split_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_window,
    .param .u32 p_idx_topk,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .u32 p_batched
) {
    .shared .align 4 .f32 smem[8];
    .reg .u64 %pq, %pkp, %pvp, %pbt, %psids, %ppos, %ptk, %pml, %ppo;
    .reg .u64 %off, %addr, %sptr, %soff, %elem_base, %q_base, %tk_base;
    .reg .u32 %tx, %d1, %hq, %m, %sp, %max_blks, %nq, %nkv, %hd, %win, %idx_tk, %batched;
    .reg .u32 %sid, %pos, %grp, %hkv, %t_end, %t_start, %span, %chunk_t, %sp_start, %sp_end, %idx, %t;
    .reg .u32 %lane, %warp, %mask, %tot_q, %tot_kv, %ridx, %blk_idx, %tok_in_blk, %bt_idx, %phys_blk, %row_idx, %bf, %slot_sp;
    .reg .f32 %scale, %cap, %q0, %q1, %k0, %k1, %v0, %v1, %acc0, %acc1, %dot, %o;
    .reg .f32 %m_cur, %l_cur, %m_new, %alpha, %w, %diff, %z, %az, %e, %num, %den, %th, %nth;
    .reg .u16 %u16;
    .reg .pred %p, %p_act0, %p_act1, %p_bat, %p_win, %p_cap, %p_neg, %p_sparse;

    ld.param.u64 %pq, [p_q];
    ld.param.u64 %pkp, [p_k_pool];
    ld.param.u64 %pvp, [p_v_pool];
    ld.param.u64 %pbt, [p_block_tables];
    ld.param.u64 %psids, [p_slot_ids];
    ld.param.u64 %ppos, [p_pos_arr];
    ld.param.u64 %ptk, [p_topk_idx];
    ld.param.u64 %pml, [p_part_ml];
    ld.param.u64 %ppo, [p_part_o];
    ld.param.u32 %max_blks, [p_max_blocks];
    ld.param.u32 %nq, [p_nq];
    ld.param.u32 %nkv, [p_nkv];
    ld.param.u32 %hd, [p_hd];
    ld.param.u32 %win, [p_window];
    ld.param.u32 %idx_tk, [p_idx_topk];
    ld.param.f32 %scale, [p_scale];
    ld.param.f32 %cap, [p_softcap];
    ld.param.u32 %batched, [p_batched];

    mov.u32 %tx, %tid.x;
    add.u32 %d1, %tx, 256;
    mov.u32 %hq, %ctaid.x;
    mov.u32 %m, %ctaid.y;
    mov.u32 %sp, %ctaid.z;

    setp.ne.u32 %p_bat, %batched, 0;
    @%p_bat bra L_B4S_BAT;
    ld.global.u32 %sid, [%psids];
    ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %m;
    bra L_B4S_META_DONE;
L_B4S_BAT:
    mul.wide.u32 %off, %m, 4;
    add.u64 %addr, %psids, %off;
    ld.global.u32 %sid, [%addr];
    add.u64 %addr, %ppos, %off;
    ld.global.u32 %pos, [%addr];
L_B4S_META_DONE:

    div.u32 %grp, %nq, %nkv;
    div.u32 %hkv, %hq, %grp;

    add.u32 %t_end, %pos, 1;
    setp.ne.u32 %p_sparse, %idx_tk, 0;
    @!%p_sparse bra L_B4S_DENSE_RANGE;
    setp.gt.u32 %p_sparse, %t_end, %idx_tk;
    @!%p_sparse bra L_B4S_DENSE_RANGE;

    // Sparse Top-K range: idx in [0, idx_tk)
    mov.u32 %t_start, 0;
    mov.u32 %span, %idx_tk;
    mul.wide.u32 %off, %m, %idx_tk;
    shl.b64 %off, %off, 2;
    add.u64 %tk_base, %ptk, %off;
    bra L_B4S_SPLIT_SETUP;

L_B4S_DENSE_RANGE:
    mov.u32 %t_start, 0;
    setp.ne.u32 %p_win, %win, 0;
    @!%p_win bra L_B4S_WIN_DONE;
    setp.gt.u32 %p, %t_end, %win;
    @%p sub.u32 %t_start, %t_end, %win;
L_B4S_WIN_DONE:
    sub.u32 %span, %t_end, %t_start;
    mov.u64 %tk_base, 0;

L_B4S_SPLIT_SETUP:
    add.u32 %chunk_t, %span, 15;
    shr.b32 %chunk_t, %chunk_t, 4;
    mad.lo.u32 %sp_start, %sp, %chunk_t, %t_start;
    add.u32 %sp_end, %sp_start, %chunk_t;
    add.u32 %ridx, %t_start, %span;
    setp.gt.u32 %p, %sp_end, %ridx;
    @%p mov.u32 %sp_end, %ridx;

    setp.lt.u32 %p_act0, %tx, %hd;
    setp.lt.u32 %p_act1, %d1, %hd;

    mul.lo.u32 %tot_q, %nq, %hd;
    mul.lo.u32 %ridx, %m, %tot_q;
    mad.lo.u32 %ridx, %hq, %hd, %ridx;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %q_base, %pq, %off;

    mov.f32 %q0, 0f00000000;
    mov.f32 %q1, 0f00000000;
    @!%p_act0 bra L_B4S_Q0_DONE;
    mul.wide.u32 %off, %tx, 4;
    add.u64 %addr, %q_base, %off;
    ld.global.f32 %q0, [%addr];
L_B4S_Q0_DONE:
    @!%p_act1 bra L_B4S_Q1_DONE;
    mul.wide.u32 %off, %d1, 4;
    add.u64 %addr, %q_base, %off;
    ld.global.f32 %q1, [%addr];
L_B4S_Q1_DONE:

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

    mov.u32 %idx, %sp_start;
L_B4S_LOOP:
    setp.ge.u32 %p, %idx, %sp_end;
    @%p bra L_B4S_STORE;

    @%p_sparse bra L_B4S_LOAD_TK;
    mov.u32 %t, %idx;
    bra L_B4S_HAVE_T;
L_B4S_LOAD_TK:
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %tk_base, %off;
    ld.global.nc.u32 %t, [%addr];
    setp.gt.u32 %p, %t, %pos;
    @%p bra L_B4S_NEXT;
L_B4S_HAVE_T:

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
    @!%p_act0 bra L_B4S_KV0_DONE;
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
L_B4S_KV0_DONE:
    @!%p_act1 bra L_B4S_KV1_DONE;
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
L_B4S_KV1_DONE:

    shfl.sync.bfly.b32 %o, %dot, 16, 31, %mask; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 8, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 4, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 2, 31, %mask;  add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot, 1, 31, %mask;  add.rn.f32 %dot, %dot, %o;

    setp.eq.u32 %p, %lane, 0;
    @%p st.shared.f32 [%sptr], %dot;
    bar.sync 0;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_B4S_BCAST_DOT;
    ld.shared.f32 %dot, [smem + 0];
    ld.shared.f32 %o, [smem + 4];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 8];  add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 12]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 16]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 20]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 24]; add.rn.f32 %dot, %dot, %o;
    ld.shared.f32 %o, [smem + 28]; add.rn.f32 %dot, %dot, %o;
    mul.rn.f32 %dot, %dot, %scale;
    @!%p_cap bra L_B4S_CAP_DONE;
    div.rn.f32 %z, %dot, %cap;
    abs.f32 %az, %z;
    mul.rn.f32 %e, %az, 0fc038aa3b;
    ex2.approx.f32 %e, %e;
    sub.rn.f32 %num, 0f3f800000, %e;
    add.rn.f32 %den, 0f3f800000, %e;
    div.rn.f32 %th, %num, %den;
    setp.lt.f32 %p_neg, %z, 0f00000000;
    neg.f32 %nth, %th;
    selp.f32 %th, %nth, %th, %p_neg;
    mul.rn.f32 %dot, %th, %cap;
L_B4S_CAP_DONE:
    st.shared.f32 [smem + 0], %dot;
L_B4S_BCAST_DOT:
    bar.sync 0;
    ld.shared.f32 %dot, [smem + 0];

    max.f32 %m_new, %m_cur, %dot;
    sub.rn.f32 %diff, %m_cur, %m_new;
    mul.rn.f32 %diff, %diff, 0f3fb8aa3b;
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

L_B4S_NEXT:
    add.u32 %idx, %idx, 1;
    bra L_B4S_LOOP;

L_B4S_STORE:
    mad.lo.u32 %slot_sp, %m, %nq, %hq;
    shl.b32 %slot_sp, %slot_sp, 4;
    add.u32 %slot_sp, %slot_sp, %sp;

    setp.eq.u32 %p, %tx, 0;
    @!%p bra L_B4S_STORE_O;
    shl.b32 %ridx, %slot_sp, 1;
    mul.wide.u32 %off, %ridx, 4;
    add.u64 %addr, %pml, %off;
    st.global.f32 [%addr], %m_cur;
    add.u64 %addr, %addr, 4;
    st.global.f32 [%addr], %l_cur;

L_B4S_STORE_O:
    mul.wide.u32 %elem_base, %slot_sp, %hd;
    @!%p_act0 bra L_B4S_O0_DONE;
    cvt.u64.u32 %off, %tx;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    st.global.f32 [%addr], %acc0;
L_B4S_O0_DONE:
    @!%p_act1 bra L_B4S_EXIT;
    cvt.u64.u32 %off, %d1;
    add.u64 %addr, %elem_base, %off;
    shl.b64 %addr, %addr, 2;
    add.u64 %addr, %ppo, %addr;
    st.global.f32 [%addr], %acc1;

L_B4S_EXIT:
    ret;
}

// ============================================================================
// 8. blocks_wide_residual_read_f32
//    out[m, c] = sum_{r=0..W-1} w_read[r] * wide[(m * W + r) * H + c]
//    Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1), SMEM: 0 B.
// ============================================================================
.visible .entry blocks_wide_residual_read_f32(
    .param .u64 p_wide,
    .param .u64 p_w_read,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_W,
    .param .u32 p_H
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_wide];
    ld.param.u64 %rd1, [p_w_read];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_W];
    ld.param.u32 %r3, [p_H];

    mov.u32 %r4, %ctaid.y;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_WRR_EXIT;

    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r0, %tid.x;
    add.u32 %r5, %r5, %r0;
    setp.ge.u32 %p0, %r5, %r3;
    @%p0 bra L_WRR_EXIT;

    mov.f32 %f0, 0f00000000;
    mul.lo.u32 %r6, %r4, %r2;
    mov.u32 %r7, 0;
L_WRR_LOOP:
    setp.ge.u32 %p1, %r7, %r2;
    @%p1 bra L_WRR_STORE;

    cvt.u64.u32 %rd3, %r7;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f1, [%rd3];

    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, %r3;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %f2, [%rd4];

    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r7, %r7, 1;
    bra L_WRR_LOOP;

L_WRR_STORE:
    mul.wide.u32 %rd6, %r4, %r3;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd6, %rd6, %rd5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6], %f0;

L_WRR_EXIT:
    ret;
}

// ============================================================================
// 9. blocks_wide_residual_write_f32
//    wide[(m * W + r) * H + c] = w_retain[r] * wide[...] + w_write[r] * delta[m, c]
//    Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1), SMEM: 0 B.
// ============================================================================
.visible .entry blocks_wide_residual_write_f32(
    .param .u64 p_wide,
    .param .u64 p_delta,
    .param .u64 p_w_retain,
    .param .u64 p_w_write,
    .param .u32 p_M,
    .param .u32 p_W,
    .param .u32 p_H
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [p_wide];
    ld.param.u64 %rd1, [p_delta];
    ld.param.u64 %rd2, [p_w_retain];
    ld.param.u64 %rd3, [p_w_write];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_W];
    ld.param.u32 %r3, [p_H];

    mov.u32 %r4, %ctaid.y;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_WRW_EXIT;

    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r0, %tid.x;
    add.u32 %r5, %r5, %r0;
    setp.ge.u32 %p0, %r5, %r3;
    @%p0 bra L_WRW_EXIT;

    mul.wide.u32 %rd4, %r4, %r3;
    cvt.u64.u32 %rd5, %r5;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f0, [%rd4]; // delta[m, c]

    mul.lo.u32 %r6, %r4, %r2;
    mov.u32 %r7, 0;
L_WRW_LOOP:
    setp.ge.u32 %p1, %r7, %r2;
    @%p1 bra L_WRW_EXIT;

    cvt.u64.u32 %rd6, %r7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6; ld.global.nc.f32 %f1, [%rd7]; // w_retain[r]
    add.u64 %rd7, %rd3, %rd6; ld.global.nc.f32 %f2, [%rd7]; // w_write[r]

    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd8, %r8, %r3;
    add.u64 %rd8, %rd8, %rd5;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f3, [%rd8];

    mul.rn.f32 %f3, %f3, %f1;
    fma.rn.f32 %f3, %f2, %f0, %f3;
    st.global.f32 [%rd8], %f3;

    add.u32 %r7, %r7, 1;
    bra L_WRW_LOOP;

L_WRW_EXIT:
    ret;
}

// ============================================================================
// 10. blocks_clamped_relu2_f32
//     Non-gated clamped squared ReLU: out[i] = relu(clamp * tanh(x[i] * inv_clamp))^2
//     Grid: (ceil(N / 256), 1, 1), Block: (256, 1, 1), SMEM: 0 B.
// ============================================================================
.visible .entry blocks_clamped_relu2_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N,
    .param .f32 p_clamp,
    .param .f32 p_inv_clamp
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [p_N];
    ld.param.f32 %f6, [p_clamp];
    ld.param.f32 %f7, [p_inv_clamp];

    mov.u32 %r2, %ctaid.x;
    shl.b32 %r2, %r2, 8;
    mov.u32 %r0, %tid.x;
    add.u32 %r2, %r2, %r0;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CR2_EXIT;

    cvt.u64.u32 %rd2, %r2;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];

    setp.le.f32 %p1, %f0, 0f00000000;
    @%p1 bra L_CR2_ZERO;
    mul.rn.f32 %f1, %f0, %f7;
    mul.rn.f32 %f2, %f1, 0fC038AA3B; // -2 * log2(e) * (x / clamp)
    ex2.approx.f32 %f2, %f2;
    sub.rn.f32 %f3, 0f3F800000, %f2;
    add.rn.f32 %f4, 0f3F800000, %f2;
    div.rn.f32 %f5, %f3, %f4;
    mul.rn.f32 %f5, %f5, %f6;
    mul.rn.f32 %f0, %f5, %f5;
    bra L_CR2_STORE;
L_CR2_ZERO:
    mov.f32 %f0, 0f00000000;
L_CR2_STORE:
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f0;
L_CR2_EXIT:
    ret;
}

// ============================================================================
// 11. blocks_layernorm_f32
//     Exact LayerNorm over arbitrary D (e.g. H=3072/5632 for indexer.q_input_norm):
//       out[m, i] = (x[m, i] - mean) / sqrt(var + eps) * w[i] + b[i]
//     Grid: (M, 1, 1), Block: (256, 1, 1), SMEM: 32 B (8 warps).
// ============================================================================
.visible .entry blocks_layernorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_b,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 sm_ln[8];
    .reg .pred %p<5>;
    .reg .u16 %h<2>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_D];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_BLN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;

    mul.wide.u32 %rd4, %r3, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; // x_row
    add.u64 %rd6, %rd3, %rd4; // out_row

    // Pass 1: mean
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, %r0;
L_BLN_M_LOOP:
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra L_BLN_M_RED;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd5, %rd7;
    ld.global.f32 %f1, [%rd7];
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 256;
    bra L_BLN_M_LOOP;

L_BLN_M_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_BLN_M_SYNC;
    mov.u64 %rd8, sm_ln; cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f0;
L_BLN_M_SYNC:
    bar.sync 0;
    ld.shared.f32 %f3, [sm_ln +  0]; ld.shared.f32 %f4, [sm_ln +  4]; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ln +  8]; ld.shared.f32 %f5, [sm_ln + 12]; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ln + 16]; ld.shared.f32 %f5, [sm_ln + 20]; add.rn.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [sm_ln + 24]; ld.shared.f32 %f7, [sm_ln + 28]; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f3, %f3, %f4;
    cvt.rn.f32.u32 %f15, %r2;
    div.rn.f32 %f12, %f3, %f15; // mean

    // Pass 2: variance
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, %r0;
L_BLN_V_LOOP:
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra L_BLN_V_RED;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd5, %rd7;
    ld.global.f32 %f1, [%rd7];
    sub.rn.f32 %f1, %f1, %f12;
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r6, %r6, 256;
    bra L_BLN_V_LOOP;

L_BLN_V_RED:
    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    bar.sync 0;
    @!%p2 bra L_BLN_V_SYNC;
    mov.u64 %rd8, sm_ln; cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f0;
L_BLN_V_SYNC:
    bar.sync 0;
    ld.shared.f32 %f3, [sm_ln +  0]; ld.shared.f32 %f4, [sm_ln +  4]; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ln +  8]; ld.shared.f32 %f5, [sm_ln + 12]; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [sm_ln + 16]; ld.shared.f32 %f5, [sm_ln + 20]; add.rn.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [sm_ln + 24]; ld.shared.f32 %f7, [sm_ln + 28]; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f3, %f3, %f4;
    div.rn.f32 %f3, %f3, %f15;
    add.rn.f32 %f3, %f3, %f14;
    sqrt.rn.f32 %f3, %f3;
    div.rn.f32 %f13, 0f3F800000, %f3; // inv_std

    // Pass 3: normalize + affine BF16 w, b
    setp.ne.u64 %p3, %rd1, 0;
    setp.ne.u64 %p4, %rd2, 0;
    mov.u32 %r6, %r0;
L_BLN_OUT_LOOP:
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra L_BLN_EXIT;
    cvt.u64.u32 %rd7, %r6;
    shl.b64 %rd10, %rd7, 2;
    add.u64 %rd11, %rd5, %rd10;
    ld.global.f32 %f1, [%rd11];
    sub.rn.f32 %f1, %f1, %f12;
    mul.rn.f32 %f1, %f1, %f13;

    mov.f32 %f8, 0f3F800000;
    @!%p3 bra L_BLN_W_DONE;
    shl.b64 %rd12, %rd7, 1;
    add.u64 %rd13, %rd1, %rd12;
    ld.global.nc.u16 %h0, [%rd13];
    cvt.u32.u16 %r7, %h0; shl.b32 %r7, %r7, 16; mov.b32 %f8, %r7;
L_BLN_W_DONE:
    mov.f32 %f9, 0f00000000;
    @!%p4 bra L_BLN_B_DONE;
    shl.b64 %rd12, %rd7, 1;
    add.u64 %rd13, %rd2, %rd12;
    ld.global.nc.u16 %h1, [%rd13];
    cvt.u32.u16 %r8, %h1; shl.b32 %r8, %r8, 16; mov.b32 %f9, %r8;
L_BLN_B_DONE:
    fma.rn.f32 %f1, %f1, %f8, %f9;
    add.u64 %rd14, %rd6, %rd10;
    st.global.f32 [%rd14], %f1;
    add.u32 %r6, %r6, 256;
    bra L_BLN_OUT_LOOP;

L_BLN_EXIT:
    ret;
}

// ============================================================================
// 12. blocks_moe_mxfp4_relu2_w1_f32
//     Non-gated 2-matrix MXFP4 Latent MoE `w1` (`[I, L/2]` + `[I, L/32]`)
//     followed by Clamped Squared-ReLU (`relu(clamp * tanh(acc / clamp))^2`).
//     Grid: (ceil(I / 4), num_exp, 1), Block: (128, 1, 1), SMEM: 64 B.
// ============================================================================
.visible .entry blocks_moe_mxfp4_relu2_w1_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_w1,
    .param .u32 p_off_w1s,
    .param .u32 p_L,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k,
    .param .f32 p_clamp,
    .param .f32 p_inv_clamp
)
{
    .shared .align 4 .f32 s_e2m1[16];
    .reg .pred %p<6>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd3, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_M4R2_EXIT;

    mov.u32 %r0, %tid.x;
    setp.eq.u32 %p0, %r0, 0;
    @!%p0 bra L_M4R2_SYNC;
    st.shared.f32 [s_e2m1 +  0], 0f00000000;
    st.shared.f32 [s_e2m1 +  4], 0f3F000000;
    st.shared.f32 [s_e2m1 +  8], 0f3F800000;
    st.shared.f32 [s_e2m1 + 12], 0f3FC00000;
    st.shared.f32 [s_e2m1 + 16], 0f40000000;
    st.shared.f32 [s_e2m1 + 20], 0f40400000;
    st.shared.f32 [s_e2m1 + 24], 0f40800000;
    st.shared.f32 [s_e2m1 + 28], 0f40C00000;
    st.shared.f32 [s_e2m1 + 32], 0f80000000;
    st.shared.f32 [s_e2m1 + 36], 0fBF000000;
    st.shared.f32 [s_e2m1 + 40], 0fBF800000;
    st.shared.f32 [s_e2m1 + 44], 0fBFC00000;
    st.shared.f32 [s_e2m1 + 48], 0fC0000000;
    st.shared.f32 [s_e2m1 + 52], 0fC0400000;
    st.shared.f32 [s_e2m1 + 56], 0fC0800000;
    st.shared.f32 [s_e2m1 + 60], 0fC0C00000;
L_M4R2_SYNC:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd4, [p_act];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_w1];
    ld.param.u32 %r11, [p_off_w1s];
    ld.param.u32 %r14, [p_L];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];
    ld.param.f32 %f10, [p_clamp];
    ld.param.f32 %f11, [p_inv_clamp];

    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r15;
    @%p0 bra L_M4R2_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd5;
    add.u64 %rd1, %rd1, %rd10;

    shr.u32 %r7, %r14, 1;
    shr.u32 %r8, %r14, 5;
    mul.wide.u32 %rd14, %r6, %r7;
    mul.wide.u32 %rd15, %r6, %r8;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14; // w1_row
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15; // w1s_row

    mul.wide.u32 %rd18, %r1, %r16;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd2, %rd18;

    mov.u32 %r20, 0;
L_M4R2_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_M4R2_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd18, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.wide.u32 %rd19, %r22, %r14;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd0, %rd19;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r24, %r5;
L_M4R2_K:
    setp.ge.u32 %p1, %r24, %r14;
    @%p1 bra L_M4R2_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd19, %rd12;
    ld.global.nc.f32 %f1, [%rd12];

    shr.u32 %r25, %r24, 5;
    cvt.u64.u32 %rd12, %r25;
    add.u64 %rd12, %rd17, %rd12;
    ld.global.nc.u8 %r26, [%rd12];
    shl.b32 %r27, %r26, 23;
    setp.eq.u32 %p2, %r26, 0; selp.u32 %r27, 0x00400000, %r27, %p2;
    setp.ge.u32 %p3, %r26, 255; selp.u32 %r27, 0, %r27, %p3;
    mov.b32 %f2, %r27;

    shr.u32 %r28, %r24, 1;
    cvt.u64.u32 %rd12, %r28;
    add.u64 %rd12, %rd16, %rd12;
    ld.global.nc.u8 %r29, [%rd12];
    and.b32 %r30, %r24, 1;
    shl.b32 %r30, %r30, 2;
    shr.u32 %r29, %r29, %r30;
    and.b32 %r29, %r29, 15;
    mov.u64 %rd13, s_e2m1;
    cvt.u64.u32 %rd20, %r29;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd13, %rd13, %rd20;
    ld.shared.f32 %f3, [%rd13];

    mul.rn.f32 %f3, %f3, %f2;
    fma.rn.f32 %f0, %f3, %f1, %f0;

    add.u32 %r24, %r24, 32;
    bra L_M4R2_K;

L_M4R2_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;

    setp.ne.u32 %p4, %r5, 0;
    @%p4 bra L_M4R2_NEXT;

    setp.le.f32 %p5, %f0, 0f00000000;
    @%p5 bra L_M4R2_Z;
    mul.rn.f32 %f5, %f0, %f11;
    mul.rn.f32 %f6, %f5, 0fC038AA3B;
    ex2.approx.f32 %f6, %f6;
    sub.rn.f32 %f7, 0f3F800000, %f6;
    add.rn.f32 %f8, 0f3F800000, %f6;
    div.rn.f32 %f9, %f7, %f8;
    mul.rn.f32 %f9, %f9, %f10;
    mul.rn.f32 %f0, %f9, %f9;
    bra L_M4R2_ST;
L_M4R2_Z:
    mov.f32 %f0, 0f00000000;
L_M4R2_ST:
    mad.lo.u32 %r31, %r22, %r17, %r23;
    mul.wide.u32 %rd21, %r31, %r15;
    cvt.u64.u32 %rd12, %r6;
    add.u64 %rd21, %rd21, %rd12;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd4, %rd21;
    st.global.f32 [%rd21], %f0;

L_M4R2_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_M4R2_TOK;

L_M4R2_EXIT:
    ret;
}

// ============================================================================
// 13. blocks_moe_router_sigmoid_bias_topk_f32
//     Exact Mistral 5 NORMALIZED_SIGMOID + router_biases router (`moe.py`):
//       bias_on_logits=1 ("logit", Flash): key[e] = logits[e] + bias[e]
//       bias_on_logits=0 ("score", Nano) : key[e] = sigmoid(logits[e]) + bias[e]
//       top-K by strict > (lowest id wins ties), weights = sigmoid(logits[top_k])
//       normalized by sum(weights) * routed_scale.
//     Grid: (M, 1, 1), Block: (256, 1, 1), SMEM: 4096 B (E <= 1024).
// ============================================================================
.visible .entry blocks_moe_router_sigmoid_bias_topk_f32(
    .param .u64 p_logits,
    .param .u64 p_bias,
    .param .u64 p_out_ids,
    .param .u64 p_out_wts,
    .param .u32 p_M,
    .param .u32 p_E,
    .param .u32 p_K,
    .param .f32 p_routed_scale,
    .param .u32 p_bias_on_logits
)
{
    .shared .align 4 .f32 s_keys[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out_ids];
    ld.param.u64 %rd3, [p_out_wts];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_E];
    ld.param.u32 %r3, [p_K];
    ld.param.f32 %f8, [p_routed_scale];
    ld.param.u32 %r4, [p_bias_on_logits];

    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_SBR_EXIT;

    mul.wide.u32 %rd4, %r5, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; // logits_row

    setp.ne.u64 %p1, %rd1, 0;
    setp.ne.u32 %p2, %r4, 0;

    mov.u32 %r0, %tid.x;
    mov.u32 %r6, %r0;
L_SBR_PREP:
    setp.ge.u32 %p3, %r6, %r2;
    @%p3 bra L_SBR_SYNC;

    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd5, %rd6;
    ld.global.f32 %f0, [%rd7]; // logit

    mov.f32 %f1, 0f00000000;
    @!%p1 bra L_SBR_B_DONE;
    add.u64 %rd8, %rd1, %rd6;
    ld.global.nc.f32 %f1, [%rd8]; // bias
L_SBR_B_DONE:
    @%p2 bra L_SBR_LOGIT_KEY;
    // score space: sigmoid(logit) + bias
    neg.f32 %f2, %f0;
    mul.rn.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.rn.f32 %f2, %f2, 0f3F800000;
    rcp.rn.f32 %f2, %f2;
    add.rn.f32 %f0, %f2, %f1;
    bra L_SBR_ST_KEY;
L_SBR_LOGIT_KEY:
    add.rn.f32 %f0, %f0, %f1;
L_SBR_ST_KEY:
    mov.u64 %rd9, s_keys;
    add.u64 %rd9, %rd9, %rd6;
    st.shared.f32 [%rd9], %f0;
    add.u32 %r6, %r6, 256;
    bra L_SBR_PREP;

L_SBR_SYNC:
    bar.sync 0;

    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra L_SBR_EXIT;

    mul.wide.u32 %rd10, %r5, %r3;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd2, %rd10; // out_ids_row
    add.u64 %rd12, %rd3, %rd10; // out_wts_row

    mov.f32 %f6, 0f00000000; // sum_w
    mov.u32 %r7, 0;
L_SBR_K_LOOP:
    setp.ge.u32 %p3, %r7, %r3;
    @%p3 bra L_SBR_NORM;

    mov.f32 %f3, 0fFF7FFFFF; // -FLT_MAX
    mov.u32 %r8, 0;          // best_e
    mov.u32 %r9, 0;
L_SBR_E_SCAN:
    setp.ge.u32 %p4, %r9, %r2;
    @%p4 bra L_SBR_E_DONE;
    mov.u64 %rd9, s_keys;
    cvt.u64.u32 %rd6, %r9; shl.b64 %rd6, %rd6, 2; add.u64 %rd9, %rd9, %rd6;
    ld.shared.f32 %f4, [%rd9];
    setp.gt.f32 %p5, %f4, %f3;
    @%p5 mov.f32 %f3, %f4;
    @%p5 mov.u32 %r8, %r9;
    add.u32 %r9, %r9, 1;
    bra L_SBR_E_SCAN;

L_SBR_E_DONE:
    // Mask selected key so next iteration cannot re-pick it
    mov.u64 %rd9, s_keys;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd9, %rd9, %rd6;
    st.shared.f32 [%rd9], 0fFF7FFFFF;

    // Weight = sigmoid(raw logit[best_e])
    add.u64 %rd7, %rd5, %rd6;
    ld.global.f32 %f5, [%rd7];
    neg.f32 %f5, %f5;
    mul.rn.f32 %f5, %f5, 0f3FB8AA3B;
    ex2.approx.f32 %f5, %f5;
    add.rn.f32 %f5, %f5, 0f3F800000;
    rcp.rn.f32 %f5, %f5;
    add.rn.f32 %f6, %f6, %f5;

    cvt.u64.u32 %rd13, %r7; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd7, %rd11, %rd13; st.global.u32 [%rd7], %r8;
    add.u64 %rd7, %rd12, %rd13; st.global.f32 [%rd7], %f5;
    add.u32 %r7, %r7, 1;
    bra L_SBR_K_LOOP;

L_SBR_NORM:
    setp.gt.f32 %p4, %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p4 div.rn.f32 %f7, %f8, %f6; // routed_scale / sum_w
    mov.u32 %r7, 0;
L_SBR_N_LOOP:
    setp.ge.u32 %p3, %r7, %r3;
    @%p3 bra L_SBR_EXIT;
    cvt.u64.u32 %rd13, %r7; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd7, %rd12, %rd13;
    ld.global.f32 %f5, [%rd7];
    mul.rn.f32 %f5, %f5, %f7;
    st.global.f32 [%rd7], %f5;
    add.u32 %r7, %r7, 1;
    bra L_SBR_N_LOOP;

L_SBR_EXIT:
    ret;
}

// ============================================================================
// 14. blocks_gdp_step_v2_f32
//     Exact Mistral 5 GDP (`gdp.py` + `gdp_log_decay.py`) with separate
//     q [M, nv, dk], k [M, nv, H, dk], v [M, nv, H, dv], a [M, nv], b [M, nv, H]
//     and lower-bounded log decay `max(-exp(A_log)*softplus(a+dt_bias), p_decay_lb)`.
//     Grid: (nv, ceil(dv / 4), batched ? M : 1), Block: (128, 1, 1), SMEM: 0 B.
// ============================================================================
.visible .entry blocks_gdp_step_v2_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_a_log,
    .param .u64 p_dt_bias,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_M,
    .param .u32 p_nv,
    .param .u32 p_dk,
    .param .u32 p_dv,
    .param .u32 p_H,
    .param .u64 p_state_stride,
    .param .f32 p_decay_lb,
    .param .u32 p_allow_neg_eig,
    .param .u32 p_batched
)
{
    .reg .pred %p<10>;
    .reg .u16 %h<2>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<30>;
    .reg .f32 %f<36>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd22, [p_k];
    ld.param.u64 %rd23, [p_v];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_a_log];
    ld.param.u64 %rd4, [p_dt_bias];
    ld.param.u64 %rd5, [p_state];
    ld.param.u64 %rd6, [p_out];
    ld.param.u64 %rd7, [p_slot_ids];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_nv];
    ld.param.u32 %r3, [p_dk];
    ld.param.u32 %r4, [p_dv];
    ld.param.u32 %r5, [p_H];
    ld.param.u64 %rd8, [p_state_stride];
    ld.param.f32 %f25, [p_decay_lb];
    ld.param.u32 %r6, [p_allow_neg_eig];
    ld.param.u32 %r7, [p_batched];

    mov.u32 %r0, %tid.x;
    shr.u32 %r8, %r0, 5;
    and.b32 %r9, %r0, 31;
    mov.u32 %r10, %ctaid.x;
    mov.u32 %r11, %ctaid.y;
    shl.b32 %r11, %r11, 2;
    add.u32 %r11, %r11, %r8;
    setp.ge.u32 %p0, %r11, %r4;
    @%p0 bra L_GDP2_EXIT;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra L_GDP2_BAT;
    ld.global.u32 %r12, [%rd7];
    mov.u32 %r13, 0;
    mov.u32 %r14, %r1;
    bra L_GDP2_META;
L_GDP2_BAT:
    mov.u32 %r13, %ctaid.z;
    add.u32 %r14, %r13, 1;
    mul.wide.u32 %rd10, %r13, 4;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.u32 %r12, [%rd10];
L_GDP2_META:

    // Load A_log[head] and dt_bias[head] (BF16 -> F32)
    mul.wide.u32 %rd10, %r10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.u16 %h0, [%rd11];
    cvt.u32.u16 %r15, %h0; shl.b32 %r15, %r15, 16; mov.b32 %f20, %r15;
    mul.rn.f32 %f20, %f20, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f20;

    add.u64 %rd11, %rd4, %rd10;
    ld.global.nc.u16 %h1, [%rd11];
    cvt.u32.u16 %r15, %h1; shl.b32 %r15, %r15, 16; mov.b32 %f21, %r15;

    // q_scale = 1 / sqrt(dk)
    cvt.rn.f32.u32 %f22, %r3;
    sqrt.rn.f32 %f22, %f22;
    div.rn.f32 %f22, 0f3F800000, %f22;

    mov.u32 %r20, %r9;
    add.u32 %r21, %r9, 32;
    add.u32 %r22, %r9, 64;
    add.u32 %r23, %r9, 96;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r3;
    setp.lt.u32 %p4, %r22, %r3;
    setp.lt.u32 %p5, %r23, %r3;

    // State row pointer: p_state + sid * state_stride + ((head * dv + j) * dk) * 4
    cvt.u64.u32 %rd12, %r12;
    mul.lo.u64 %rd12, %rd12, %rd8;
    add.u64 %rd12, %rd5, %rd12;
    mul.lo.u32 %r16, %r10, %r4;
    add.u32 %r16, %r16, %r11;
    mul.wide.u32 %rd13, %r16, %r3;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    @%p2 bra L_GDP2_LS0; bra L_GDP2_LS1C;
L_GDP2_LS0:
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f0, [%rd14];
L_GDP2_LS1C:
    @%p3 bra L_GDP2_LS1; bra L_GDP2_LS2C;
L_GDP2_LS1:
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f1, [%rd14];
L_GDP2_LS2C:
    @%p4 bra L_GDP2_LS2; bra L_GDP2_LS3C;
L_GDP2_LS2:
    cvt.u64.u32 %rd14, %r22; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f2, [%rd14];
L_GDP2_LS3C:
    @%p5 bra L_GDP2_LS3; bra L_GDP2_LSD;
L_GDP2_LS3:
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; ld.global.f32 %f3, [%rd14];
L_GDP2_LSD:

    mul.lo.u32 %r24, %r2, %r3;       // q_row = nv * dk
    mul.lo.u32 %r25, %r2, %r4;       // o_row = nv * dv
    mul.lo.u32 %r26, %r5, %r3;       // H * dk
    mul.lo.u32 %r27, %r5, %r4;       // H * dv
    mul.lo.u32 %r28, %r2, %r26;      // k_row = nv * H * dk
    mul.lo.u32 %r29, %r2, %r27;      // v_row = nv * H * dv
    mul.lo.u32 %r30, %r2, %r5;       // b_row = nv * H
    mul.lo.u32 %r31, %r10, %r3;      // head * dk
    mul.lo.u32 %r32, %r10, %r4;      // head * dv

    mov.u32 %r33, %r13;
L_GDP2_T:
    setp.ge.u32 %p6, %r33, %r14;
    @%p6 bra L_GDP2_STORE;

    // 1. Decay g = exp(max(-exp(A_log) * softplus(a[t, head] + dt_bias), decay_lb))
    mad.lo.u32 %r34, %r33, %r2, %r10;
    mul.wide.u32 %rd16, %r34, 4;
    add.u64 %rd16, %rd1, %rd16;
    ld.global.nc.f32 %f23, [%rd16];
    add.rn.f32 %f23, %f23, %f21;
    setp.gt.f32 %p7, %f23, 0f41A00000;
    @%p7 bra L_GDP2_SPD;
    mul.rn.f32 %f24, %f23, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;
    add.rn.f32 %f24, %f24, 0f3F800000;
    lg2.approx.f32 %f24, %f24;
    mul.rn.f32 %f23, %f24, 0f3F317218;
L_GDP2_SPD:
    mul.rn.f32 %f24, %f20, %f23;
    neg.f32 %f24, %f24;
    max.f32 %f24, %f24, %f25; // lower_bound clamp
    mul.rn.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;
    mul.rn.f32 %f0, %f0, %f24;
    mul.rn.f32 %f1, %f1, %f24;
    mul.rn.f32 %f2, %f2, %f24;
    mul.rn.f32 %f3, %f3, %f24;

    // 2. Householder loop h = 0 .. H-1 (layout: [t, head, h, d])
    mul.wide.u32 %rd24, %r33, %r28;
    mad.wide.u32 %rd24, %r10, %r26, %rd24;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd24, %rd22, %rd24; // k_head_base

    mul.wide.u32 %rd25, %r33, %r29;
    mad.wide.u32 %rd25, %r10, %r27, %rd25;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd23, %rd25; // v_head_base

    mul.wide.u32 %rd26, %r33, %r30;
    mad.wide.u32 %rd26, %r10, %r5, %rd26;
    shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd2, %rd26;  // b_head_base

    mov.u32 %r35, 0;
L_GDP2_H:
    setp.ge.u32 %p7, %r35, %r5;
    @%p7 bra L_GDP2_Q;

    mul.wide.u32 %rd17, %r35, %r3;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd24, %rd17; // k[t, head, h, :]

    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p2 bra L_GDP2_LK0; bra L_GDP2_LK1C;
L_GDP2_LK0:
    cvt.u64.u32 %rd18, %r20; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f4, [%rd18];
L_GDP2_LK1C:
    @%p3 bra L_GDP2_LK1; bra L_GDP2_LK2C;
L_GDP2_LK1:
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f5, [%rd18];
L_GDP2_LK2C:
    @%p4 bra L_GDP2_LK2; bra L_GDP2_LK3C;
L_GDP2_LK2:
    cvt.u64.u32 %rd18, %r22; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f6, [%rd18];
L_GDP2_LK3C:
    @%p5 bra L_GDP2_LK3; bra L_GDP2_LKD;
L_GDP2_LK3:
    cvt.u64.u32 %rd18, %r23; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f7, [%rd18];
L_GDP2_LKD:

    mov.f32 %f8, 0f00000000;
    fma.rn.f32 %f8, %f4, %f4, %f8;
    fma.rn.f32 %f8, %f5, %f5, %f8;
    fma.rn.f32 %f8, %f6, %f6, %f8;
    fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, 0f3F800000, %f8;
    mul.rn.f32 %f4, %f4, %f8;
    mul.rn.f32 %f5, %f5, %f8;
    mul.rn.f32 %f6, %f6, %f8;
    mul.rn.f32 %f7, %f7, %f8;

    mov.f32 %f10, 0f00000000;
    fma.rn.f32 %f10, %f0, %f4, %f10;
    fma.rn.f32 %f10, %f1, %f5, %f10;
    fma.rn.f32 %f10, %f2, %f6, %f10;
    fma.rn.f32 %f10, %f3, %f7, %f10;
    shfl.sync.bfly.b32 %f9, %f10, 16, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;
    shfl.sync.bfly.b32 %f9, %f10,  1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f9;

    // v[t, head, h, j]
    mad.lo.u32 %r37, %r35, %r4, %r11;
    mul.wide.u32 %rd19, %r37, 4;
    add.u64 %rd19, %rd25, %rd19;
    ld.global.nc.f32 %f11, [%rd19];

    // beta[t, head, h]
    mul.wide.u32 %rd20, %r35, 4;
    add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.f32 %f12, [%rd20];
    neg.f32 %f12, %f12;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 0f3F800000;
    rcp.rn.f32 %f12, %f12;
    setp.ne.u32 %p8, %r6, 0;
    @%p8 add.rn.f32 %f12, %f12, %f12;

    sub.rn.f32 %f13, %f11, %f10;
    mul.rn.f32 %f13, %f13, %f12;
    fma.rn.f32 %f0, %f4, %f13, %f0;
    fma.rn.f32 %f1, %f5, %f13, %f1;
    fma.rn.f32 %f2, %f6, %f13, %f2;
    fma.rn.f32 %f3, %f7, %f13, %f3;

    add.u32 %r35, %r35, 1;
    bra L_GDP2_H;

L_GDP2_Q:
    // 3. Query readout: q[t, head, :]
    mul.wide.u32 %rd17, %r33, %r24;
    cvt.u64.u32 %rd18, %r31;
    add.u64 %rd17, %rd17, %rd18;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd0, %rd17;

    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    @%p2 bra L_GDP2_LQ0; bra L_GDP2_LQ1C;
L_GDP2_LQ0:
    cvt.u64.u32 %rd18, %r20; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f4, [%rd18];
L_GDP2_LQ1C:
    @%p3 bra L_GDP2_LQ1; bra L_GDP2_LQ2C;
L_GDP2_LQ1:
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f5, [%rd18];
L_GDP2_LQ2C:
    @%p4 bra L_GDP2_LQ2; bra L_GDP2_LQ3C;
L_GDP2_LQ2:
    cvt.u64.u32 %rd18, %r22; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f6, [%rd18];
L_GDP2_LQ3C:
    @%p5 bra L_GDP2_LQ3; bra L_GDP2_LQD;
L_GDP2_LQ3:
    cvt.u64.u32 %rd18, %r23; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd17, %rd18; ld.global.nc.f32 %f7, [%rd18];
L_GDP2_LQD:

    mov.f32 %f8, 0f00000000;
    fma.rn.f32 %f8, %f4, %f4, %f8;
    fma.rn.f32 %f8, %f5, %f5, %f8;
    fma.rn.f32 %f8, %f6, %f6, %f8;
    fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, %f22, %f8;

    mov.f32 %f14, 0f00000000;
    fma.rn.f32 %f14, %f0, %f4, %f14;
    fma.rn.f32 %f14, %f1, %f5, %f14;
    fma.rn.f32 %f14, %f2, %f6, %f14;
    fma.rn.f32 %f14, %f3, %f7, %f14;
    shfl.sync.bfly.b32 %f9, %f14, 16, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  8, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  4, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  2, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    shfl.sync.bfly.b32 %f9, %f14,  1, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f9;
    mul.rn.f32 %f14, %f14, %f8;

    setp.eq.u32 %p8, %r9, 0;
    @!%p8 bra L_GDP2_TN;
    mad.lo.u32 %r39, %r33, %r25, %r32;
    add.u32 %r39, %r39, %r11;
    mul.wide.u32 %rd21, %r39, 4;
    add.u64 %rd21, %rd6, %rd21;
    st.global.f32 [%rd21], %f14;

L_GDP2_TN:
    add.u32 %r33, %r33, 1;
    bra L_GDP2_T;

L_GDP2_STORE:
    @%p2 bra L_GDP2_SS0; bra L_GDP2_SS1C;
L_GDP2_SS0:
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f0;
L_GDP2_SS1C:
    @%p3 bra L_GDP2_SS1; bra L_GDP2_SS2C;
L_GDP2_SS1:
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f1;
L_GDP2_SS2C:
    @%p4 bra L_GDP2_SS2; bra L_GDP2_SS3C;
L_GDP2_SS2:
    cvt.u64.u32 %rd14, %r22; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f2;
L_GDP2_SS3C:
    @%p5 bra L_GDP2_SS3; bra L_GDP2_EXIT;
L_GDP2_SS3:
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14; st.global.f32 [%rd14], %f3;

L_GDP2_EXIT:
    ret;
}

// ============================================================================
// 15. blocks_gdp_rmsnorm_gated_mamba2_f32
//     Exact Mamba2 RMSNormGated (`norm_before_gate=false, activation=silu`):
//       y[m, h, j]   = x[m, h, j] * silu(z[m, h, j])
//       out[m, h, j] = RMSNorm_j(y[m, h, :]) * w[h * dv + j]
//     Grid: (M * nv, 1, 1), Block: (128, 1, 1), SMEM: 16 B.
// ============================================================================
.visible .entry blocks_gdp_rmsnorm_gated_mamba2_f32(
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_nv,
    .param .u32 p_dv,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 sm_w[4];
    .reg .pred %p<4>;
    .reg .u16 %h0;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_z];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_nv];
    ld.param.u32 %r3, [p_dv];
    ld.param.f32 %f8, [p_eps];

    mul.lo.u32 %r10, %r1, %r2;
    mov.u32 %r4, %ctaid.x;
    setp.ge.u32 %p0, %r4, %r10;
    @%p0 bra L_GNM_EXIT;

    rem.u32 %r11, %r4, %r2; // head = row % nv
    mov.u32 %r0, %tid.x;
    shr.u32 %r5, %r0, 5;
    and.b32 %r6, %r0, 31;
    setp.lt.u32 %p1, %r0, %r3;

    mul.wide.u32 %rd4, %r4, %r3;
    cvt.u64.u32 %rd5, %r0;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    @!%p1 bra L_GNM_SS;
    add.u64 %rd6, %rd0, %rd4; ld.global.f32 %f0, [%rd6];
    add.u64 %rd10, %rd1, %rd4; ld.global.nc.f32 %f7, [%rd10];
    neg.f32 %f9, %f7;
    mul.rn.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.rn.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.rn.f32 %f9, %f9, %f7; // silu(z)
    mul.rn.f32 %f0, %f0, %f9; // y = x * silu(z)
    mul.rn.f32 %f1, %f0, %f0; // y^2
L_GNM_SS:
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;

    setp.eq.u32 %p2, %r6, 0;
    @!%p2 bra L_GNM_SYNC;
    mov.u64 %rd7, sm_w; cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    st.shared.f32 [%rd7], %f1;
L_GNM_SYNC:
    bar.sync 0;

    @!%p1 bra L_GNM_EXIT;
    ld.shared.f32 %f2, [sm_w + 0]; ld.shared.f32 %f3, [sm_w + 4]; add.rn.f32 %f2, %f2, %f3;
    ld.shared.f32 %f4, [sm_w + 8]; ld.shared.f32 %f5, [sm_w + 12]; add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f2, %f2, %f4;
    cvt.rn.f32.u32 %f3, %r3;
    div.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f2, %f2, %f8;
    sqrt.rn.f32 %f2, %f2;
    div.rn.f32 %f2, 0f3F800000, %f2;

    // Per-head BF16 norm weight w[head * dv + j]
    mov.f32 %f6, 0f3F800000;
    setp.ne.u64 %p3, %rd2, 0;
    @!%p3 bra L_GNM_WD;
    mad.lo.u32 %r12, %r11, %r3, %r0;
    cvt.u64.u32 %rd9, %r12; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u16 %h0, [%rd9];
    cvt.u32.u16 %r7, %h0; shl.b32 %r7, %r7, 16; mov.b32 %f6, %r7;
L_GNM_WD:
    mul.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, %f6;
    add.u64 %rd11, %rd3, %rd4;
    st.global.f32 [%rd11], %f0;

L_GNM_EXIT:
    ret;
}

// ============================================================================
// 16. blocks_nope_mqa_prep_paged_f32
//     NoPE (`nope="nope"`, 0 RoPE) paged KV store + Q copy for hd <= 512.
//     Grid: (nq + nkv, M, 1), Block: (256, 1, 1), SMEM: 0 B.
// ============================================================================
.visible .entry blocks_nope_mqa_prep_paged_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_q_out,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_bt,
    .param .u64 p_sids,
    .param .u64 p_pos,
    .param .u32 p_max_blks,
    .param .u32 p_M,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_batched
)
{
    .reg .pred %p<5>;
    .reg .b16 %u16;
    .reg .u32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k];
    ld.param.u64 %rd2, [p_v];
    ld.param.u64 %rd3, [p_q_out];
    ld.param.u64 %rd4, [p_k_pool];
    ld.param.u64 %rd5, [p_v_pool];
    ld.param.u64 %rd6, [p_bt];
    ld.param.u64 %rd7, [p_sids];
    ld.param.u64 %rd8, [p_pos];
    ld.param.u32 %r1, [p_max_blks];
    ld.param.u32 %r2, [p_M];
    ld.param.u32 %r3, [p_nq];
    ld.param.u32 %r4, [p_nkv];
    ld.param.u32 %r5, [p_hd];
    ld.param.u32 %r6, [p_batched];

    mov.u32 %r7, %ctaid.y; // m
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_NMQA_EXIT;

    mov.u32 %r0, %tid.x;
    add.u32 %r8, %r0, 256;
    setp.lt.u32 %p1, %r0, %r5;
    setp.lt.u32 %p2, %r8, %r5;

    mov.u32 %r9, %ctaid.x;
    setp.lt.u32 %p3, %r9, %r3;
    @!%p3 bra L_NMQA_KV;

    // Q copy
    mul.lo.u32 %r10, %r3, %r5;
    mad.lo.u32 %r11, %r7, %r10, 0;
    mad.lo.u32 %r11, %r9, %r5, %r11;
    @!%p1 bra L_NMQA_Q1;
    add.u32 %r12, %r11, %r0;
    mul.wide.u32 %rd9, %r12, 4;
    add.u64 %rd10, %rd0, %rd9; ld.global.f32 %f0, [%rd10];
    add.u64 %rd11, %rd3, %rd9; st.global.f32 [%rd11], %f0;
L_NMQA_Q1:
    @!%p2 bra L_NMQA_EXIT;
    add.u32 %r12, %r11, %r8;
    mul.wide.u32 %rd9, %r12, 4;
    add.u64 %rd10, %rd0, %rd9; ld.global.f32 %f0, [%rd10];
    add.u64 %rd11, %rd3, %rd9; st.global.f32 [%rd11], %f0;
    bra L_NMQA_EXIT;

L_NMQA_KV:
    sub.u32 %r13, %r9, %r3; // hkv
    setp.ge.u32 %p4, %r13, %r4;
    @%p4 bra L_NMQA_EXIT;

    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_NMQA_BAT;
    ld.global.u32 %r14, [%rd7];
    ld.global.u32 %r15, [%rd8];
    add.u32 %r15, %r15, %r7;
    bra L_NMQA_POS;
L_NMQA_BAT:
    mul.wide.u32 %rd9, %r7, 4;
    add.u64 %rd10, %rd7, %rd9; ld.global.u32 %r14, [%rd10];
    add.u64 %rd10, %rd8, %rd9; ld.global.u32 %r15, [%rd10];
L_NMQA_POS:
    shr.b32 %r16, %r15, 6;
    and.b32 %r17, %r15, 63;
    mad.lo.u32 %r18, %r14, %r1, %r16;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.u32 %r19, [%rd10]; // phys_blk

    shl.b32 %r20, %r19, 6;
    add.u32 %r20, %r20, %r17; // row_idx
    mul.lo.u32 %r10, %r4, %r5; // tot_kv
    mul.wide.u32 %rd12, %r20, %r10;
    mul.wide.u32 %rd13, %r13, %r5;
    add.u64 %rd12, %rd12, %rd13; // dst_base_elem

    mad.lo.u32 %r11, %r7, %r10, 0;
    mad.lo.u32 %r11, %r13, %r5, %r11; // src_base_elem

    @!%p1 bra L_NMQA_KV1;
    add.u32 %r12, %r11, %r0;
    mul.wide.u32 %rd14, %r12, 4;
    cvt.u64.u32 %rd15, %r0;
    add.u64 %rd15, %rd12, %rd15; shl.b64 %rd15, %rd15, 1;
    add.u64 %rd16, %rd1, %rd14; ld.global.f32 %f0, [%rd16];
    cvt.rn.bf16.f32 %u16, %f0;
    add.u64 %rd17, %rd4, %rd15; st.global.b16 [%rd17], %u16;
    add.u64 %rd16, %rd2, %rd14; ld.global.f32 %f1, [%rd16];
    cvt.rn.bf16.f32 %u16, %f1;
    add.u64 %rd17, %rd5, %rd15; st.global.b16 [%rd17], %u16;
L_NMQA_KV1:
    @!%p2 bra L_NMQA_EXIT;
    add.u32 %r12, %r11, %r8;
    mul.wide.u32 %rd14, %r12, 4;
    cvt.u64.u32 %rd15, %r8;
    add.u64 %rd15, %rd12, %rd15; shl.b64 %rd15, %rd15, 1;
    add.u64 %rd16, %rd1, %rd14; ld.global.f32 %f0, [%rd16];
    cvt.rn.bf16.f32 %u16, %f0;
    add.u64 %rd17, %rd4, %rd15; st.global.b16 [%rd17], %u16;
    add.u64 %rd16, %rd2, %rd14; ld.global.f32 %f1, [%rd16];
    cvt.rn.bf16.f32 %u16, %f1;
    add.u64 %rd17, %rd5, %rd15; st.global.b16 [%rd17], %u16;

L_NMQA_EXIT:
    ret;
}

// ============================================================================
// 17. blocks_nope_indexer_k_prep_paged_f32
//     NoPE (`rope_head_dim=0`) Indexer K LayerNorm + BF16 write into paged idx_k_pool.
//     Grid: (M, 1, 1), Block: (128, 1, 1), SMEM: 16 B.
// ============================================================================
.visible .entry blocks_nope_indexer_k_prep_paged_f32(
    .param .u64 p_k,
    .param .u64 p_w,
    .param .u64 p_b,
    .param .u64 p_k_pool,
    .param .u64 p_bt,
    .param .u64 p_sids,
    .param .u64 p_pos,
    .param .u32 p_M,
    .param .u32 p_max_blks,
    .param .u32 p_d_idx,
    .param .f32 p_eps,
    .param .u32 p_batched
)
{
    .shared .align 4 .f32 sm_ik[4];
    .reg .pred %p<5>;
    .reg .u16 %h<2>;
    .reg .b16 %bf0;
    .reg .u32 %r<18>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_k];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_k_pool];
    ld.param.u64 %rd4, [p_bt];
    ld.param.u64 %rd5, [p_sids];
    ld.param.u64 %rd6, [p_pos];
    ld.param.u32 %r1, [p_M];
    ld.param.u32 %r2, [p_max_blks];
    ld.param.u32 %r3, [p_d_idx];
    ld.param.f32 %f12, [p_eps];
    ld.param.u32 %r4, [p_batched];

    mov.u32 %r5, %ctaid.x; // m
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_NIK_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r6, %r0, 5;
    and.b32 %r7, %r0, 31;
    setp.lt.u32 %p1, %r0, %r3;

    mov.f32 %f0, 0f00000000;
    @!%p1 bra L_NIK_MRED;
    mul.wide.u32 %rd7, %r5, %r3;
    cvt.u64.u32 %rd8, %r0;
    add.u64 %rd7, %rd7, %rd8; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;
    ld.global.f32 %f0, [%rd7];
L_NIK_MRED:
    mov.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    setp.eq.u32 %p2, %r7, 0;
    @!%p2 bra L_NIK_MSYNC;
    mov.u64 %rd9, sm_ik; cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9], %f1;
L_NIK_MSYNC:
    bar.sync 0;
    ld.shared.f32 %f3, [sm_ik + 0]; ld.shared.f32 %f4, [sm_ik + 4]; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f5, [sm_ik + 8]; ld.shared.f32 %f6, [sm_ik + 12]; add.rn.f32 %f5, %f5, %f6;
    add.rn.f32 %f3, %f3, %f5;
    cvt.rn.f32.u32 %f13, %r3;
    div.rn.f32 %f7, %f3, %f13; // mean

    mov.f32 %f1, 0f00000000;
    @!%p1 bra L_NIK_VRED;
    sub.rn.f32 %f8, %f0, %f7;
    mul.rn.f32 %f1, %f8, %f8;
L_NIK_VRED:
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    bar.sync 0;
    @!%p2 bra L_NIK_VSYNC;
    mov.u64 %rd9, sm_ik; cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9], %f1;
L_NIK_VSYNC:
    bar.sync 0;
    @!%p1 bra L_NIK_EXIT;
    ld.shared.f32 %f3, [sm_ik + 0]; ld.shared.f32 %f4, [sm_ik + 4]; add.rn.f32 %f3, %f3, %f4;
    ld.shared.f32 %f5, [sm_ik + 8]; ld.shared.f32 %f6, [sm_ik + 12]; add.rn.f32 %f5, %f5, %f6;
    add.rn.f32 %f3, %f3, %f5;
    div.rn.f32 %f3, %f3, %f13;
    add.rn.f32 %f3, %f3, %f12;
    sqrt.rn.f32 %f3, %f3;
    div.rn.f32 %f3, 0f3F800000, %f3;
    mul.rn.f32 %f8, %f8, %f3;

    mov.f32 %f9, 0f3F800000;
    setp.ne.u64 %p3, %rd1, 0;
    @!%p3 bra L_NIK_WD;
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.u16 %h0, [%rd11];
    cvt.u32.u16 %r8, %h0; shl.b32 %r8, %r8, 16; mov.b32 %f9, %r8;
L_NIK_WD:
    mov.f32 %f10, 0f00000000;
    setp.ne.u64 %p4, %rd2, 0;
    @!%p4 bra L_NIK_BD;
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.u16 %h1, [%rd11];
    cvt.u32.u16 %r9, %h1; shl.b32 %r9, %r9, 16; mov.b32 %f10, %r9;
L_NIK_BD:
    fma.rn.f32 %f8, %f8, %f9, %f10;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_NIK_BAT;
    ld.global.u32 %r10, [%rd5];
    ld.global.u32 %r11, [%rd6];
    add.u32 %r11, %r11, %r5;
    bra L_NIK_POS;
L_NIK_BAT:
    mul.wide.u32 %rd12, %r5, 4;
    add.u64 %rd13, %rd5, %rd12; ld.global.u32 %r10, [%rd13];
    add.u64 %rd13, %rd6, %rd12; ld.global.u32 %r11, [%rd13];
L_NIK_POS:
    shr.b32 %r12, %r11, 6;
    and.b32 %r13, %r11, 63;
    mad.lo.u32 %r14, %r10, %r2, %r12;
    mul.wide.u32 %rd12, %r14, 4;
    add.u64 %rd13, %rd4, %rd12;
    ld.global.u32 %r15, [%rd13];

    shl.b32 %r16, %r15, 6;
    add.u32 %r16, %r16, %r13;
    mul.wide.u32 %rd14, %r16, %r3;
    cvt.u64.u32 %rd15, %r0;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 1;
    add.u64 %rd14, %rd3, %rd14;
    cvt.rn.bf16.f32 %bf0, %f8;
    st.global.b16 [%rd14], %bf0;

L_NIK_EXIT:
    ret;
}
"#;
